"""Fase 6: human evaluation of "soal serupa" (Precision@5 with two blind raters + Cohen's kappa).

make_rating_sheets(test_asli)  -> data/manual/penilaian_rater{1,2}.csv + artifacts/eval/rating_key.csv
python -m src.retrieval_rating  -> reads the filled sheets, writes artifacts/eval/retrieval_results.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import EVAL_DIR, MANUAL_DIR, RANDOM_STATE, RATER_SHEETS, TOP_K, ensure_dirs

N_QUERIES = 50
KEY_PATH = EVAL_DIR / "rating_key.csv"
RUBRIC_PATH = MANUAL_DIR / "RUBRIK_PENILAIAN.md"
RUBRIC = """# Rubrik penilaian "soal serupa"

Isi kolom `relevan` dengan **1** atau **0** untuk setiap baris. Jangan melihat lembar penilai lain.

**1 = relevan**: soal kandidat berguna sebagai latihan untuk soal kueri, yaitu menguji **konsep yang sama
atau konsep yang langsung berkaitan** di mata kuliah yang sama (mis. kueri tentang entalpi reaksi,
kandidat tentang hukum Hess).

**0 = tidak relevan**: konsep berbeda, walaupun kata-katanya mirip atau mata kuliahnya sama
(mis. kueri tentang entalpi, kandidat tentang tata nama senyawa).

Kalau ragu, tulis alasan singkat di kolom `catatan`, tetapi tetap pilih 0 atau 1.
"""


def make_rating_sheets(test_asli: pd.DataFrame) -> dict:
    from src.pipeline import ExamQuestionPipeline

    ensure_dirs()
    pipe = ExamQuestionPipeline()
    rng = np.random.default_rng(RANDOM_STATE)
    # ~2 queries per course, then fill up to 50 at random (deterministic)
    per_course = [g.sample(min(2, len(g)), random_state=RANDOM_STATE) for _, g in test_asli.groupby("course_label")]
    chosen = pd.concat(per_course)
    rest = test_asli.drop(chosen.index)
    if len(chosen) < N_QUERIES and len(rest):
        chosen = pd.concat([chosen, rest.sample(min(N_QUERIES - len(chosen), len(rest)), random_state=RANDOM_STATE)])
    chosen = chosen.head(N_QUERIES)

    key_rows = []
    for _, q in chosen.iterrows():
        out = pipe.predict_and_retrieve(q["full_text"], top_k=TOP_K)  # exactly what the app shows
        for h in out["similar_questions"]:
            key_rows.append({
                "pair_id": f"p{len(key_rows) + 1:04d}", "query_id": q["sample_id"], "query_course": q["course_label"],
                "rank": h["rank"], "candidate_id": h["sample_id"], "candidate_course": h["course_label"],
                "app_status": out["status"],
                "query_text": q["question"] + "\nA. " + q["option_a"] + "\nB. " + q["option_b"]
                + "\nC. " + q["option_c"] + "\nD. " + q["option_d"],
                "candidate_text": h["question"] + "\nA. " + h["options"]["A"] + "\nB. " + h["options"]["B"]
                + "\nC. " + h["options"]["C"] + "\nD. " + h["options"]["D"],
            })
    key = pd.DataFrame(key_rows)
    key.to_csv(KEY_PATH, index=False)
    for i, path in enumerate(RATER_SHEETS):
        if path.exists():
            print(f"[Rating] {path.name} sudah ada, tidak ditimpa.")
            continue
        sheet = key[["pair_id", "query_text", "candidate_text"]].sample(frac=1.0, random_state=RANDOM_STATE + 100 * i)
        sheet.rename(columns={"query_text": "soal_kueri", "candidate_text": "soal_kandidat"}).assign(relevan="", catatan="").to_csv(path, index=False)
    RUBRIC_PATH.write_text(RUBRIC, encoding="utf-8")
    print(f"[Rating] {len(chosen)} kueri x {TOP_K} kandidat = {len(key)} pasang -> {[p.name for p in RATER_SHEETS]}")
    return {"n_queries": int(len(chosen)), "n_pairs": int(len(key)), "sheets": [str(p) for p in RATER_SHEETS]}


def hitung_p_at_5() -> pd.DataFrame:
    key = pd.read_csv(KEY_PATH)
    labels = {}
    for i, path in enumerate(RATER_SHEETS, start=1):
        s = pd.read_csv(path, dtype={"relevan": str})
        s["relevan"] = s["relevan"].str.strip()
        bad = s[~s["relevan"].isin(["0", "1"])]
        if len(bad):
            raise ValueError(f"{path.name}: {len(bad)} baris belum diisi 0/1 (contoh pair_id {bad['pair_id'].head(3).tolist()})")
        labels[f"rater{i}"] = s.set_index("pair_id")["relevan"].astype(int)
    df = key.join(pd.DataFrame(labels), on="pair_id")
    df["consensus"] = ((df["rater1"] + df["rater2"]) == 2).astype(int)   # strict: both say relevant

    def p_at_k(col):
        per_q = df.groupby("query_id")[col].sum() / TOP_K   # missing candidates count as non-relevant
        return float(per_q.mean()), float(per_q.std(ddof=1) / np.sqrt(len(per_q)))

    rows = []
    for col in ("rater1", "rater2", "consensus"):
        m, se = p_at_k(col)
        rows.append({"metric": f"P@{TOP_K}_{col}", "value": m, "ci_low": m - 1.96 * se, "ci_high": m + 1.96 * se})
    rows.append({"metric": "cohen_kappa", "value": float(cohen_kappa_score(df["rater1"], df["rater2"]))})
    rows.append({"metric": "proxy_same_course_at5", "value": float((df["candidate_course"] == df["query_course"]).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(EVAL_DIR / "retrieval_results.csv", index=False)
    df.to_csv(EVAL_DIR / "retrieval_judgements_merged.csv", index=False)
    print(out.round(4).to_string(index=False))
    if out.loc[out["metric"] == "cohen_kappa", "value"].iloc[0] < 0.4:
        print("PERINGATAN: kappa < 0.4 -> perjelas rubrik lalu nilai ulang ~20 kueri (lihat rencana Fase 6).")
    return out


# ----------------------------------------------------------------------------- round 2 (graded rubric)
N_RERATE = 20
RERATE_SHEETS = [MANUAL_DIR / "penilaian2_rater1.csv", MANUAL_DIR / "penilaian2_rater2.csv"]
RUBRIC2_PATH = MANUAL_DIR / "RUBRIK_PENILAIAN_v2.md"
RUBRIC2 = """# Rubrik penilaian "soal serupa" v2 (ronde 2, skala 0-1-2)

Ronde 1 (0/1) menghasilkan kappa 0,35: penilai berbeda pendapat terutama pada kandidat yang
**topiknya sama tetapi konsepnya berbeda**. Rubrik v2 memberi tingkat tersendiri untuk kasus itu.

Isi kolom `skor` dengan **2**, **1**, atau **0**. Jangan melihat lembar penilai lain.

| Skor | Arti | Contoh (dari catatan ronde 1) |
|---|---|---|
| **2** | **Konsep sama**: kandidat bisa dipakai untuk melatih konsep yang persis diuji kueri (boleh beda angka/konteks) | entalpi reaksi <-> hukum Hess; sifat estimator OLS <-> bias/konsistensi OLS; teori keadilan Rawls <-> Rawls (walau kandidat dari Filsafat) |
| **1** | **Topik/bab sama, konsep berbeda**: berguna sebagai latihan satu bab, tapi tidak melatih konsep kueri | worm <-> trojan (sama-sama malware); elastisitas silang <-> elastisitas harga; dua teknik sampling berbeda; struktur otak <-> fungsi lobus frontal |
| **0** | **Tidak berkaitan**: bab berbeda, atau hanya kata-katanya yang mirip | entalpi <-> tata nama senyawa; lobi (praktik humas) <-> model PR dua arah |

Aturan bantu:
- Nilai berdasarkan **konsep yang diuji**, bukan mata kuliah asal kandidat.
- Soal hafalan fakta (mis. jarak Andromeda) dinilai 2 hanya bila kandidat menguji fakta/konsep yang sama; bila hanya satu bab, 1.
- Ragu antara dua skor -> pilih yang lebih rendah dan tulis alasan di `catatan`.
"""


def make_rerate_sheets() -> dict:
    """Round 2: the same pairs for a random subset of 20 queries, re-rated on a 0/1/2 scale."""
    key = pd.read_csv(KEY_PATH)
    queries = pd.Series(key["query_id"].unique()).sample(N_RERATE, random_state=RANDOM_STATE)
    sub = key[key["query_id"].isin(queries)]
    for i, path in enumerate(RERATE_SHEETS):
        if path.exists():
            print(f"[Rating-v2] {path.name} sudah ada, tidak ditimpa.")
            continue
        sheet = sub[["pair_id", "query_text", "candidate_text"]].sample(frac=1.0, random_state=RANDOM_STATE + 500 + 100 * i)
        sheet.rename(columns={"query_text": "soal_kueri", "candidate_text": "soal_kandidat"}).assign(skor="", catatan="").to_csv(path, index=False)
    RUBRIC2_PATH.write_text(RUBRIC2, encoding="utf-8")
    print(f"[Rating-v2] {N_RERATE} kueri x {TOP_K} = {len(sub)} pasang -> {[p.name for p in RERATE_SHEETS]}")
    return {"n_queries": N_RERATE, "n_pairs": int(len(sub))}


def hitung_p_at_5_v2() -> pd.DataFrame:
    key = pd.read_csv(KEY_PATH)
    scores = {}
    for i, path in enumerate(RERATE_SHEETS, start=1):
        s = pd.read_csv(path, dtype={"skor": str})
        s["skor"] = s["skor"].str.strip()
        bad = s[~s["skor"].isin(["0", "1", "2"])]
        if len(bad):
            raise ValueError(f"{path.name}: {len(bad)} baris belum diisi 0/1/2")
        scores[f"rater{i}"] = s.set_index("pair_id")["skor"].astype(int)
    df = key.join(pd.DataFrame(scores), on="pair_id", how="inner")
    rows = []
    for name, cut in (("strict_konsep_sama", 2), ("lenient_topik_sama", 1)):
        b1, b2 = (df["rater1"] >= cut).astype(int), (df["rater2"] >= cut).astype(int)
        for col, v in (("rater1", b1), ("rater2", b2), ("consensus", b1 & b2)):
            per_q = v.groupby(df["query_id"]).sum() / TOP_K
            m, se = float(per_q.mean()), float(per_q.std(ddof=1) / np.sqrt(len(per_q)))
            rows.append({"round": 2, "metric": f"P@{TOP_K}_{name}_{col}", "value": m, "ci_low": m - 1.96 * se, "ci_high": m + 1.96 * se})
        rows.append({"round": 2, "metric": f"cohen_kappa_{name}", "value": float(cohen_kappa_score(b1, b2))})
    rows.append({"round": 2, "metric": "weighted_kappa_quadratic_0_1_2",
                 "value": float(cohen_kappa_score(df["rater1"], df["rater2"], weights="quadratic"))})
    out = pd.DataFrame(rows)
    out.to_csv(EVAL_DIR / "retrieval_results_v2.csv", index=False)
    df.to_csv(EVAL_DIR / "retrieval_judgements_v2_merged.csv", index=False)
    print(out.round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    import sys as _sys

    if "--v2-sheets" in _sys.argv:
        make_rerate_sheets()
    elif "--v2" in _sys.argv:
        hitung_p_at_5_v2()
    else:
        hitung_p_at_5()
