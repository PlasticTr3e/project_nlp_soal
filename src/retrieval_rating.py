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


if __name__ == "__main__":
    hitung_p_at_5()
