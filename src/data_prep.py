"""Fase 1-2 data preparation (V3).

Produces frozen splits under data/processed/:
  train / val / test_terj  : Global-MMLU `id`, 25 subjects -> 23 courses, stratified 70/15/15 by subject
  ood_val / ood_test       : IndoMMLU school-level items outside the 23 courses (half for tuning, half for testing)
  test_asli                : team-written native Indonesian questions (only if data/manual/test_asli.csv exists)
  catalog                  : train + val + test_terj (what the app browses and searches)

Rules: no augmentation, no LLM-generated data, every split is deterministic (seed 42).
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    AUDIT_DROP_CSV,
    AUDIT_SAMPLE_CSV,
    BANK_SOAL_CSV,
    CATALOG_PATH,
    COURSE_LABELS,
    COURSE_TO_RUMPUN,
    DATASET_STATS_CSV,
    GMMLU_FILES,
    GMMLU_LICENSE,
    GMMLU_REPO,
    ID2LABEL,
    INDOMMLU_FILE,
    INDOMMLU_LICENSE,
    INDOMMLU_REPO,
    LABEL2ID,
    LABEL_MAPPING_PATH,
    LEAKAGE_COSINE,
    NEAR_DUP_COSINE,
    NEAR_DUP_CSV,
    OOD_LEVEL_KEYWORDS,
    OOD_N_TOTAL,
    OOD_SUBJECTS,
    OOD_TEST_PATH,
    OOD_VAL_PATH,
    PROCESSED_DIR,
    RANDOM_STATE,
    RUMPUN_LABELS,
    RUMPUN_TO_COURSES,
    SPLIT_FRACTIONS,
    SUBJECT_TO_COURSE,
    TEST_ASLI_CSV,
    TEST_ASLI_MIRIP_CSV,
    TEST_ASLI_PATH,
    TEST_TERJ_PATH,
    TRAIN_PATH,
    VAL_PATH,
    ensure_dirs,
)
from src.features import build_full_text, normalize_text

COLUMNS = [
    "sample_id", "dataset_source", "origin", "license", "author", "source_split", "split",
    "subject", "course_label", "rumpun", "label_id",
    "question", "option_a", "option_b", "option_c", "option_d", "answer", "full_text", "kunci_diverifikasi",
]
OPTION_COLS = ["option_a", "option_b", "option_c", "option_d"]
AUDIT_PER_SUBJECT = 10


# ----------------------------------------------------------------------------- download
def _hf_file(repo: str, filename: str) -> str:
    """Download a dataset file from the Hugging Face Hub (cached). Falls back to the public URL."""
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
    except Exception as exc:  # offline cache miss or missing package
        print(f"[DataPrep] hf_hub_download gagal ({exc}); memakai URL langsung.")
        return f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}"


def _read(path_or_url: str) -> pd.DataFrame:
    return pd.read_parquet(path_or_url) if str(path_or_url).endswith(".parquet") else pd.read_csv(path_or_url)


# ----------------------------------------------------------------------------- Global-MMLU
def load_global_mmlu() -> tuple[pd.DataFrame, dict]:
    frames = []
    for split_name, fname in GMMLU_FILES.items():
        f = _read(_hf_file(GMMLU_REPO, fname))
        f["source_split"] = split_name
        frames.append(f)
    raw = pd.concat(frames, ignore_index=True)
    log = {"gmmlu_rows_all_subjects": int(len(raw))}

    df = raw[raw["subject"].isin(SUBJECT_TO_COURSE)].copy()
    log["gmmlu_rows_25_subjects"] = int(len(df))

    # Culturally-sensitive items (labelled "CS" by Global-MMLU annotators) need US/Western context: drop.
    cs_mask = df["cultural_sensitivity_label"].astype(str).eq("CS")
    log["dropped_culturally_sensitive"] = int(cs_mask.sum())
    df = df[~cs_mask].copy()

    df["dataset_source"] = "global_mmlu_id"
    df["origin"] = "terjemahan"
    df["license"] = GMMLU_LICENSE
    df["author"] = "Global-MMLU (CohereLabs)"
    df["course_label"] = df["subject"].map(SUBJECT_TO_COURSE)
    df["rumpun"] = df["course_label"].map(COURSE_TO_RUMPUN)
    df["label_id"] = df["course_label"].map(LABEL2ID).astype(int)
    df["answer"] = df["answer"].astype(str).str.strip().str.upper()
    df["full_text"] = [
        build_full_text(q, a, b, c, d)
        for q, a, b, c, d in zip(df["question"], df["option_a"], df["option_b"], df["option_c"], df["option_d"])
    ]
    df["split"] = ""
    df["kunci_diverifikasi"] = False
    return df.reset_index(drop=True), log


def write_audit_sample(df: pd.DataFrame) -> None:
    """10 items per subject for the manual audit (Fase 2). Written once; never overwritten."""
    if AUDIT_SAMPLE_CSV.exists():
        print(f"[DataPrep] {AUDIT_SAMPLE_CSV.name} sudah ada, tidak ditimpa.")
        return
    sample = pd.concat(
        [g.sample(min(len(g), AUDIT_PER_SUBJECT), random_state=RANDOM_STATE) for _, g in df.groupby("subject")]
    ).sort_values(["course_label", "subject"])
    out = sample[["sample_id", "subject", "course_label", "question", *OPTION_COLS, "answer"]].copy()
    for col in ("cek_terjemahan", "cek_level", "cek_kunci", "buang", "alasan"):
        out[col] = ""
    out.to_csv(AUDIT_SAMPLE_CSV, index=False)
    print(f"[DataPrep] Sampel audit ditulis: {AUDIT_SAMPLE_CSV} ({len(out)} baris)")


def apply_audit_drops(df: pd.DataFrame, log: dict) -> pd.DataFrame:
    if not AUDIT_DROP_CSV.exists():
        pd.DataFrame(columns=["sample_id", "alasan"]).to_csv(AUDIT_DROP_CSV, index=False)
        log["dropped_audit"] = 0
        log["audit_status"] = "BELUM DIAUDIT (audit_buang.csv kosong)"
        return df
    drops = pd.read_csv(AUDIT_DROP_CSV, dtype=str)
    ids = set(drops["sample_id"].dropna().str.strip())
    unknown = ids - set(df["sample_id"])
    if unknown:
        print(f"[DataPrep] PERINGATAN: {len(unknown)} sample_id di audit_buang.csv tidak dikenal: {sorted(unknown)[:5]}")
    mask = df["sample_id"].isin(ids)
    log["dropped_audit"] = int(mask.sum())
    log["audit_status"] = "audit_buang.csv diterapkan" if ids else "BELUM DIAUDIT (audit_buang.csv kosong)"
    if ids and AUDIT_SAMPLE_CSV.exists():
        audited = set(pd.read_csv(AUDIT_SAMPLE_CSV, dtype=str)["sample_id"])
        df.loc[df["sample_id"].isin(audited) & ~mask, "kunci_diverifikasi"] = True
        log["audited_kept_verified"] = int(df["kunci_diverifikasi"].sum())
    return df[~mask].copy()


# Systematic corruptions found during the manual audit, now detected in ALL items:
_MON = r"(?:jan|feb|mar|apr|mei|may|jun|jul|agu|aug|agt|sep|okt|oct|nov|des|dec)"
_EXCEL_DATE = re.compile(rf"(?<![\w/])(?:\d{{1,2}}-{_MON}|{_MON}-\d{{1,2}})(?!\w)", re.I)   # fractions turned into dates
_EXCEL_ERR = re.compile(r"#(?:nama|name|value|nilai|ref|n/a|div/0|num|null)[?!]?", re.I)       # spreadsheet error strings
_COMBO = re.compile(r"^\s*(?:[1-4]|I{1,3}|IV)(?:\s*(?:,|dan|&)\s*(?:[1-4]|I{1,3}|IV))+\s*(?:saja)?\s*$")
_ENUM = re.compile(r"(?:^|\s|\n)(?:\(?(?:1|I|i)[\.\)]|\(1\))")


def drop_auto_detected(df: pd.DataFrame, log: dict) -> pd.DataFrame:
    """Rule-based filters for the corruption types the audit revealed (D1). Logged to data/processed/auto_buang.csv."""
    opts = df[OPTION_COLS].astype(str)
    text = df["question"].astype(str) + " " + opts.agg(" ".join, axis=1)
    reasons = pd.Series("", index=df.index)
    reasons[text.str.contains(_EXCEL_DATE)] = "D1-auto: pecahan berubah jadi tanggal Excel"
    reasons[text.str.contains(_EXCEL_ERR)] = "D1-auto: error spreadsheet (#NAME?)"
    combo_opts = opts.apply(lambda c: c.str.strip().str.match(_COMBO)).sum(axis=1) >= 2
    reasons[combo_opts & ~df["question"].astype(str).str.contains(_ENUM)] = "D1-auto: daftar pernyataan 1-4 hilang"
    hit = reasons != ""
    df.loc[hit, ["sample_id", "subject"]].assign(alasan=reasons[hit]).to_csv(PROCESSED_DIR / "auto_buang.csv", index=False)
    log["dropped_auto_detected"] = int(hit.sum())
    log["dropped_auto_detected_by_reason"] = reasons[hit].value_counts().to_dict()
    return df[~hit].copy()


def deduplicate(df: pd.DataFrame, log: dict) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset=["full_text"], keep="first").reset_index(drop=True)
    log["dropped_exact_duplicates"] = int(before - len(df))

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    X = vec.fit_transform(df["full_text"])
    sim = (X @ X.T).tocoo()
    pairs = [(i, j, v) for i, j, v in zip(sim.row, sim.col, sim.data) if i < j and v >= NEAR_DUP_COSINE]
    drop_idx: set[int] = set()
    rows = []
    for i, j, v in sorted(pairs, key=lambda t: (t[0], t[1])):
        if i in drop_idx:
            continue
        drop_idx.add(j)
        rows.append({
            "kept_id": df.at[i, "sample_id"], "dropped_id": df.at[j, "sample_id"], "cosine": round(float(v), 4),
            "kept_course": df.at[i, "course_label"], "dropped_course": df.at[j, "course_label"],
            "kept_text": df.at[i, "full_text"][:200], "dropped_text": df.at[j, "full_text"][:200],
        })
    pd.DataFrame(rows).to_csv(NEAR_DUP_CSV, index=False)
    log["dropped_near_duplicates"] = len(drop_idx)
    log["near_duplicates_cross_course"] = int(sum(r["kept_course"] != r["dropped_course"] for r in rows))
    return df.drop(index=sorted(drop_idx)).reset_index(drop=True)


def split_gmmlu(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr_frac, va_frac, te_frac = SPLIT_FRACTIONS
    train, rest = train_test_split(
        df, test_size=va_frac + te_frac, random_state=RANDOM_STATE, stratify=df["subject"]
    )
    val, test = train_test_split(
        rest, test_size=te_frac / (va_frac + te_frac), random_state=RANDOM_STATE, stratify=rest["subject"]
    )
    out = []
    for name, part in (("train", train), ("val", val), ("test_terj", test)):
        part = part.copy()
        part["split"] = name
        out.append(part.reset_index(drop=True))
    return tuple(out)


# ----------------------------------------------------------------------------- IndoMMLU OOD
_OPT_RE = re.compile(r"(?m)^\s*([A-E])\s*[\.\)]\s*")


def _parse_indommlu_options(jawaban: str) -> dict[str, str]:
    text = str(jawaban)
    marks = list(_OPT_RE.finditer(text))
    opts = {}
    for k, m in enumerate(marks):
        end = marks[k + 1].start() if k + 1 < len(marks) else len(text)
        opts[m.group(1)] = text[m.end():end].strip()
    return opts


def load_ood() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw = _read(_hf_file(INDOMMLU_REPO, INDOMMLU_FILE))
    level_ok = raw["level"].astype(str).apply(lambda s: any(k in s for k in OOD_LEVEL_KEYWORDS))
    pool = raw[raw["subject"].isin(OOD_SUBJECTS) & level_ok].copy()
    log = {"ood_pool_size": int(len(pool)), "ood_pool_per_subject": pool["subject"].value_counts().to_dict()}

    rows = []
    for _, r in pool.iterrows():
        opts = _parse_indommlu_options(r["jawaban"])
        gold = str(r["kunci"]).strip().upper()
        if gold not in opts or len(opts) < 4:
            continue
        # Normalize to exactly 4 options (gold + first 3 distractors) so the OOD set
        # cannot be detected from format (5 options) instead of content.
        rng = random.Random(RANDOM_STATE + int(r["id"]) if str(r["id"]).isdigit() else RANDOM_STATE)
        distractors = [opts[k] for k in sorted(opts) if k != gold][:3]
        four = [(opts[gold], True)] + [(d, False) for d in distractors]
        rng.shuffle(four)
        ans = "ABCD"[[g for _, g in four].index(True)]
        q = str(r["soal"]).strip()
        rows.append({
            "sample_id": f"indommlu/{r['id']}", "dataset_source": "indommlu", "origin": "asli_sekolah",
            "license": INDOMMLU_LICENSE, "author": f"IndoMMLU ({r['sumber']})", "source_split": "-",
            "subject": f"indommlu_{r['subject']}", "course_label": "DI_LUAR_CAKUPAN", "rumpun": "DI_LUAR_CAKUPAN",
            "label_id": -1, "question": q, "option_a": four[0][0], "option_b": four[1][0],
            "option_c": four[2][0], "option_d": four[3][0], "answer": ans,
            "full_text": build_full_text(q, four[0][0], four[1][0], four[2][0], four[3][0]),
            "kunci_diverifikasi": False,
        })
    ood = pd.DataFrame(rows).drop_duplicates("full_text")
    n = min(OOD_N_TOTAL, len(ood))
    ood = pd.concat([
        g.sample(min(len(g), max(2, round(n * len(g) / len(ood)))), random_state=RANDOM_STATE)
        for _, g in ood.groupby("subject")
    ])
    ood_val, ood_test = train_test_split(ood, test_size=0.5, random_state=RANDOM_STATE, stratify=ood["subject"])
    ood_val, ood_test = ood_val.copy(), ood_test.copy()
    ood_val["split"], ood_test["split"] = "ood_val", "ood_test"
    log["ood_val"] = int(len(ood_val))
    log["ood_test"] = int(len(ood_test))
    return ood_val.reset_index(drop=True), ood_test.reset_index(drop=True), log


# ----------------------------------------------------------------------------- native test set
REQUIRED_ASLI_COLS = ["id", "question", *OPTION_COLS, "answer", "course", "topic", "author", "reviewer", "source_ref"]


def load_test_asli(gmmlu_all: pd.DataFrame) -> tuple[pd.DataFrame | None, dict]:
    if not TEST_ASLI_CSV.exists():
        return None, {"test_asli": "belum ada (data/manual/test_asli.csv)"}
    raw = pd.read_csv(TEST_ASLI_CSV, dtype=str).fillna("")
    problems = []
    missing = [c for c in REQUIRED_ASLI_COLS if c not in raw.columns]
    if missing:
        raise ValueError(f"test_asli.csv tidak punya kolom: {missing}")
    raw["answer"] = raw["answer"].str.strip().str.upper()
    raw["course"] = raw["course"].str.strip()
    for i, r in raw.iterrows():
        if r["course"] not in LABEL2ID:
            problems.append(f"baris {i + 2} ({r['id']}): course '{r['course']}' tidak dikenal")
        if r["answer"] not in list("ABCD"):
            problems.append(f"baris {i + 2} ({r['id']}): answer '{r['answer']}' bukan A-D")
        if not r["question"].strip() or any(not r[c].strip() for c in OPTION_COLS):
            problems.append(f"baris {i + 2} ({r['id']}): soal/opsi kosong")
    if raw["id"].duplicated().any():
        problems.append(f"id ganda: {raw.loc[raw['id'].duplicated(), 'id'].tolist()}")
    if problems:
        raise ValueError("test_asli.csv bermasalah:\n  " + "\n  ".join(problems))

    df = pd.DataFrame({
        "sample_id": "asli/" + raw["id"], "dataset_source": "tim", "origin": "asli",
        "license": "CC BY 4.0 (tim)", "author": raw["author"], "source_split": "-", "split": "test_asli",
        "subject": "asli_" + raw["course"], "course_label": raw["course"],
        "rumpun": raw["course"].map(COURSE_TO_RUMPUN), "label_id": raw["course"].map(LABEL2ID).astype(int),
        "question": raw["question"], "option_a": raw["option_a"], "option_b": raw["option_b"],
        "option_c": raw["option_c"], "option_d": raw["option_d"], "answer": raw["answer"],
    })
    df["full_text"] = [build_full_text(*row) for row in df[["question", *OPTION_COLS]].itertuples(index=False)]
    df["kunci_diverifikasi"] = True   # written and peer-reviewed by the team

    # Leakage check: a native item that is (almost) a copy of a Global-MMLU item is not a fair test item.
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(gmmlu_all["full_text"])
    sim = (vec.transform(df["full_text"]) @ vec.transform(gmmlu_all["full_text"]).T).toarray()
    best = sim.argmax(axis=1)
    mirip = pd.DataFrame({
        "asli_id": df["sample_id"], "cosine": sim.max(axis=1).round(4),
        "gmmlu_id": gmmlu_all["sample_id"].to_numpy()[best],
        "asli_text": df["full_text"].str[:200], "gmmlu_text": gmmlu_all["full_text"].to_numpy()[best],
    }).sort_values("cosine", ascending=False)
    flagged = mirip[mirip["cosine"] >= LEAKAGE_COSINE]
    flagged.to_csv(TEST_ASLI_MIRIP_CSV, index=False)
    per_course = df["course_label"].value_counts().reindex(COURSE_LABELS, fill_value=0)
    log = {
        "test_asli": int(len(df)),
        "test_asli_flagged_mirip": int(len(flagged)),
        "test_asli_courses_below_10": per_course[per_course < 10].to_dict(),
    }
    if len(flagged):
        print(f"[DataPrep] PERINGATAN: {len(flagged)} soal asli terlalu mirip Global-MMLU -> tulis ulang. Lihat {TEST_ASLI_MIRIP_CSV}")
    return df[COLUMNS].reset_index(drop=True), log


# ----------------------------------------------------------------------------- main
def run_data_prep() -> dict:
    ensure_dirs()
    gm, log = load_global_mmlu()
    write_audit_sample(gm)
    gm = apply_audit_drops(gm, log)
    gm = drop_auto_detected(gm, log)
    gm = deduplicate(gm, log)
    train, val, test_terj = split_gmmlu(gm)
    ood_val, ood_test, ood_log = load_ood()
    log.update(ood_log)
    test_asli, asli_log = load_test_asli(pd.concat([train, val, test_terj]))
    log.update(asli_log)

    for path, part in ((TRAIN_PATH, train), (VAL_PATH, val), (TEST_TERJ_PATH, test_terj),
                       (OOD_VAL_PATH, ood_val), (OOD_TEST_PATH, ood_test)):
        part[COLUMNS].to_parquet(path, index=False)
    if test_asli is not None:
        test_asli.to_parquet(TEST_ASLI_PATH, index=False)
    elif TEST_ASLI_PATH.exists():
        TEST_ASLI_PATH.unlink()

    catalog = pd.concat([train, val, test_terj], ignore_index=True)[COLUMNS]
    catalog.to_parquet(CATALOG_PATH, index=False)

    everything = pd.concat([p for p in (train, val, test_terj, test_asli, ood_val, ood_test) if p is not None])
    bank = everything.rename(columns={"sample_id": "id", "course_label": "course", "full_text": "text",
                                      "dataset_source": "source"})
    bank[["id", "question", *OPTION_COLS, "answer", "kunci_diverifikasi", "course", "rumpun", "subject", "origin",
          "source", "license", "author", "split", "text"]].to_csv(BANK_SOAL_CSV, index=False)

    in_scope = everything[everything["label_id"] >= 0]
    stats = pd.crosstab([in_scope["rumpun"], in_scope["course_label"]], in_scope["split"], margins=True, margins_name="TOTAL")
    stats.to_csv(DATASET_STATS_CSV)

    LABEL_MAPPING_PATH.write_text(json.dumps({
        "course_labels": COURSE_LABELS, "rumpun_labels": RUMPUN_LABELS,
        "label2id": LABEL2ID, "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "course_to_rumpun": COURSE_TO_RUMPUN, "rumpun_to_courses": RUMPUN_TO_COURSES,
        "subject_to_course": SUBJECT_TO_COURSE,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    log.update({"train": len(train), "val": len(val), "test_terj": len(test_terj), "catalog": len(catalog)})
    (DATASET_STATS_CSV.parent / "data_prep_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False, default=int))

    print("\n[DataPrep] RINGKASAN")
    for k, v in log.items():
        if not isinstance(v, dict):
            print(f"  - {k}: {v}")
    print("\n[DataPrep] Jumlah per mata kuliah x split:")
    print(stats.to_string())
    return log


if __name__ == "__main__":
    run_data_prep()
