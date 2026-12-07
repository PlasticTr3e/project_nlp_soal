import json
import random
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ALL_SUBJECT_TO_COURSE,
    ARTIFACTS_DIR,
    COURSE_LABELS,
    DATASET_CONFIG,
    DATASET_NAME,
    ID2LABEL,
    LABEL2ID,
    LABEL_MAPPING_PATH,
    MMLU_PROX_CONFIG,
    MMLU_PROX_DATASET_NAME,
    MMLU_PROX_SRC_TO_COURSE,
    RANDOM_STATE,
    SUBJECT_TO_COURSE,
    TEST_EVAL_PATH,
    TRAIN_REF_PATH,
)

SELECTED_COLUMNS = [
    "sample_id",
    "dataset_source",
    "source_split",
    "subject",
    "course_label",
    "label_id",
    "question",
    "option_a",
    "option_b",
    "option_c",
    "option_d",
    "answer",
    "full_text",
]


def build_full_text(row: pd.Series) -> str:
    return (
        f"{row['question']} "
        f"A. {row['option_a']} "
        f"B. {row['option_b']} "
        f"C. {row['option_c']} "
        f"D. {row['option_d']}"
    )


def _load_global_mmlu_id() -> pd.DataFrame:
    print(f"[DataPrep] Memuat '{DATASET_NAME}' (config='{DATASET_CONFIG}')...")
    dataset_dict = load_dataset(DATASET_NAME, DATASET_CONFIG)
    available_splits = list(dataset_dict.keys())
    print(f"[DataPrep] Global-MMLU split tersedia: {available_splits}")

    split_frames: list[pd.DataFrame] = []
    for split_name, split_ds in dataset_dict.items():
        frame = split_ds.to_pandas()
        frame["source_split"] = split_name
        split_frames.append(frame)

    combined = pd.concat(split_frames, ignore_index=True)
    filtered = combined[combined["subject"].isin(SUBJECT_TO_COURSE)].copy()
    filtered["dataset_source"] = "global_mmlu_id"
    filtered["course_label"] = filtered["subject"].map(SUBJECT_TO_COURSE)
    filtered["label_id"] = filtered["course_label"].map(LABEL2ID).astype(int)
    filtered["full_text"] = filtered.apply(build_full_text, axis=1)
    return filtered[SELECTED_COLUMNS].reset_index(drop=True)


def _normalize_mmlu_prox_row(row: pd.Series) -> dict:
    raw_opts = [row[f"option_{i}"] for i in range(10)]
    ans_idx = int(row["answer_index"])
    gold_opt = str(raw_opts[ans_idx]).strip()

    distractors = [
        str(opt).strip()
        for idx, opt in enumerate(raw_opts)
        if idx != ans_idx and pd.notna(opt) and str(opt).strip() != ""
    ]
    if len(distractors) < 3:
        raise ValueError(f"MMLU-ProX row {row['question_id']} memiliki kurang dari 3 distraktor valid.")

    qid = int(row["question_id"])
    rng = random.Random(RANDOM_STATE + qid)
    sampled_distractors = rng.sample(distractors, 3)

    tagged_opts = [(gold_opt, True)] + [(d, False) for d in sampled_distractors]
    rng.shuffle(tagged_opts)

    new_ans_idx = next(i for i, (_, is_gold) in enumerate(tagged_opts) if is_gold)
    answer_letter = ["A", "B", "C", "D"][new_ans_idx]
    four_opts = [opt for opt, _ in tagged_opts]

    src_name = str(row["src"])
    course_label = MMLU_PROX_SRC_TO_COURSE[src_name]
    normalized = {
        "sample_id": f"mmlu_prox/{src_name}/{qid}",
        "dataset_source": "mmlu_prox_id",
        "source_split": "test",
        "subject": src_name,
        "course_label": course_label,
        "label_id": int(LABEL2ID[course_label]),
        "question": str(row["question"]).strip(),
        "option_a": four_opts[0],
        "option_b": four_opts[1],
        "option_c": four_opts[2],
        "option_d": four_opts[3],
        "answer": answer_letter,
    }
    normalized["full_text"] = build_full_text(pd.Series(normalized))
    return normalized


def _load_mmlu_prox_stemez_id() -> pd.DataFrame:
    print(f"[DataPrep] Memuat '{MMLU_PROX_DATASET_NAME}' (config='{MMLU_PROX_CONFIG}', split='test')...")
    ds_prox = load_dataset(MMLU_PROX_DATASET_NAME, MMLU_PROX_CONFIG, split="test").to_pandas()
    filtered = ds_prox[ds_prox["src"].isin(MMLU_PROX_SRC_TO_COURSE)].copy()
    records = [_normalize_mmlu_prox_row(row) for _, row in filtered.iterrows()]
    return pd.DataFrame(records, columns=SELECTED_COLUMNS)


def run_data_prep() -> tuple[pd.DataFrame, pd.DataFrame]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    gm_df = _load_global_mmlu_id()
    prox_df = _load_mmlu_prox_stemez_id()

    combined_df = pd.concat([gm_df, prox_df], ignore_index=True)
    combined_df["_norm_q"] = combined_df["question"].astype(str).str.strip().str.lower()
    before_dedup = len(combined_df)
    combined_df = (
        combined_df.drop_duplicates(subset=["_norm_q"], keep="first")
        .drop(columns=["_norm_q"])
        .reset_index(drop=True)
    )
    dropped_dups = before_dedup - len(combined_df)
    if dropped_dups > 0:
        print(f"[DataPrep] Menghapus {dropped_dups} pertanyaan duplikat lintas sumber.")

    train_ref_df, test_eval_df = train_test_split(
        combined_df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=combined_df["subject"],
    )
    train_ref_df = train_ref_df.reset_index(drop=True)
    test_eval_df = test_eval_df.reset_index(drop=True)

    train_ref_df.to_parquet(TRAIN_REF_PATH, index=False)
    test_eval_df.to_parquet(TEST_EVAL_PATH, index=False)

    label_mapping = {
        "course_labels": COURSE_LABELS,
        "label2id": LABEL2ID,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "subject_to_course": ALL_SUBJECT_TO_COURSE,
        "dataset_sources": ["global_mmlu_id", "mmlu_prox_id"],
    }
    LABEL_MAPPING_PATH.write_text(
        json.dumps(label_mapping, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    source_summary = pd.DataFrame(
        {
            "total": combined_df["dataset_source"].value_counts(),
            "train_ref (80%)": train_ref_df["dataset_source"].value_counts(),
            "test_eval (20%)": test_eval_df["dataset_source"].value_counts(),
        }
    )

    course_summary = pd.DataFrame(
        {
            "total": combined_df["course_label"].value_counts(),
            "train_ref (80%)": train_ref_df["course_label"].value_counts(),
            "test_eval (20%)": test_eval_df["course_label"].value_counts(),
        }
    ).reindex(COURSE_LABELS)

    subject_summary = pd.DataFrame(
        {
            "course_label": pd.Series(ALL_SUBJECT_TO_COURSE),
            "total": combined_df["subject"].value_counts(),
            "train_ref": train_ref_df["subject"].value_counts(),
            "test_eval": test_eval_df["subject"].value_counts(),
        }
    )

    print(
        f"\n[DataPrep] Total soal multi-sumber: {len(combined_df)} "
        f"(train_ref={len(train_ref_df)}, test_eval={len(test_eval_df)})"
    )
    print("\nDistribusi per Sumber Dataset")
    print(source_summary.to_string())
    print("\nDistribusi per Mata Kuliah Target")
    print(course_summary.to_string())
    print("\nDistribusi per Subjek / Sumber Asli")
    print(subject_summary.to_string())
    print(
        f"\n[DataPrep] Disimpan ke:\n"
        f"  - {TRAIN_REF_PATH}\n"
        f"  - {TEST_EVAL_PATH}\n"
        f"  - {LABEL_MAPPING_PATH}"
    )

    return train_ref_df, test_eval_df


if __name__ == "__main__":
    run_data_prep()
