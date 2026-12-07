import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ARTIFACTS_DIR,
    COURSE_LABELS,
    ID2LABEL,
    INDOBERT_BACKBONE,
    INDOBERT_CHECKPOINT_DIR,
    INDOBERT_MODEL_DIR,
    LABEL2ID,
    RANDOM_STATE,
    TRAIN_REF_PATH,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _set_deterministic_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def _compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "weighted_f1": float(f1_score(labels, preds, average="weighted")),
    }


def run_train_indobert() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    _set_deterministic_seeds(RANDOM_STATE)

    train_ref_df = pd.read_parquet(TRAIN_REF_PATH)
    tr_df, val_df = train_test_split(
        train_ref_df,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=train_ref_df["label_id"],
    )
    tr_df = tr_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    print(
        f"[TrainIndoBERT] Backbone='{INDOBERT_BACKBONE}' | "
        f"train={len(tr_df)}, internal_val={len(val_df)} | CUDA={torch.cuda.is_available()}"
    )

    tokenizer = AutoTokenizer.from_pretrained(INDOBERT_BACKBONE)
    model = AutoModelForSequenceClassification.from_pretrained(
        INDOBERT_BACKBONE,
        num_labels=len(COURSE_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    def tokenize_batch(batch: dict) -> dict:
        return tokenizer(
            batch["full_text"],
            max_length=256,
            truncation=True,
        )

    tr_ds = Dataset.from_pandas(
        tr_df[["full_text", "label_id"]].rename(columns={"label_id": "labels"}),
        preserve_index=False,
    ).map(tokenize_batch, batched=True, remove_columns=["full_text"])

    val_ds = Dataset.from_pandas(
        val_df[["full_text", "label_id"]].rename(columns={"label_id": "labels"}),
        preserve_index=False,
    ).map(tokenize_batch, batched=True, remove_columns=["full_text"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    if INDOBERT_CHECKPOINT_DIR.exists():
        shutil.rmtree(INDOBERT_CHECKPOINT_DIR, ignore_errors=True)

    training_args = TrainingArguments(
        output_dir=str(INDOBERT_CHECKPOINT_DIR),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=5,
        weight_decay=0.01,
        warmup_steps=0.1,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        seed=RANDOM_STATE,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tr_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    train_output = trainer.train()
    val_metrics = trainer.evaluate()

    if INDOBERT_MODEL_DIR.exists():
        shutil.rmtree(INDOBERT_MODEL_DIR, ignore_errors=True)
    INDOBERT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(INDOBERT_MODEL_DIR))
    tokenizer.save_pretrained(str(INDOBERT_MODEL_DIR))

    shutil.rmtree(INDOBERT_CHECKPOINT_DIR, ignore_errors=True)

    summary = {
        "backbone": INDOBERT_BACKBONE,
        "train_samples": int(len(tr_df)),
        "val_samples": int(len(val_df)),
        "train_runtime_sec": round(float(train_output.metrics.get("train_runtime", 0.0)), 2),
        "val_loss": round(float(val_metrics.get("eval_loss", 0.0)), 4),
        "val_accuracy": round(float(val_metrics.get("eval_accuracy", 0.0)), 4),
        "val_macro_f1": round(float(val_metrics.get("eval_macro_f1", 0.0)), 4),
        "val_weighted_f1": round(float(val_metrics.get("eval_weighted_f1", 0.0)), 4),
        "model_dir": str(INDOBERT_MODEL_DIR),
    }

    print("\n[TrainIndoBERT] Fine-tuning selesai:")
    print(f"  - Train runtime (s) : {summary['train_runtime_sec']}")
    print(f"  - Val Accuracy      : {summary['val_accuracy']:.4f}")
    print(f"  - Val Macro F1      : {summary['val_macro_f1']:.4f}")
    print(f"  - Val Weighted F1   : {summary['val_weighted_f1']:.4f}")
    print(f"  - Model disimpan ke : {INDOBERT_MODEL_DIR}")

    return summary


if __name__ == "__main__":
    run_train_indobert()
