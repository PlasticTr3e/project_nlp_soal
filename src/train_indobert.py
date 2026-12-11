"""Fase 3: fine-tune IndoBERT as the deep-learning COMPARATOR (paper only, not used by the app).

Same train / val split as the SVM. Three seeds; every seed is saved so Fase 5 can predict on the
test sets without retraining. Fixed settings (no tuning on test): lr 2e-5, batch 16, <=5 epochs,
10% warmup, weight decay 0.01, early stopping (patience 2) on val macro-F1, class-weighted loss.
Outputs: artifacts/indobert_s{seed}/ (gitignored, ~500 MB each), indobert_seeds.json, tau_indobert.json,
         eval/preds/indobert_s{seed}_{val,ood_val}.npz, figures/indobert_loss_s{seed}.png
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import transformers
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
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
    COURSE_TO_RUMPUN,
    FIG_DIR,
    ID2LABEL,
    INDOBERT_BACKBONE,
    INDOBERT_CHECKPOINT_DIR,
    INDOBERT_DIR_TEMPLATE,
    INDOBERT_SEEDS,
    INDOBERT_SUMMARY_PATH,
    LABEL2ID,
    OOD_VAL_PATH,
    PREDS_DIR,
    RUMPUN_LABELS,
    TAU_INDOBERT_PATH,
    TRAIN_PATH,
    VAL_PATH,
    ensure_dirs,
)
from src.decision import choose_tau, rumpun_proba

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
TRANSFORMERS_MAJOR = int(transformers.__version__.split(".")[0])


def _metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": float(accuracy_score(labels, preds)), "macro_f1": float(f1_score(labels, preds, average="macro"))}


class WeightedTrainer(Trainer):
    """Cross-entropy with inverse-frequency class weights (Psikologi Umum is ~25% of train)."""

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device)
        )
        return (loss, outputs) if return_outputs else loss


def _training_args(seed: int, out_dir: Path, fast: bool) -> TrainingArguments:
    warmup = {"warmup_steps": 0.1} if TRANSFORMERS_MAJOR >= 5 else {"warmup_ratio": 0.1}  # v5: float<1 = ratio
    return TrainingArguments(
        output_dir=str(out_dir),
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        learning_rate=2e-5, per_device_train_batch_size=16, per_device_eval_batch_size=64,
        num_train_epochs=1 if fast else 5, weight_decay=0.01, **warmup,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        save_total_limit=1, report_to="none", seed=seed, data_seed=seed,
    )


def predict_proba(model, tokenizer, texts: list[str], max_len: int, batch_size: int = 64) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], max_length=max_len, truncation=True, padding=True, return_tensors="pt")
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
            out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(COURSE_LABELS)))


def run_train_indobert(seeds: list[int] | None = None, fast_smoke: bool = False) -> dict:
    """fast_smoke=True: 64 train / 32 val items, 1 epoch -- only to check the code runs (CPU-friendly)."""
    ensure_dirs()
    seeds = seeds or INDOBERT_SEEDS
    tr, va, ood_va = (pd.read_parquet(p) for p in (TRAIN_PATH, VAL_PATH, OOD_VAL_PATH))
    if fast_smoke:
        tr, va, ood_va = tr.sample(64, random_state=0), va.sample(32, random_state=0), ood_va.head(16)

    tokenizer = AutoTokenizer.from_pretrained(INDOBERT_BACKBONE)
    lengths = [len(tokenizer(t)["input_ids"]) for t in tr["full_text"]]
    max_len = int(min(256, np.percentile(lengths, 95)))
    counts = tr["label_id"].value_counts().reindex(range(len(COURSE_LABELS)), fill_value=0).to_numpy()
    class_weights = torch.tensor(len(tr) / (len(COURSE_LABELS) * np.maximum(counts, 1)), dtype=torch.float)
    print(f"[IndoBERT] train={len(tr)} val={len(va)} max_len={max_len} (p95) | CUDA={torch.cuda.is_available()} | transformers {transformers.__version__}")

    def to_ds(df):
        ds = Dataset.from_pandas(df[["full_text", "label_id"]].rename(columns={"label_id": "labels"}), preserve_index=False)
        return ds.map(lambda b: tokenizer(b["full_text"], max_length=max_len, truncation=True), batched=True, remove_columns=["full_text"])

    tr_ds, va_ds = to_ds(tr), to_ds(va)
    per_seed, taus = [], {}
    for seed in seeds:
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            INDOBERT_BACKBONE, num_labels=len(COURSE_LABELS), id2label=ID2LABEL, label2id=LABEL2ID
        )
        ckpt = INDOBERT_CHECKPOINT_DIR / f"s{seed}"
        shutil.rmtree(ckpt, ignore_errors=True)
        trainer = WeightedTrainer(
            model=model, args=_training_args(seed, ckpt, fast_smoke), train_dataset=tr_ds, eval_dataset=va_ds,
            processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=_metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
            class_weights=class_weights,
        )
        t0 = time.perf_counter()
        trainer.train()
        runtime = time.perf_counter() - t0

        out_dir = ARTIFACTS_DIR / INDOBERT_DIR_TEMPLATE.format(seed=seed)
        shutil.rmtree(out_dir, ignore_errors=True)
        trainer.save_model(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        (out_dir / "max_len.txt").write_text(str(max_len))

        P_va = predict_proba(trainer.model, tokenizer, va["full_text"].tolist(), max_len)
        P_ood = predict_proba(trainer.model, tokenizer, ood_va["full_text"].tolist(), max_len)
        classes = np.array(COURSE_LABELS)
        np.savez_compressed(PREDS_DIR / f"indobert_s{seed}_val.npz", proba=P_va, classes=classes, ids=va["sample_id"].to_numpy())
        np.savez_compressed(PREDS_DIR / f"indobert_s{seed}_ood_val.npz", proba=P_ood, classes=classes, ids=ood_va["sample_id"].to_numpy())

        pred = classes[P_va.argmax(1)]
        rp = rumpun_proba(P_va, classes)
        pred_r = np.array(RUMPUN_LABELS)[rp.argmax(1)]
        tc = choose_tau(P_va.max(1), pred == va["course_label"].to_numpy())["tau"]
        taus[seed] = {
            "tau_course": tc,
            "tau_rumpun": choose_tau(rp.max(1)[P_va.max(1) < tc], (pred_r == va["rumpun"].to_numpy())[P_va.max(1) < tc])["tau"]
            if (P_va.max(1) < tc).sum() >= 10 else 1.0,
        }
        log = pd.DataFrame(trainer.state.log_history)
        per_seed.append({
            "seed": seed, "runtime_sec": round(runtime, 1),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "val_macro_f1": float(f1_score(va["course_label"], pred, average="macro")),
            "val_accuracy": float(accuracy_score(va["course_label"], pred)),
            "val_rumpun_accuracy": float(accuracy_score(va["rumpun"], pred_r)),
        })
        if {"loss", "eval_loss"} <= set(log.columns):
            fig, ax = plt.subplots(figsize=(5, 3.2), dpi=120)
            log.dropna(subset=["loss"]).plot(x="epoch", y="loss", ax=ax, marker="o", label="train loss")
            log.dropna(subset=["eval_loss"]).plot(x="epoch", y="eval_loss", ax=ax, marker="o", label="val loss")
            ax.set_title(f"IndoBERT seed {seed}"); fig.tight_layout()
            fig.savefig(FIG_DIR / f"indobert_loss_s{seed}.png"); plt.close(fig)
        shutil.rmtree(ckpt, ignore_errors=True)
        print(f"[IndoBERT] seed {seed}: val macro-F1={per_seed[-1]['val_macro_f1']:.4f} acc={per_seed[-1]['val_accuracy']:.4f} ({runtime:.0f}s)")
        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(per_seed)
    summary = {
        "backbone": INDOBERT_BACKBONE, "max_len": max_len, "fast_smoke": fast_smoke, "seeds": per_seed,
        "val_macro_f1_mean": float(df["val_macro_f1"].mean()), "val_macro_f1_std": float(df["val_macro_f1"].std(ddof=0)),
        "median_seed": int(df.sort_values("val_macro_f1").iloc[len(df) // 2]["seed"]),
        "note": "median_seed (by val macro-F1) is the single IndoBERT used for McNemar; chosen on val, not test.",
    }
    INDOBERT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    TAU_INDOBERT_PATH.write_text(json.dumps({str(k): v for k, v in taus.items()}, indent=2))
    shutil.rmtree(INDOBERT_CHECKPOINT_DIR, ignore_errors=True)
    print(f"[IndoBERT] val macro-F1 = {summary['val_macro_f1_mean']:.4f} ± {summary['val_macro_f1_std']:.4f} (n={len(seeds)})")
    return summary


if __name__ == "__main__":
    run_train_indobert(fast_smoke="--smoke" in sys.argv)
