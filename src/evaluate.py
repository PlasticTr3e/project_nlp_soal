"""Evaluation (V3).

  python -m src.evaluate --mode dev
      Validation-only report (+ retrieval ablation on val queries). Safe to run any number of times.

  python -m src.evaluate --mode final [--rerun-reason "..."]
      Opens the test splits (test_terj, test_asli, ood_test) ONCE. Writes eval/FINAL_RUN.json.
      A second final run is refused unless --rerun-reason is given; every rerun is logged for the paper.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ARTIFACTS_DIR,
    BOOTSTRAP_N,
    COURSE_LABELS,
    COURSE_TO_RUMPUN,
    EVAL_DIR,
    EVAL_REPORT_PATH,
    FIG_DIR,
    FINAL_LOCK_PATH,
    INDOBERT_DIR_TEMPLATE,
    INDOBERT_SEEDS,
    INDOBERT_SUMMARY_PATH,
    OOD_TEST_PATH,
    OOD_VAL_PATH,
    PREDS_DIR,
    RANDOM_STATE,
    RESULTS_CSV,
    RUMPUN_LABELS,
    RUMPUN_TO_COURSES,
    SVM_CONFIG_PATH,
    SVM_MODEL_PATH,
    SVM_TRAIN_MATRIX_PATH,
    TAU_INDOBERT_PATH,
    TAU_SVM_PATH,
    TEST_ASLI_PATH,
    TEST_TERJ_PATH,
    VAL_PATH,
    VECTORIZER_PATH,
    ensure_dirs,
)
from src.decision import STATUS_COURSE, STATUS_REJECT, STATUS_RUMPUN, putuskan, rumpun_proba

COURSE_ORDER = [c for r in RUMPUN_LABELS for c in RUMPUN_TO_COURSES[r]]  # confusion matrices grouped by rumpun


# ----------------------------------------------------------------------------- metrics
def _to_rumpun(labels) -> np.ndarray:
    return np.array([COURSE_TO_RUMPUN[str(c)] for c in labels])


def bootstrap_ci(y_true, y_pred, fn, n=BOOTSTRAP_N, seed=RANDOM_STATE) -> tuple[float, float, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        stats.append(fn(y_true[idx], y_pred[idx]))
    return float(fn(y_true, y_pred)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def macro_f1(a, b):
    return f1_score(a, b, average="macro", labels=sorted(set(a)), zero_division=0)


def classification_rows(model: str, split: str, y_true, proba, classes) -> list[dict]:
    pred = np.asarray(classes)[np.asarray(proba).argmax(1)]
    rows = []
    for metric, fn, yt, yp in (
        ("macro_f1", macro_f1, y_true, pred),
        ("accuracy", accuracy_score, y_true, pred),
        ("rumpun_accuracy", accuracy_score, _to_rumpun(y_true), _to_rumpun(pred)),
        ("rumpun_macro_f1", macro_f1, _to_rumpun(y_true), _to_rumpun(pred)),
    ):
        v, lo, hi = bootstrap_ci(yt, yp, fn)
        rows.append({"model": model, "split": split, "metric": metric, "value": v, "ci_low": lo, "ci_high": hi, "n": len(yt)})
    return rows


def decision_rows(model: str, split: str, decisions: list[dict], y_true=None) -> list[dict]:
    status = np.array([d["status"] for d in decisions])
    rows = [{"model": model, "split": split, "metric": f"status_{s}", "value": float(np.mean(status == s)), "n": len(status)}
            for s in (STATUS_COURSE, STATUS_RUMPUN, STATUS_REJECT)]
    if y_true is not None:
        y_true = np.asarray(y_true)
        course_ok = np.array([d["course"] for d in decisions]) == y_true
        rumpun_ok = np.array([d["rumpun"] for d in decisions]) == _to_rumpun(y_true)
        m_c, m_r = status == STATUS_COURSE, status == STATUS_RUMPUN
        rows += [
            {"model": model, "split": split, "metric": "acc_when_status_mata_kuliah", "value": float(course_ok[m_c].mean()) if m_c.any() else np.nan, "n": int(m_c.sum())},
            {"model": model, "split": split, "metric": "acc_rumpun_when_status_rumpun", "value": float(rumpun_ok[m_r].mean()) if m_r.any() else np.nan, "n": int(m_r.sum())},
            # "useful & correct": right course, or right rumpun when the app only shows the rumpun
            {"model": model, "split": split, "metric": "useful_correct_rate", "value": float(np.mean((m_c & course_ok) | (m_r & rumpun_ok))), "n": len(status)},
        ]
    return rows


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    a_ok, b_ok = np.asarray(pred_a) == np.asarray(y_true), np.asarray(pred_b) == np.asarray(y_true)
    b01, b10 = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 > 0 else 1.0
    return {"svm_right_bert_wrong": b01, "svm_wrong_bert_right": b10, "p_value": float(p)}


def plot_cm(y_true, y_pred, labels, title, path, size=(11, 9)):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=size, dpi=130)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------------- model wrappers
class SVMScorer:
    def __init__(self):
        self.vec = joblib.load(VECTORIZER_PATH)
        self.model = joblib.load(SVM_MODEL_PATH)
        self.classes = np.asarray(self.model.classes_)
        self.train_matrix = load_npz(SVM_TRAIN_MATRIX_PATH).tocsr()
        self.tau = json.loads(TAU_SVM_PATH.read_text())

    def score(self, texts):
        X = self.vec.transform(list(texts))
        proba = self.model.predict_proba(X)
        max_sim = np.asarray((X @ self.train_matrix.T).max(axis=1).todense()).ravel()
        return proba, max_sim

    def decide(self, proba, max_sim):
        return putuskan(proba, self.classes, self.tau["tau_course"], self.tau["tau_rumpun"], max_sim, self.tau.get("sim_gate"))


def indobert_predict(seed: int, texts: list[str]) -> np.ndarray | None:
    model_dir = ARTIFACTS_DIR / INDOBERT_DIR_TEMPLATE.format(seed=seed)
    if not model_dir.exists():
        return None
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from src.train_indobert import predict_proba

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    max_len = int((model_dir / "max_len.txt").read_text()) if (model_dir / "max_len.txt").exists() else 256
    return predict_proba(model, tok, list(texts), max_len)


def _save_preds(name: str, split: str, proba, classes, ids, max_sim=None):
    extra = {"max_sim": max_sim} if max_sim is not None else {}
    np.savez_compressed(PREDS_DIR / f"{name}_{split}.npz", proba=proba, classes=np.asarray(classes), ids=np.asarray(ids), **extra)


# ----------------------------------------------------------------------------- retrieval ablation (dev, proxy)
def retrieval_ablation_val(max_queries: int = 300) -> pd.DataFrame:
    """Automatic PROXY only (same course / same subject among top-5); the real metric is human P@5 (Fase 6).
    Queries are val items; each query is excluded from its own result list."""
    from src.pipeline import ExamQuestionPipeline

    pipe = ExamQuestionPipeline()
    va = pd.read_parquet(VAL_PATH).sample(n=min(max_queries, len(pd.read_parquet(VAL_PATH))), random_state=RANDOM_STATE)
    catalog = pipe.catalog.set_index("sample_id")
    modes = ["tfidf_raw", "tfidf_tuned", "bm25"] + (["dense", "hybrid"] if pipe.retriever.dense_embeddings is not None else [])
    rows = []
    for mode in modes:
        same_course, same_subject, lat = [], [], []
        for _, q in va.iterrows():
            t0 = time.perf_counter()
            hits = pipe.retriever.search(q["full_text"], top_k=5, mode=mode, exclude_ids={q["sample_id"]})
            lat.append((time.perf_counter() - t0) * 1000)
            same_course.append(np.mean([h["course_label"] == q["course_label"] for h in hits]) if hits else 0)
            same_subject.append(np.mean([catalog.at[h["sample_id"], "subject"] == q["subject"] for h in hits]) if hits else 0)
        rows.append({"mode": mode, "app_default": mode == "tfidf_tuned", "proxy_same_course_at5": float(np.mean(same_course)),
                     "proxy_same_subject_at5": float(np.mean(same_subject)), "avg_latency_ms": float(np.mean(lat)), "n_queries": len(va)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- dev mode
def run_dev() -> dict:
    ensure_dirs()
    va, ood_va = pd.read_parquet(VAL_PATH), pd.read_parquet(OOD_VAL_PATH)
    svm = SVMScorer()
    P_va, s_va = svm.score(va["full_text"])
    P_ood, s_ood = svm.score(ood_va["full_text"])
    rows = classification_rows("SVM", "val", va["course_label"], P_va, svm.classes)
    rows += decision_rows("SVM", "val", svm.decide(P_va, s_va), va["course_label"])
    rows += decision_rows("SVM", "ood_val", svm.decide(P_ood, s_ood))
    for seed in INDOBERT_SEEDS:
        f = PREDS_DIR / f"indobert_s{seed}_val.npz"
        if f.exists():
            d = np.load(f, allow_pickle=True)
            rows += classification_rows(f"IndoBERT_s{seed}", "val", va.set_index("sample_id").loc[d["ids"], "course_label"], d["proba"], d["classes"])
    df = pd.DataFrame(rows)
    df.to_csv(EVAL_DIR / "dev_results.csv", index=False)
    abl = retrieval_ablation_val()
    abl.to_csv(EVAL_DIR / "retrieval_ablation_val.csv", index=False)
    print("\n[Eval-dev] Klasifikasi & keputusan (val):")
    print(df.pivot_table(index=["model", "split"], columns="metric", values="value").round(4).T.to_string())
    print("\n[Eval-dev] Ablasi retrieval (proxy otomatis, val):")
    print(abl.round(4).to_string(index=False))
    return {"dev_results": str(EVAL_DIR / "dev_results.csv")}


# ----------------------------------------------------------------------------- final mode
def _check_lock(rerun_reason: str | None) -> dict:
    history = json.loads(FINAL_LOCK_PATH.read_text()) if FINAL_LOCK_PATH.exists() else {"runs": []}
    if history["runs"] and not rerun_reason:
        raise SystemExit(
            "[Eval-final] DITOLAK: evaluasi final sudah pernah dijalankan "
            f"({history['runs'][-1]['timestamp']}). Data uji hanya boleh dibuka sekali.\n"
            "Jika memang harus diulang (mis. bug), jalankan dengan --rerun-reason \"alasan\"; alasan ini wajib dilaporkan di paper."
        )
    history["runs"].append({"timestamp": datetime.now(timezone.utc).isoformat(), "reason": rerun_reason or "first run"})
    return history


def run_final(rerun_reason: str | None = None) -> dict:
    ensure_dirs()
    from src.train_svm import split_fingerprint

    trained_on = json.loads(SVM_CONFIG_PATH.read_text()).get("split_fingerprint")
    if trained_on != split_fingerprint():
        raise SystemExit("[Eval-final] DITOLAK: pembagian data berubah sejak model dilatih (audit/dedup berubah?). "
                         "Jalankan ulang `python run_all.py --mode dev` dulu.")
    history = _check_lock(rerun_reason)
    splits = {"test_terj": pd.read_parquet(TEST_TERJ_PATH)}
    if TEST_ASLI_PATH.exists():
        splits["test_asli"] = pd.read_parquet(TEST_ASLI_PATH)
    else:
        print("[Eval-final] PERINGATAN: test_asli belum ada. Klaim 'soal kuliah asli' belum bisa diuji.")
    ood_te = pd.read_parquet(OOD_TEST_PATH)

    svm = SVMScorer()
    rows, report, preds_svm = [], {"history": history["runs"]}, {}
    for split, df in splits.items():
        P, s = svm.score(df["full_text"])
        _save_preds("svm", split, P, svm.classes, df["sample_id"], s)
        preds_svm[split] = svm.classes[P.argmax(1)]
        rows += classification_rows("SVM", split, df["course_label"], P, svm.classes)
        rows += decision_rows("SVM", split, svm.decide(P, s), df["course_label"])
    P_ood, s_ood = svm.score(ood_te["full_text"])
    _save_preds("svm", "ood_test", P_ood, svm.classes, ood_te["sample_id"], s_ood)
    rows += decision_rows("SVM", "ood_test", svm.decide(P_ood, s_ood))

    # IndoBERT: all seeds (mean ± std), median-by-val seed for McNemar
    bert_summary = json.loads(INDOBERT_SUMMARY_PATH.read_text()) if INDOBERT_SUMMARY_PATH.exists() else None
    tau_bert = json.loads(TAU_INDOBERT_PATH.read_text()) if TAU_INDOBERT_PATH.exists() else {}
    preds_bert = {}
    if bert_summary and not bert_summary.get("fast_smoke"):
        for seed in INDOBERT_SEEDS:
            for split, df in {**splits, "ood_test": ood_te}.items():
                P = indobert_predict(seed, df["full_text"].tolist())
                if P is None:
                    continue
                classes = np.array(COURSE_LABELS)
                _save_preds(f"indobert_s{seed}", split, P, classes, df["sample_id"])
                t = tau_bert.get(str(seed), {"tau_course": 0.0, "tau_rumpun": 0.0})
                _, sim = svm.score(df["full_text"])  # same model-agnostic similarity gate as the SVM
                dec = putuskan(P, classes, t["tau_course"], t["tau_rumpun"], sim, svm.tau.get("sim_gate"))
                if split == "ood_test":
                    rows += decision_rows(f"IndoBERT_s{seed}", split, dec)
                    continue
                rows += classification_rows(f"IndoBERT_s{seed}", split, df["course_label"], P, classes)
                rows += decision_rows(f"IndoBERT_s{seed}", split, dec, df["course_label"])
                if seed == bert_summary["median_seed"]:
                    preds_bert[split] = classes[P.argmax(1)]
    else:
        print("[Eval-final] IndoBERT tidak tersedia (atau hanya smoke test): perbandingan dilewati.")

    res = pd.DataFrame(rows)
    # IndoBERT mean ± std over seeds
    bert_rows = res[res["model"].str.startswith("IndoBERT_s")]
    if len(bert_rows):
        agg = bert_rows.groupby(["split", "metric"])["value"].agg(["mean", "std"]).reset_index()
        res = pd.concat([res, pd.DataFrame({"model": "IndoBERT_mean3seed", "split": agg["split"], "metric": agg["metric"],
                                            "value": agg["mean"], "std": agg["std"]})], ignore_index=True)
    res.to_csv(RESULTS_CSV, index=False)

    # translation gap (bootstrap over both sets independently)
    if "test_asli" in splits:
        rng = np.random.default_rng(RANDOM_STATE)
        yt, ya = splits["test_terj"]["course_label"].to_numpy(), splits["test_asli"]["course_label"].to_numpy()
        pt, pa = preds_svm["test_terj"], preds_svm["test_asli"]
        diffs = []
        for _ in range(BOOTSTRAP_N):
            i, j = rng.integers(0, len(yt), len(yt)), rng.integers(0, len(ya), len(ya))
            diffs.append(macro_f1(yt[i], pt[i]) - macro_f1(ya[j], pa[j]))
        report["translation_gap_svm_macro_f1"] = {
            "value": float(macro_f1(yt, pt) - macro_f1(ya, pa)),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
        }
    if preds_bert:
        report["mcnemar_svm_vs_indobert"] = {
            split: mcnemar_exact(splits[split]["course_label"], preds_svm[split], preds_bert[split]) for split in preds_bert
        }

    # per-class F1, confusions, errors
    per_class = []
    for split, df in splits.items():
        f1s = f1_score(df["course_label"], preds_svm[split], labels=COURSE_LABELS, average=None, zero_division=0)
        per_class += [{"model": "SVM", "split": split, "course": c, "rumpun": COURSE_TO_RUMPUN[c], "f1": float(v),
                       "support": int((df["course_label"] == c).sum())} for c, v in zip(COURSE_LABELS, f1s)]
        if split in preds_bert:
            f1b = f1_score(df["course_label"], preds_bert[split], labels=COURSE_LABELS, average=None, zero_division=0)
            per_class += [{"model": "IndoBERT_median_seed", "split": split, "course": c, "rumpun": COURSE_TO_RUMPUN[c], "f1": float(v),
                           "support": int((df["course_label"] == c).sum())} for c, v in zip(COURSE_LABELS, f1b)]
    pd.DataFrame(per_class).to_csv(EVAL_DIR / "per_class_f1.csv", index=False)

    focus = "test_asli" if "test_asli" in splits else "test_terj"
    fdf, fpred = splits[focus], preds_svm[focus]
    pairs = pd.crosstab(fdf["course_label"].to_numpy(), fpred).stack().rename("count").reset_index()
    pairs.columns = ["actual", "predicted", "count"]
    pairs = pairs[(pairs["actual"] != pairs["predicted"]) & (pairs["count"] > 0)].sort_values("count", ascending=False)
    pairs["same_rumpun"] = [COURSE_TO_RUMPUN[a] == COURSE_TO_RUMPUN[p] for a, p in zip(pairs["actual"], pairs["predicted"])]
    pairs.to_csv(EVAL_DIR / "confused_pairs.csv", index=False)
    P_f, s_f = svm.score(fdf["full_text"])
    dec_f = svm.decide(P_f, s_f)
    err = fdf.assign(predicted=fpred, p_course=P_f.max(1), status=[d["status"] for d in dec_f], max_sim=s_f)
    err[err["predicted"] != err["course_label"]][
        ["sample_id", "course_label", "predicted", "p_course", "status", "max_sim", "full_text"]
    ].to_csv(EVAL_DIR / f"errors_svm_{focus}.csv", index=False)
    for split, df in splits.items():
        plot_cm(df["course_label"], preds_svm[split], COURSE_ORDER, f"SVM - {split}", FIG_DIR / f"cm_svm_{split}.png")
        plot_cm(_to_rumpun(df["course_label"]), _to_rumpun(preds_svm[split]), RUMPUN_LABELS,
                f"SVM rumpun - {split}", FIG_DIR / f"cm_rumpun_svm_{split}.png", size=(6, 5))
        if split in preds_bert:
            plot_cm(df["course_label"], preds_bert[split], COURSE_ORDER, f"IndoBERT - {split}", FIG_DIR / f"cm_indobert_{split}.png")

    # retrieval rating sheets (human P@5, Fase 6) from native queries
    if "test_asli" in splits:
        from src.retrieval_rating import make_rating_sheets
        report["rating_sheets"] = make_rating_sheets(splits["test_asli"])

    report["svm_config"] = json.loads(SVM_CONFIG_PATH.read_text())
    report["results_csv"] = str(RESULTS_CSV)
    EVAL_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float))
    FINAL_LOCK_PATH.write_text(json.dumps(history, indent=2))

    show = res[res["metric"].isin(["macro_f1", "accuracy", "rumpun_accuracy", "useful_correct_rate", "status_ditolak"])]
    print("\n[Eval-final] Ringkasan:")
    print(show.pivot_table(index=["model", "split"], columns="metric", values="value").round(4).to_string())
    for k in ("translation_gap_svm_macro_f1", "mcnemar_svm_vs_indobert"):
        if k in report:
            print(f"  - {k}: {report[k]}")
    return report


def run_evaluation(mode: str = "dev", rerun_reason: str | None = None) -> dict:
    return run_final(rerun_reason) if mode == "final" else run_dev()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "final"], default="dev")
    ap.add_argument("--rerun-reason", default=None)
    a = ap.parse_args()
    run_evaluation(a.mode, a.rerun_reason)
