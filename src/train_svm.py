"""Fase 3: TF-IDF + calibrated Linear SVM (the app model).

Uses ONLY train (fit) and val / ood_val (model selection, thresholds). Test splits are never read here.
Outputs: svm_classifier.joblib, tfidf_vectorizer.joblib, svm_config.json, tau_svm.json,
         eval/grid_svm.csv, eval/learning_curve.csv, eval/top_features_svm.csv,
         eval/preds/svm_val.npz, eval/preds/svm_ood_val.npz, figures/*.png
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    COURSE_TO_RUMPUN,
    EVAL_DIR,
    FIG_DIR,
    LEARNING_CURVE_FRACTIONS,
    LEARNING_CURVE_SEEDS,
    OOD_VAL_PATH,
    PREDS_DIR,
    RANDOM_STATE,
    RUMPUN_LABELS,
    SIM_GATE_KEEP_IN_DOMAIN,
    SIM_GATE_MIN_GAIN,
    SVM_CONFIG_PATH,
    SVM_GRID,
    SVM_MODEL_PATH,
    SVM_TRAIN_MATRIX_PATH,
    TAU_SVM_PATH,
    TRAIN_PATH,
    VAL_PATH,
    VECTORIZER_PATH,
    ensure_dirs,
)
from src.decision import STATUS_REJECT, choose_tau, putuskan, risk_coverage, rumpun_proba
from src.features import build_tfidf_vectorizer


def split_fingerprint() -> str:
    """Hash of the sample_ids in train/val/test_terj: evaluate --mode final refuses to run if it changed."""
    import hashlib

    from src.config import TEST_TERJ_PATH

    ids = []
    for p in (TRAIN_PATH, VAL_PATH, TEST_TERJ_PATH):
        ids += sorted(pd.read_parquet(p, columns=["sample_id"])["sample_id"].tolist()) + ["|"]
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


def _rumpun(labels) -> np.ndarray:
    return np.array([COURSE_TO_RUMPUN[str(c)] for c in labels])


def _scores(y_true, y_pred) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "rumpun_accuracy": float(accuracy_score(_rumpun(y_true), _rumpun(y_pred))),
    }


def max_cosine_to(matrix_train, X) -> np.ndarray:
    """Highest cosine similarity of each row of X to any training item (TF-IDF rows are L2-normalized)."""
    return np.asarray((X @ matrix_train.T).max(axis=1).todense()).ravel()


def baselines(tr: pd.DataFrame, va: pd.DataFrame) -> list[dict]:
    rows = []
    dummy = DummyClassifier(strategy="most_frequent").fit(tr["full_text"], tr["course_label"])
    rows.append({"model": "Baseline: kelas terbanyak", **_scores(va["course_label"], dummy.predict(va["full_text"]))})
    vec = build_tfidf_vectorizer("word", (1, 2), 1)
    # ComplementNB: the Naive Bayes variant designed for imbalanced text classes (Rennie et al., 2003)
    nb = ComplementNB(alpha=0.3).fit(vec.fit_transform(tr["full_text"]), tr["course_label"])
    rows.append({"model": "Baseline: TF-IDF + Complement NB", **_scores(va["course_label"], nb.predict(vec.transform(va["full_text"])))})
    return rows


def grid_search(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for analyzer, ngram in SVM_GRID["features"]:
        for min_df in SVM_GRID["min_df"]:
            vec = build_tfidf_vectorizer(analyzer, ngram, min_df)
            Xtr = vec.fit_transform(tr["full_text"])
            Xva = vec.transform(va["full_text"])
            for C in SVM_GRID["C"]:
                clf = LinearSVC(C=C, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000).fit(Xtr, tr["course_label"])
                rows.append({"analyzer": analyzer, "ngram": f"{ngram[0]}-{ngram[1]}", "min_df": min_df, "C": C,
                             "vocab": len(vec.vocabulary_), **_scores(va["course_label"], clf.predict(Xva))})
    grid = pd.DataFrame(rows).sort_values(["macro_f1", "accuracy"], ascending=False).reset_index(drop=True)
    best = grid.iloc[0]
    cfg = {"analyzer": best["analyzer"], "ngram_range": [int(x) for x in best["ngram"].split("-")],
           "min_df": int(best["min_df"]), "C": float(best["C"])}
    return grid, cfg


def learning_curve(tr: pd.DataFrame, va: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for frac in LEARNING_CURVE_FRACTIONS:
        for seed in LEARNING_CURVE_SEEDS:
            sub = tr if frac >= 1.0 else pd.concat(
                [g.sample(max(2, int(round(len(g) * frac))), random_state=seed) for _, g in tr.groupby("subject")]
            )
            vec = build_tfidf_vectorizer(cfg["analyzer"], tuple(cfg["ngram_range"]), cfg["min_df"])
            clf = LinearSVC(C=cfg["C"], class_weight="balanced", random_state=seed, max_iter=5000)
            clf.fit(vec.fit_transform(sub["full_text"]), sub["course_label"])
            rows.append({"fraction": frac, "seed": seed, "n_train": len(sub),
                         **_scores(va["course_label"], clf.predict(vec.transform(va["full_text"])))})
            if frac >= 1.0:
                break  # full data: seed only changes LinearSVC tie-breaking, one run is enough
    return pd.DataFrame(rows)


def top_features(vec, tr: pd.DataFrame, cfg: dict, k: int = 15) -> pd.DataFrame:
    clf = LinearSVC(C=cfg["C"], class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000)
    clf.fit(vec.transform(tr["full_text"]), tr["course_label"])
    names = np.array(vec.get_feature_names_out())
    rows = []
    for i, c in enumerate(clf.classes_):
        idx = np.argsort(clf.coef_[i])[::-1][:k]
        rows.append({"course": c, "rumpun": COURSE_TO_RUMPUN[c], "top_features": " | ".join(names[idx])})
    return pd.DataFrame(rows)


def run_train_svm() -> dict:
    ensure_dirs()
    tr, va, ood_va = (pd.read_parquet(p) for p in (TRAIN_PATH, VAL_PATH, OOD_VAL_PATH))
    print(f"[TrainSVM] train={len(tr)} val={len(va)} ood_val={len(ood_va)} | kelas={tr['course_label'].nunique()}")

    base = baselines(tr, va)
    grid, cfg = grid_search(tr, va)
    grid.to_csv(EVAL_DIR / "grid_svm.csv", index=False)
    print(f"[TrainSVM] Konfigurasi terbaik (val macro-F1={grid.iloc[0]['macro_f1']:.4f}): {cfg}")

    # Final model: vectorizer fit on train only; Platt (sigmoid) calibration with 5-fold CV inside train.
    vec = build_tfidf_vectorizer(cfg["analyzer"], tuple(cfg["ngram_range"]), cfg["min_df"])
    Xtr = vec.fit_transform(tr["full_text"])
    model = CalibratedClassifierCV(
        estimator=LinearSVC(C=cfg["C"], class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000),
        cv=5, method="sigmoid", ensemble=False,   # Platt fit on 5-fold out-of-fold scores; ONE SVM on all train
    ).fit(Xtr, tr["course_label"])
    classes = model.classes_
    joblib.dump(vec, VECTORIZER_PATH)
    joblib.dump(model, SVM_MODEL_PATH)
    save_npz(SVM_TRAIN_MATRIX_PATH, Xtr.tocsr(), compressed=True)

    Xva, Xood = vec.transform(va["full_text"]), vec.transform(ood_va["full_text"])
    P_va, P_ood = model.predict_proba(Xva), model.predict_proba(Xood)
    pred_va = classes[P_va.argmax(1)]
    val_scores = _scores(va["course_label"], pred_va)

    # Thresholds (val only)
    tau_c = choose_tau(P_va.max(1), pred_va == va["course_label"].to_numpy())
    R_va = rumpun_proba(P_va, classes)
    pred_r = np.array(RUMPUN_LABELS)[R_va.argmax(1)]
    # tau_rumpun is chosen ONLY on the items that actually reach tier 2 (course confidence below tau_course),
    # otherwise the easy items inflate the rumpun accuracy and the tier-2 answers fall below target.
    tier2 = P_va.max(1) < tau_c["tau"]
    tau_r = choose_tau(R_va.max(1)[tier2], (pred_r == va["rumpun"].to_numpy())[tier2]) if tier2.sum() >= 10 \
        else {"tau": 1.0, "coverage": 0.0, "selective_acc": float("nan"), "rule": "terlalu sedikit soal tier-2"}
    tau_r["n_tier2_val"] = int(tier2.sum())

    # Optional OOD similarity gate, tuned on val (in-scope) + ood_val (out-of-scope)
    sim_va, sim_ood = max_cosine_to(Xtr, Xva), max_cosine_to(Xtr, Xood)
    gate = float(np.quantile(sim_va, 1 - SIM_GATE_KEEP_IN_DOMAIN))

    def ood_reject_rate(sim_gate):
        dec = putuskan(P_ood, classes, tau_c["tau"], tau_r["tau"], sim_ood, sim_gate)
        return float(np.mean([d["status"] == STATUS_REJECT for d in dec]))

    rej_no_gate, rej_gate = ood_reject_rate(None), ood_reject_rate(gate)
    use_gate = (rej_gate - rej_no_gate) >= SIM_GATE_MIN_GAIN
    tau = {
        "tau_course": tau_c["tau"], "tau_rumpun": tau_r["tau"],
        "sim_gate": gate if use_gate else None,
        "detail": {
            "course": tau_c, "rumpun": tau_r,
            "sim_gate_candidate": gate, "sim_gate_enabled": bool(use_gate),
            "ood_val_reject_without_gate": rej_no_gate, "ood_val_reject_with_gate": rej_gate,
            "val_in_scope_kept_by_gate": float(np.mean(sim_va >= gate)),
        },
        "chosen_on": "val + ood_val (never test)",
    }
    TAU_SVM_PATH.write_text(json.dumps(tau, indent=2))

    dec_va = putuskan(P_va, classes, tau["tau_course"], tau["tau_rumpun"], sim_va, tau["sim_gate"])
    status_va = pd.Series([d["status"] for d in dec_va]).value_counts(normalize=True).round(4).to_dict()

    lc = learning_curve(tr, va, cfg)
    lc.to_csv(EVAL_DIR / "learning_curve.csv", index=False)
    top_features(vec, tr, cfg).to_csv(EVAL_DIR / "top_features_svm.csv", index=False)

    np.savez_compressed(PREDS_DIR / "svm_val.npz", proba=P_va, classes=classes, ids=va["sample_id"].to_numpy(), max_sim=sim_va)
    np.savez_compressed(PREDS_DIR / "svm_ood_val.npz", proba=P_ood, classes=classes, ids=ood_va["sample_id"].to_numpy(), max_sim=sim_ood)

    # Figures: risk-coverage (val) and learning curve
    fig, ax = plt.subplots(figsize=(6, 4), dpi=130)
    cov, acc = risk_coverage(P_va.max(1), pred_va == va["course_label"].to_numpy())
    ax.plot(cov, acc, label="mata kuliah")
    cov_r, acc_r = risk_coverage(R_va.max(1), pred_r == va["rumpun"].to_numpy())
    ax.plot(cov_r, acc_r, label="rumpun")
    ax.axhline(0.90, ls="--", c="grey", lw=0.8)
    ax.set_xlabel("Coverage (porsi soal yang dijawab)"); ax.set_ylabel("Akurasi soal yang dijawab")
    ax.set_title("Risk-coverage SVM (val)"); ax.legend(); fig.tight_layout()
    fig.savefig(FIG_DIR / "risk_coverage_svm_val.png"); plt.close(fig)

    agg = lc.groupby("n_train")[["macro_f1", "rumpun_accuracy"]].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4), dpi=130)
    for col, lab in (("macro_f1", "macro-F1 mata kuliah"), ("rumpun_accuracy", "akurasi rumpun")):
        ax.errorbar(agg["n_train"], agg[(col, "mean")], yerr=agg[(col, "std")].fillna(0), marker="o", capsize=3, label=lab)
    ax.set_xlabel("Jumlah soal latih"); ax.set_ylabel("Skor (val)"); ax.set_title("Learning curve SVM")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curve_svm.png"); plt.close(fig)

    # latency (CPU, single query)
    t0 = time.perf_counter()
    for text in va["full_text"].head(200):
        model.predict_proba(vec.transform([text]))
    latency_ms = (time.perf_counter() - t0) * 1000 / min(200, len(va))

    summary = {
        "config": cfg, "classes": classes.tolist(), "baselines_val": base,
        "svm_val": val_scores, "tau": {k: tau[k] for k in ("tau_course", "tau_rumpun", "sim_gate")},
        "val_status_distribution": status_va, "latency_ms_per_query_cpu": round(latency_ms, 3),
        "vocab_size": len(vec.vocabulary_), "n_train": len(tr), "n_val": len(va),
        "split_fingerprint": split_fingerprint(),
        "sklearn_version": __import__("sklearn").__version__,
    }
    SVM_CONFIG_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print("[TrainSVM] RINGKASAN (val saja)")
    for b in base:
        print(f"  - {b['model']:<32} macro-F1={b['macro_f1']:.4f} acc={b['accuracy']:.4f}")
    print(f"  - {'SVM terkalibrasi':<32} macro-F1={val_scores['macro_f1']:.4f} acc={val_scores['accuracy']:.4f} rumpun-acc={val_scores['rumpun_accuracy']:.4f}")
    print(f"  - tau_course={tau['tau_course']} (coverage {tau_c['coverage']:.2%}), tau_rumpun={tau['tau_rumpun']} (coverage {tau_r['coverage']:.2%})")
    print(f"  - OOD val ditolak: tanpa gerbang {rej_no_gate:.2%}, dengan gerbang {rej_gate:.2%} -> gerbang {'AKTIF' if use_gate else 'tidak dipakai'}")
    print(f"  - status di val: {status_va}")
    print(f"  - latensi CPU: {latency_ms:.2f} ms/soal")
    return summary


if __name__ == "__main__":
    run_train_svm()
