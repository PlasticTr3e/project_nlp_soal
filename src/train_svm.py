import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ARTIFACTS_DIR,
    BANK_MATRIX_PATH,
    RANDOM_STATE,
    SVM_MODEL_PATH,
    TRAIN_REF_PATH,
    VECTORIZER_PATH,
)
from src.features import build_tfidf_vectorizer, fit_transform_and_save


def run_train_svm() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train_ref_df = pd.read_parquet(TRAIN_REF_PATH)
    texts = train_ref_df["full_text"].tolist()
    labels = train_ref_df["course_label"].values

    print(f"[TrainSVM] Mengekstrak fitur TF-IDF dari {len(texts)} soal bank referensi...")
    vectorizer, tfidf_matrix = fit_transform_and_save(
        texts,
        vectorizer_path=VECTORIZER_PATH,
        matrix_path=BANK_MATRIX_PATH,
    )

    base_svm = LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)
    calibrated_svm = CalibratedClassifierCV(
        estimator=base_svm,
        cv=5,
        method="sigmoid",
    )
    calibrated_svm.fit(tfidf_matrix, labels)
    joblib.dump(calibrated_svm, SVM_MODEL_PATH)

    cv_pipeline = Pipeline(
        [
            ("tfidf", build_tfidf_vectorizer()),
            (
                "clf",
                CalibratedClassifierCV(
                    estimator=LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
                    cv=5,
                    method="sigmoid",
                ),
            ),
        ]
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_macro_f1 = cross_val_score(
        cv_pipeline,
        texts,
        labels,
        cv=skf,
        scoring="f1_macro",
    )

    n_rows, n_cols = tfidf_matrix.shape
    nnz = int(tfidf_matrix.nnz)
    sparsity_pct = 100.0 * (1.0 - (nnz / max(1, n_rows * n_cols)))
    npz_size_kb = BANK_MATRIX_PATH.stat().st_size / 1024.0
    mem_bytes = int(
        tfidf_matrix.data.nbytes + tfidf_matrix.indices.nbytes + tfidf_matrix.indptr.nbytes
    )
    mem_kb = mem_bytes / 1024.0

    summary = {
        "num_bank_samples": int(n_rows),
        "vocab_size": int(len(vectorizer.vocabulary_)),
        "matrix_shape": [int(n_rows), int(n_cols)],
        "nnz": nnz,
        "sparsity_pct": round(float(sparsity_pct), 4),
        "npz_disk_size_kb": round(float(npz_size_kb), 2),
        "matrix_ram_kb": round(float(mem_kb), 2),
        "classes": calibrated_svm.classes_.tolist(),
        "cv5_macro_f1_mean": round(float(np.mean(cv_macro_f1)), 4),
        "cv5_macro_f1_std": round(float(np.std(cv_macro_f1)), 4),
    }

    print("[TrainSVM] Pelatihan selesai:")
    print(f"  - Ukuran kosakata TF-IDF : {summary['vocab_size']}")
    print(f"  - Bentuk csr_matrix      : {tuple(summary['matrix_shape'])} (nnz={nnz}, sparsity={summary['sparsity_pct']:.2f}%)")
    print(f"  - Ukuran file .npz       : {summary['npz_disk_size_kb']:.2f} KB")
    print(f"  - Ukuran matriks di RAM  : {summary['matrix_ram_kb']:.2f} KB")
    print(f"  - Kelas target           : {summary['classes']}")
    print(
        f"  - 5-Fold CV Macro F1     : {summary['cv5_macro_f1_mean']:.4f} "
        f"(+/- {summary['cv5_macro_f1_std']:.4f})"
    )
    print(f"  - Model disimpan ke      : {SVM_MODEL_PATH}")

    return summary


if __name__ == "__main__":
    run_train_svm()
