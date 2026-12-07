from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

TRAIN_REF_PATH = ARTIFACTS_DIR / "train_ref.parquet"
TEST_EVAL_PATH = ARTIFACTS_DIR / "test_eval.parquet"
LABEL_MAPPING_PATH = ARTIFACTS_DIR / "label_mapping.json"

VECTORIZER_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"
BANK_MATRIX_PATH = ARTIFACTS_DIR / "bank_soal_tfidf.npz"
SVM_MODEL_PATH = ARTIFACTS_DIR / "svm_classifier.joblib"
INDOBERT_MODEL_DIR = ARTIFACTS_DIR / "indobert_model"
INDOBERT_CHECKPOINT_DIR = ARTIFACTS_DIR / "indobert_checkpoints"

RETRIEVAL_TFIDF_VECTORIZER_PATH = ARTIFACTS_DIR / "retrieval_tfidf_vectorizer.joblib"
RETRIEVAL_TFIDF_MATRIX_PATH = ARTIFACTS_DIR / "bank_soal_retrieval_tfidf.npz"
RETRIEVAL_BM25_VECTORIZER_PATH = ARTIFACTS_DIR / "retrieval_bm25_vectorizer.joblib"
RETRIEVAL_BM25_TF_PATH = ARTIFACTS_DIR / "bank_soal_bm25_tf.npz"
DENSE_EMBEDDINGS_PATH = ARTIFACTS_DIR / "bank_soal_dense.npy"

EVAL_REPORT_PATH = ARTIFACTS_DIR / "eval_report.json"
CONFUSION_MATRIX_FIG_PATH = ARTIFACTS_DIR / "confusion_matrices.png"
RETRIEVAL_COMPARISON_FIG_PATH = ARTIFACTS_DIR / "retrieval_comparison.png"

DATASET_NAME = "CohereLabs/Global-MMLU"
DATASET_CONFIG = "id"
MMLU_PROX_DATASET_NAME = "li-lab/MMLU-ProX"
MMLU_PROX_CONFIG = "id"

INDOBERT_BACKBONE = "indobenchmark/indobert-base-p1"
DENSE_MODEL_NAME = "intfloat/multilingual-e5-small"

RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.65
THRESHOLDS_TO_EVAL = [0.55, 0.65, 0.75]
SOFT_FILTER_THRESHOLD = 0.80
LOW_SIM_SPARSE_THRESHOLD = 0.12
LOW_SIM_DENSE_THRESHOLD = 0.80

SUBJECT_TO_COURSE: dict[str, str] = {
    "college_computer_science": "Algoritma, Struktur Data & Teori Komputasi",
    "high_school_computer_science": "Algoritma, Struktur Data & Teori Komputasi",
    "computer_security": "Keamanan Siber & Jaringan",
    "machine_learning": "Kecerdasan Buatan & Machine Learning",
    "abstract_algebra": "Matematika Diskrit & Logika",
    "formal_logic": "Matematika Diskrit & Logika",
    "electrical_engineering": "Sistem Digital & Arsitektur Komputer",
}

MMLU_PROX_SRC_TO_COURSE: dict[str, str] = {
    "stemez-ComputerScience": "Algoritma, Struktur Data & Teori Komputasi",
    "stemez-ElectricCircuits": "Sistem Digital & Arsitektur Komputer",
}

ALL_SUBJECT_TO_COURSE: dict[str, str] = {
    **SUBJECT_TO_COURSE,
    **MMLU_PROX_SRC_TO_COURSE,
}

COURSE_LABELS: list[str] = sorted(set(ALL_SUBJECT_TO_COURSE.values()))
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(COURSE_LABELS)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(COURSE_LABELS)}
