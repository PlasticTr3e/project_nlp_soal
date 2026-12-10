"""Single source of truth for paths, data sources, label taxonomy, and fixed hyperparameters.

V3 (branch v3-23matkul): 23 mata kuliah in 7 rumpun, Global-MMLU `id` only,
native Indonesian test set (test_asli) + IndoMMLU out-of-scope set (OOD).
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
MANUAL_DIR = DATA_DIR / "manual"          # human-made files (audit, native test set, rater sheets)
PROCESSED_DIR = DATA_DIR / "processed"    # frozen splits produced by data_prep
EVAL_DIR = ARTIFACTS_DIR / "eval"
PREDS_DIR = EVAL_DIR / "preds"
FIG_DIR = ARTIFACTS_DIR / "figures"

# ---- processed data (frozen after Fase 2) ----
TRAIN_PATH = PROCESSED_DIR / "train.parquet"
VAL_PATH = PROCESSED_DIR / "val.parquet"
TEST_TERJ_PATH = PROCESSED_DIR / "test_terj.parquet"
TEST_ASLI_PATH = PROCESSED_DIR / "test_asli.parquet"
OOD_VAL_PATH = PROCESSED_DIR / "ood_val.parquet"
OOD_TEST_PATH = PROCESSED_DIR / "ood_test.parquet"
CATALOG_PATH = PROCESSED_DIR / "catalog.parquet"
BANK_SOAL_CSV = PROCESSED_DIR / "bank_soal.csv"
DATASET_STATS_CSV = PROCESSED_DIR / "dataset_stats.csv"
NEAR_DUP_CSV = PROCESSED_DIR / "near_duplicates.csv"
TEST_ASLI_MIRIP_CSV = PROCESSED_DIR / "test_asli_mirip_gmmlu.csv"

# ---- manual inputs ----
AUDIT_SAMPLE_CSV = MANUAL_DIR / "audit_sampel.csv"
AUDIT_DROP_CSV = MANUAL_DIR / "audit_buang.csv"
TEST_ASLI_CSV = MANUAL_DIR / "test_asli.csv"
RATER_SHEETS = [MANUAL_DIR / "penilaian_rater1.csv", MANUAL_DIR / "penilaian_rater2.csv"]

# ---- model artifacts ----
LABEL_MAPPING_PATH = ARTIFACTS_DIR / "label_mapping.json"
VECTORIZER_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"
SVM_MODEL_PATH = ARTIFACTS_DIR / "svm_classifier.joblib"
SVM_CONFIG_PATH = ARTIFACTS_DIR / "svm_config.json"
TAU_SVM_PATH = ARTIFACTS_DIR / "tau_svm.json"
SVM_TRAIN_MATRIX_PATH = ARTIFACTS_DIR / "svm_train_tfidf.npz"   # train items in classifier space (OOD similarity gate)
TAU_INDOBERT_PATH = ARTIFACTS_DIR / "tau_indobert.json"
INDOBERT_DIR_TEMPLATE = "indobert_s{seed}"            # artifacts/indobert_s13, ... (gitignored)
INDOBERT_CHECKPOINT_DIR = ARTIFACTS_DIR / "indobert_checkpoints"
INDOBERT_SUMMARY_PATH = ARTIFACTS_DIR / "indobert_seeds.json"

# retrieval index over the catalog
BANK_MATRIX_PATH = ARTIFACTS_DIR / "bank_soal_tfidf.npz"                 # classifier vectorizer view (ablation)
RETRIEVAL_TFIDF_VECTORIZER_PATH = ARTIFACTS_DIR / "retrieval_tfidf_vectorizer.joblib"  # APP retrieval
RETRIEVAL_TFIDF_MATRIX_PATH = ARTIFACTS_DIR / "bank_soal_retrieval_tfidf.npz"
RETRIEVAL_BM25_VECTORIZER_PATH = ARTIFACTS_DIR / "retrieval_bm25_vectorizer.joblib"    # ablation only
RETRIEVAL_BM25_TF_PATH = ARTIFACTS_DIR / "bank_soal_bm25_tf.npz"
DENSE_EMBEDDINGS_PATH = ARTIFACTS_DIR / "bank_soal_dense.npy"                          # ablation only

# ---- evaluation outputs ----
EVAL_REPORT_PATH = EVAL_DIR / "eval_report.json"
RESULTS_CSV = EVAL_DIR / "results.csv"
FINAL_LOCK_PATH = EVAL_DIR / "FINAL_RUN.json"

# ---- data sources ----
GMMLU_REPO = "CohereLabs/Global-MMLU"
GMMLU_FILES = {"test": "id/test-00000-of-00001.parquet", "dev": "id/dev-00000-of-00001.parquet"}
GMMLU_LICENSE = "Apache-2.0"
INDOMMLU_REPO = "indolem/IndoMMLU"
INDOMMLU_FILE = "IndoMMLU.csv"
INDOMMLU_LICENSE = "CC BY-NC-SA 4.0"

INDOBERT_BACKBONE = "indobenchmark/indobert-base-p1"
DENSE_MODEL_NAME = "intfloat/multilingual-e5-small"   # retrieval ablation only, not used by the app

# ---- fixed experimental settings ----
RANDOM_STATE = 42
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)       # train / val / test_terj, stratified by subject
NEAR_DUP_COSINE = 0.90                     # within Global-MMLU near-duplicate removal
LEAKAGE_COSINE = 0.80                      # test_asli vs Global-MMLU: flag for manual rewrite
RETRIEVAL_DUP_COSINE = 0.95                # hide near-identical items from "soal serupa"
TARGET_SELECTIVE_ACC = 0.90                # tau = smallest threshold giving >= 90% accuracy on answered val items
MIN_COVERAGE_FALLBACK = 0.50
OOD_N_TOTAL = 230                          # IndoMMLU out-of-scope items, split half val / half test
OOD_SUBJECTS = ["Sejarah", "PPKN", "Kesenian", "Penjaskes", "Agama Islam", "Agama Kristen", "Agama Hindu"]
OOD_LEVEL_KEYWORDS = ("SMA", "PTN")
INDOBERT_SEEDS = [13, 42, 2026]
TOP_K = 5
SVM_GRID = {
    "features": [("word", (1, 1)), ("word", (1, 2)), ("char_wb", (3, 5))],
    "min_df": [1, 2],
    "C": [0.1, 1.0, 10.0],
}
LEARNING_CURVE_FRACTIONS = [0.25, 0.50, 0.75, 1.00]
LEARNING_CURVE_SEEDS = [13, 42, 2026]
SIM_GATE_KEEP_IN_DOMAIN = 0.95       # gate keeps >= 95% of in-scope val items
SIM_GATE_MIN_GAIN = 0.10             # only enable the gate if it rejects >= 10 pts more of ood_val
BOOTSTRAP_N = 1000

# ---- taxonomy: 25 Global-MMLU subjects -> 23 courses -> 7 rumpun ----
SUBJECT_TO_COURSE: dict[str, str] = {
    "college_computer_science": "Algoritma & Struktur Data",
    "machine_learning": "Pembelajaran Mesin",
    "computer_security": "Keamanan Komputer",
    "formal_logic": "Logika",
    "logical_fallacies": "Logika",
    "electrical_engineering": "Dasar Teknik Elektro",
    "college_mathematics": "Kalkulus & Aljabar Linear",
    "abstract_algebra": "Struktur Aljabar",
    "high_school_statistics": "Statistika Dasar",
    "college_physics": "Fisika Dasar",
    "college_chemistry": "Kimia Dasar",
    "college_biology": "Biologi Umum",
    "astronomy": "Pengantar Astronomi",
    "professional_psychology": "Psikologi Umum",
    "high_school_psychology": "Psikologi Umum",
    "marketing": "Manajemen Pemasaran",
    "management": "Pengantar Manajemen",
    "econometrics": "Ekonometrika",
    "high_school_macroeconomics": "Pengantar Ekonomi Makro",
    "high_school_microeconomics": "Pengantar Ekonomi Mikro",
    "business_ethics": "Etika Bisnis",
    "sociology": "Pengantar Sosiologi",
    "philosophy": "Pengantar Filsafat",
    "public_relations": "Hubungan Masyarakat",
    "international_law": "Hukum Internasional",
}

RUMPUN_TO_COURSES: dict[str, list[str]] = {
    "Informatika": ["Algoritma & Struktur Data", "Pembelajaran Mesin", "Keamanan Komputer", "Logika"],
    "Teknik Elektro": ["Dasar Teknik Elektro"],
    "Matematika & Statistika": ["Kalkulus & Aljabar Linear", "Struktur Aljabar", "Statistika Dasar"],
    "Sains": ["Fisika Dasar", "Kimia Dasar", "Biologi Umum", "Pengantar Astronomi"],
    "Psikologi": ["Psikologi Umum"],
    "Ekonomi & Bisnis": [
        "Manajemen Pemasaran", "Pengantar Manajemen", "Ekonometrika",
        "Pengantar Ekonomi Makro", "Pengantar Ekonomi Mikro", "Etika Bisnis",
    ],
    "Sosial & Humaniora": [
        "Pengantar Sosiologi", "Pengantar Filsafat", "Hubungan Masyarakat", "Hukum Internasional",
    ],
}

COURSE_TO_RUMPUN: dict[str, str] = {c: r for r, cs in RUMPUN_TO_COURSES.items() for c in cs}
COURSE_LABELS: list[str] = sorted(set(SUBJECT_TO_COURSE.values()))
RUMPUN_LABELS: list[str] = list(RUMPUN_TO_COURSES.keys())
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(COURSE_LABELS)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(COURSE_LABELS)}

assert set(COURSE_TO_RUMPUN) == set(COURSE_LABELS), "Every course must belong to exactly one rumpun"


def ensure_dirs() -> None:
    for d in (ARTIFACTS_DIR, MANUAL_DIR, PROCESSED_DIR, EVAL_DIR, PREDS_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
