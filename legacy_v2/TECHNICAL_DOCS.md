# Technical Documentation — Indonesian Exam Question Classification & Similar-Question Retrieval (`project_nlp_soal`)

> **Version:** V2 (Multi-Source Dataset + Hybrid Multi-Signal In-Memory Retrieval + Streamlit Inference Demo)  
> **Domain:** Bahasa Indonesia Computer Science / Informatics Multiple-Choice Exam Questions  
> **Entry Points:** [`run_all.py`](run_all.py) (training & evaluation), [`app.py`](app.py) (Streamlit demo), [`UAS_ML.ipynb`](UAS_ML.ipynb) (Colab notebook), [`src/pipeline.py`](src/pipeline.py) (`ExamQuestionPipeline`)

---

## Table of Contents

1. [Executive Summary & System Architecture](#1-executive-summary--system-architecture)
2. [Repository Structure & Artifact Inventory](#2-repository-structure--artifact-inventory)
3. [Configuration & Course Taxonomy (`src/config.py`)](#3-configuration--course-taxonomy-srcconfigpy)
4. [Data Preparation & Corpus Specification (`src/data_prep.py`)](#4-data-preparation--corpus-specification-srcdata_preppy)
5. [Feature Engineering & Vectorization (`src/features.py`)](#5-feature-engineering--vectorization-srcfeaturespy)
6. [Classification Models & Training Pipelines](#6-classification-models--training-pipelines)
7. [In-Memory Retrieval Index & Engine (`src/build_retrieval_index.py` & `src/retriever.py`)](#7-in-memory-retrieval-index--engine-srcbuild_retrieval_indexpy--srcretrieverpy)
8. [End-to-End Inference Pipeline (`src/pipeline.py`)](#8-end-to-end-inference-pipeline-srcpipelinepy)
9. [Evaluation Methodology & Benchmark Results (`src/evaluate.py`)](#9-evaluation-methodology--benchmark-results-srcevaluatepy)
10. [Orchestration, Notebook & Streamlit Inference Demo](#10-orchestration-notebook--streamlit-inference-demo)
11. [Environment, Dependencies & Operational Runbook](#11-environment-dependencies--operational-runbook)
12. [Known Limitations & Future Work](#12-known-limitations--future-work)

---

## 1. Executive Summary & System Architecture

`project_nlp_soal` is an end-to-end Indonesian Natural Language Processing (NLP) system that accepts an exam question (optionally accompanied by multiple-choice options `A`–`D`) and produces **two synchronized outputs** in a single inference pass:

1. **Course Classification (5-Class):** Predicts which Computer Science / Informatics course scope the question belongs to using a **Calibrated Linear SVM** over sparse TF-IDF n-grams as the primary fast classifier, backed by a confidence-gated **fine-tuned IndoBERT** (`indobenchmark/indobert-base-p1`) fallback when SVM confidence falls below `0.65`.
2. **In-Memory Top-K Similar-Question Retrieval:** Retrieves the `K` most similar reference questions directly from RAM—without any external vector database—by fusing **Okapi BM25 + Tuned TF-IDF** (using a logic-preserving Indonesian exam stopword list) and **Multilingual Dense Embeddings** (`intfloat/multilingual-e5-small`) via **Reciprocal Rank Fusion (RRF)**, guided by **Soft Top-2 Course Filtering** (`confidence < 0.80`) and guarded by a **`low_similarity_warning`** detector.

### Design Principles

- **Fast-Path / Slow-Path Routing:** Most queries (`82.54%` on the test set at `threshold=0.65`) are classified in ~`3.87 ms` (GPU test environment) by Linear SVM without invoking the Transformer; uncertain queries (`17.46%`) automatically escalate to IndoBERT.
- **Zero External Database Overhead:** All retrieval indices—baseline TF-IDF CSR, tuned TF-IDF CSR, BM25 term-frequency CSR, and `float32` E5-Small dense embeddings—fit into **1,539.08 KB (~1.50 MB)** of RAM for the 754-question reference bank.
- **Format-Leakage Prevention:** Multi-source datasets (`Global-MMLU` with 4 options and `MMLU-ProX` with 10 options) are deterministically normalized to 4 options (`A`–`D`) and deduplicated across sources before stratified splitting.

### End-to-End Architecture Diagram

```mermaid
flowchart TD
    subgraph OFFLINE["Offline Training & Indexing Pipeline (run_all.py)"]
        D1["Global-MMLU id (818 raw)"] --> DP["src/data_prep.py: Normalize A-D, Deduplicate (-2), Stratified 80/20 Split"]
        D2["MMLU-ProX id STEMEZ (127 raw)"] --> DP
        DP --> TR["artifacts/train_ref.parquet (754 rows)"]
        DP --> TE["artifacts/test_eval.parquet (189 rows)"]
        TR --> SVM["src/train_svm.py: TF-IDF (15k) + Calibrated LinearSVC"]
        TR --> IDX["src/build_retrieval_index.py: Tuned TF-IDF + BM25 CSR + E5-Small Dense"]
        TR --> BERT["src/train_indobert.py: Fine-tune indobert-base-p1 (640 train / 114 val)"]
        TE --> EVAL["src/evaluate.py: Ablations, Stress Tests & Plots"]
        SVM --> EVAL
        IDX --> EVAL
        BERT --> EVAL
    end

    subgraph ONLINE["Online Inference Pipeline (ExamQuestionPipeline / app.py)"]
        Q["Input Question Text (Q + optional A-D)"] --> V["TF-IDF Vectorizer + Calibrated LinearSVM"]
        V --> C1{"SVM Confidence >= 0.65?"}
        C1 -- Yes --> P1["Use LinearSVM Prediction & Probas"]
        C1 -- No --> IB["Run IndoBERT Fallback (max_len=256)"] --> P2["Use IndoBERT Prediction & Probas"]
        P1 --> F1{"Final Confidence >= 0.80?"}
        P2 --> F1
        F1 -- Yes --> HT["Hard Top-1 Subject Filter"]
        F1 -- No --> ST["Soft Top-2 Course Filter (0.85 + 0.15 * weight)"]
        HT --> RET["QuestionRetriever.search(): BM25 + Tuned TF-IDF + E5-Small RRF"]
        ST --> RET
        RET --> LSW["Check low_similarity_warning & Exclude Exact Match (>= 0.999)"]
        LSW --> OUT["Dual-Output Dict: Predicted Course + Top-K Similar Questions"]
    end
```

---

## 2. Repository Structure & Artifact Inventory

### Workspace Directory Tree

```text
project_nlp_soal/
├── .gitignore
├── PROJECT.md
├── TECHNICAL_DOCS.md
├── UAS_ML.ipynb
├── app.py
├── requirements.txt
├── run_all.py
├── src/
│   ├── __init__.py
│   ├── build_retrieval_index.py
│   ├── config.py
│   ├── data_prep.py
│   ├── evaluate.py
│   ├── features.py
│   ├── pipeline.py
│   ├── retriever.py
│   ├── train_indobert.py
│   └── train_svm.py
└── artifacts/
    ├── bank_soal_bm25_tf.npz
    ├── bank_soal_dense.npy
    ├── bank_soal_retrieval_tfidf.npz
    ├── bank_soal_tfidf.npz
    ├── confusion_matrices.png
    ├── eval_report.json
    ├── indobert_model/
    │   ├── config.json
    │   ├── model.safetensors
    │   ├── tokenizer.json
    │   ├── tokenizer_config.json
    │   └── training_args.bin
    ├── label_mapping.json
    ├── retrieval_bm25_vectorizer.joblib
    ├── retrieval_comparison.png
    ├── retrieval_tfidf_vectorizer.joblib
    ├── svm_classifier.joblib
    ├── test_eval.parquet
    ├── tfidf_vectorizer.joblib
    └── train_ref.parquet
```

> **Git Ignore Rules (`.gitignore`):** `artifacts/indobert_model/*` and `.venv/*` are excluded from version control due to the ~497.8 MB `model.safetensors` weights and local virtual environment binaries.

### Complete Artifact Inventory (19 Files)

| Artifact Path | Format / Shape | Disk Size | RAM Footprint | Producer Module |
| :--- | :--- | ---: | ---: | :--- |
| `artifacts/train_ref.parquet` | Parquet `(754, 13)` | 288.12 KB | — | `src/data_prep.py` |
| `artifacts/test_eval.parquet` | Parquet `(189, 13)` | 83.61 KB | — | `src/data_prep.py` |
| `artifacts/label_mapping.json` | JSON (5 classes, 9 subjects) | 1.39 KB | — | `src/data_prep.py` |
| `artifacts/tfidf_vectorizer.joblib` | `TfidfVectorizer` (15,000 terms) | 612.13 KB | — | `src/train_svm.py` |
| `artifacts/bank_soal_tfidf.npz` | CSR `(754, 15000)`, `nnz=37,591` | 236.01 KB | 443.47 KB | `src/train_svm.py` |
| `artifacts/svm_classifier.joblib` | `CalibratedClassifierCV` (`sklearn 1.6.1`) | 2,937.12 KB | — | `src/train_svm.py` |
| `artifacts/retrieval_tfidf_vectorizer.joblib` | `TfidfVectorizer` (3,270 terms) | 128.07 KB | — | `src/build_retrieval_index.py` |
| `artifacts/bank_soal_retrieval_tfidf.npz` | CSR `(754, 3270)` | 119.19 KB | 204.04 KB | `src/build_retrieval_index.py` |
| `artifacts/retrieval_bm25_vectorizer.joblib` | `CountVectorizer` (3,270 terms) | 102.19 KB | — | `src/build_retrieval_index.py` |
| `artifacts/bank_soal_bm25_tf.npz` | CSR `(754, 3270)` | 34.92 KB | 204.04 KB | `src/build_retrieval_index.py` |
| `artifacts/bank_soal_dense.npy` | `np.ndarray` `float32 (754, 384)` | 1,131.12 KB | 1,131.00 KB | `src/build_retrieval_index.py` |
| `artifacts/indobert_model/model.safetensors` | SafeTensors (`BertForSequenceClassification`) | 486,137.01 KB | — | `src/train_indobert.py` |
| `artifacts/indobert_model/config.json` | HuggingFace model config | 1.61 KB | — | `src/train_indobert.py` |
| `artifacts/indobert_model/tokenizer.json` | Fast WordPiece tokenizer (`vocab=50,000`) | 692.50 KB | — | `src/train_indobert.py` |
| `artifacts/indobert_model/tokenizer_config.json` | Tokenizer metadata | 0.37 KB | — | `src/train_indobert.py` |
| `artifacts/indobert_model/training_args.bin` | Serialized HF `TrainingArguments` | 5.20 KB | — | `src/train_indobert.py` |
| `artifacts/eval_report.json` | Full evaluation metrics & demo outputs | 54.12 KB | — | `src/evaluate.py` |
| `artifacts/confusion_matrices.png` | 150 DPI 3-panel confusion matrix plot | 89.75 KB | — | `src/evaluate.py` |
| `artifacts/retrieval_comparison.png` | 150 DPI 6-strategy ablation bar chart | 128.44 KB | — | `src/evaluate.py` |

---

## 3. Configuration & Course Taxonomy (`src/config.py`)

`src/config.py` is the single source of truth for filesystem paths, HuggingFace dataset/model identifiers, deterministic seeds, routing thresholds, and subject-to-course label mappings.

### Core Constants & Hyperparameters

| Constant | Value | Purpose |
| :--- | :--- | :--- |
| `PROJECT_ROOT` | `Path(__file__).resolve().parents[1]` | Repository root path |
| `ARTIFACTS_DIR` | `PROJECT_ROOT / "artifacts"` | Output directory for models, indices, datasets, reports |
| `DATASET_NAME` / `DATASET_CONFIG` | `"CohereLabs/Global-MMLU"` / `"id"` | Primary Indonesian exam dataset |
| `MMLU_PROX_DATASET_NAME` / `MMLU_PROX_CONFIG` | `"li-lab/MMLU-ProX"` / `"id"` | Secondary Indonesian STEMEZ exam dataset |
| `INDOBERT_BACKBONE` | `"indobenchmark/indobert-base-p1"` | Pretrained Indonesian BERT backbone for fallback classifier |
| `DENSE_MODEL_NAME` | `"intfloat/multilingual-e5-small"` | Multilingual 384-dim dense embedding model for retrieval |
| `RANDOM_STATE` | `42` | Global seed for splits, MMLU-ProX distractor sampling, SVM & IndoBERT |
| `DEFAULT_THRESHOLD` | `0.65` | SVM confidence threshold below which IndoBERT fallback triggers |
| `THRESHOLDS_TO_EVAL` | `[0.55, 0.65, 0.75]` | Threshold sweep evaluated in `src/evaluate.py` |
| `SOFT_FILTER_THRESHOLD` | `0.80` | Final confidence threshold below which Soft Top-2 retrieval filter activates |
| `LOW_SIM_SPARSE_THRESHOLD` | `0.12` | Sparse similarity lower bound for `low_similarity_warning` |
| `LOW_SIM_DENSE_THRESHOLD` | `0.80` | Dense cosine similarity lower bound for `low_similarity_warning` |

### Target Course Taxonomy (5 Classes, 9 Source Subjects)

`COURSE_LABELS` is constructed via `sorted(set(ALL_SUBJECT_TO_COURSE.values()))`, yielding deterministic alphabetical label IDs `0`–`4`:

| `label_id` | `course_label` | Mapped Source `subject` Values | Source Dataset(s) |
| :---: | :--- | :--- | :--- |
| `0` | `Algoritma, Struktur Data & Teori Komputasi` | `college_computer_science`, `high_school_computer_science`, `stemez-ComputerScience` | `Global-MMLU`, `MMLU-ProX` |
| `1` | `Keamanan Siber & Jaringan` | `computer_security` | `Global-MMLU` |
| `2` | `Kecerdasan Buatan & Machine Learning` | `machine_learning` | `Global-MMLU` |
| `3` | `Matematika Diskrit & Logika` | `abstract_algebra`, `formal_logic` | `Global-MMLU` |
| `4` | `Sistem Digital & Arsitektur Komputer` | `electrical_engineering`, `stemez-ElectricCircuits` | `Global-MMLU`, `MMLU-ProX` |

---

## 4. Data Preparation & Corpus Specification (`src/data_prep.py`)

### Ingestion & Normalization Pipeline

`run_data_prep()` executes the following deterministic sequence:

1. **Global-MMLU (`_load_global_mmlu_id()`):**
   - Loads `CohereLabs/Global-MMLU` (`name="id"`), iterating over all available splits (`test` and `dev`).
   - Tags `source_split` and filters `subject` to the 7 subjects in `SUBJECT_TO_COURSE`.
   - Sets `dataset_source = "global_mmlu_id"`, maps `course_label` and `label_id`, and constructs `full_text`.
2. **MMLU-ProX STEMEZ (`_load_mmlu_prox_stemez_id()` & `_normalize_mmlu_prox_row()`):**
   - Loads `li-lab/MMLU-ProX` (`name="id"`, `split="test"`) and filters `src` to `stemez-ComputerScience` and `stemez-ElectricCircuits`.
   - **Deterministic 10-to-4 Option Normalization:** MMLU-ProX rows have up to 10 options (`option_0`..`option_9`) and an integer `answer_index`. To prevent format leakage (classifiers or retrievers distinguishing datasets by number of options), `_normalize_mmlu_prox_row()`:
     - Extracts the gold option `raw_opts[answer_index]` and all valid non-empty distractors (requiring at least 3 valid distractors).
     - Initializes `rng = random.Random(RANDOM_STATE + qid)` where `qid = int(row["question_id"])`.
     - Samples 3 distractors (`rng.sample(distractors, 3)`), combines them with the gold option, and shuffles (`rng.shuffle`) into `option_a`–`option_d` with updated `answer` letter (`"A"`–`"D"`).
     - Assigns `sample_id = f"mmlu_prox/{src_name}/{qid}"` and `dataset_source = "mmlu_prox_id"`.
3. **Unified Text Representation (`build_full_text()`):**
   $$
   \texttt{full\_text} = \texttt{"\{question\} A. \{option\_a\} B. \{option\_b\} C. \{option\_c\} D. \{option\_d\}"}
   $$
4. **Cross-Source Deduplication:**
   - Normalizes question stems via `question.astype(str).str.strip().str.lower()` and drops duplicates (`keep="first"`).
   - Across the 945 raw combined rows (818 Global-MMLU + 127 MMLU-ProX), **2 cross-source duplicates were removed**, yielding **943 unique questions** (note: `PROJECT.md` references the pre-dedup raw count of 945; actual stored splits total 943).
5. **Stratified Train/Test Split:**
   - Uses `train_test_split(..., test_size=0.20, random_state=42, stratify=combined_df["subject"])`, stratifying on the fine-grained 9 `subject` values rather than only the 5 coarse `course_label` classes.
   - Outputs `artifacts/train_ref.parquet` (**754 rows**, `80%` — used both as the training set and as the in-memory reference bank) and `artifacts/test_eval.parquet` (**189 rows**, `20%`), plus `artifacts/label_mapping.json`.

### Parquet Schema (`13` Columns)

| Column | Dtype | Example / Description |
| :--- | :--- | :--- |
| `sample_id` | `str` | `"college_computer_science/test/69"` or `"mmlu_prox/stemez-ComputerScience/..."` |
| `dataset_source` | `str` | `"global_mmlu_id"` or `"mmlu_prox_id"` |
| `source_split` | `str` | `"test"` or `"dev"` |
| `subject` | `str` | Original subject or `src` name (9 unique values) |
| `course_label` | `str` | One of the 5 target course names |
| `label_id` | `int64` | Integer class ID `0`–`4` |
| `question` | `str` | Question stem |
| `option_a`..`option_d` | `str` | Normalized 4 multiple-choice option texts |
| `answer` | `str` | Gold answer letter (`"A"`, `"B"`, `"C"`, or `"D"`) |
| `full_text` | `str` | Concatenated question + `A.`–`D.` options used for training & indexing |

### Corpus Distribution Breakdown (`943` Total Questions)

#### By Dataset Source

| `dataset_source` | `train_ref` (80%) | `test_eval` (20%) | Total |
| :--- | ---: | ---: | ---: |
| `global_mmlu_id` | 653 | 163 | 816 |
| `mmlu_prox_id` | 101 | 26 | 127 |
| **Total** | **754** | **189** | **943** |

#### By Target Course (`course_label`)

| `course_label` | `train_ref` | `test_eval` | Total |
| :--- | ---: | ---: | ---: |
| `Algoritma, Struktur Data & Teori Komputasi` | 216 | 54 | 270 |
| `Keamanan Siber & Jaringan` | 84 | 21 | 105 |
| `Kecerdasan Buatan & Machine Learning` | 92 | 23 | 115 |
| `Matematika Diskrit & Logika` | 189 | 47 | 236 |
| `Sistem Digital & Arsitektur Komputer` | 173 | 44 | 217 |
| **Total** | **754** | **189** | **943** |

#### By Original Source Subject (`subject`)

| `subject` | Mapped Course | `train_ref` | `test_eval` | Total |
| :--- | :--- | ---: | ---: | ---: |
| `abstract_algebra` | Matematika Diskrit & Logika | 84 | 21 | 105 |
| `college_computer_science` | Algoritma, Struktur Data & Teori Komputasi | 84 | 21 | 105 |
| `computer_security` | Keamanan Siber & Jaringan | 84 | 21 | 105 |
| `electrical_engineering` | Sistem Digital & Arsitektur Komputer | 120 | 30 | 150 |
| `formal_logic` | Matematika Diskrit & Logika | 105 | 26 | 131 |
| `high_school_computer_science` | Algoritma, Struktur Data & Teori Komputasi | 84 | 21 | 105 |
| `machine_learning` | Kecerdasan Buatan & Machine Learning | 92 | 23 | 115 |
| `stemez-ComputerScience` | Algoritma, Struktur Data & Teori Komputasi | 48 | 12 | 60 |
| `stemez-ElectricCircuits` | Sistem Digital & Arsitektur Komputer | 53 | 14 | 67 |

---

## 5. Feature Engineering & Vectorization (`src/features.py`)

`src/features.py` defines three sparse vectorizers tailored to classification versus retrieval, along with persistence helpers `fit_transform_and_save()` (saving via `joblib.dump` and `scipy.sparse.save_npz(..., compressed=True)`) and `load_tfidf_artifacts()`.

### Logic-Safe Indonesian Exam Stopword List (`INDONESIAN_EXAM_STOPWORDS`)

Contains **74 sorted terms** covering Indonesian function words and generic multiple-choice exam phrasing (`"apakah"`, `"berikut"`, `"manakah"`, `"opsi"`, `"pernyataan"`, `"pertimbangkan"`, `"pilihan"`, `"tentukan"`, `"jawaban"`, `"diberikan"`, etc.).

Crucially, **logical, quantifier, and negation operators are intentionally excluded from the stopword list** so formal-logic, discrete-math, and constraint-satisfaction questions retain their semantic polarity:
- Preserved operators: `jika`, `maka`, `tidak`, `bukan`, `semua`, `setiap`, `atau`, `dan`, `benar`, `salah`, `hanya`.

### Vectorizer Comparison

| Property | `build_tfidf_vectorizer()` (SVM & Baseline) | `build_retrieval_tfidf_vectorizer()` (Tuned Sparse) | `build_bm25_vectorizer()` (BM25 TF) |
| :--- | :--- | :--- | :--- |
| **Class** | `TfidfVectorizer` | `TfidfVectorizer` | `CountVectorizer` |
| **`ngram_range`** | `(1, 2)` | `(1, 2)` | `(1, 2)` |
| **`sublinear_tf`** | `True` | `True` | N/A (raw term counts) |
| **`max_features`** | `15000` | `20000` | `20000` |
| **`strip_accents`** | `"unicode"` | `"unicode"` | `"unicode"` |
| **`stop_words`** | `None` | `INDONESIAN_EXAM_STOPWORDS` (74 terms) | `INDONESIAN_EXAM_STOPWORDS` (74 terms) |
| **`max_df`** | `1.0` (default) | `0.85` | `0.85` |
| **`min_df`** | `1` (default) | `2` | `2` |
| **Resulting Vocab / Matrix** | `15,000` terms (`(754, 15000)`) | `3,270` terms (`(754, 3270)`) | `3,270` terms (`(754, 3270)`) |

---

## 6. Classification Models & Training Pipelines

### 6.1 Calibrated Linear SVM (`src/train_svm.py`)

`run_train_svm()` fits the sparse baseline vectorizer (`build_tfidf_vectorizer()`) on all `754` `train_ref` `full_text` documents and trains a calibrated linear support vector classifier:

- **Base Estimator:** `LinearSVC(class_weight="balanced", random_state=42)` — compensates for class imbalance across the 5 courses (ranging from 84 to 216 training samples).
- **Probability Calibration:** `CalibratedClassifierCV(estimator=base_svm, cv=5, method="sigmoid")` — fits 5-fold Platt sigmoid calibration so `predict_proba()` outputs calibrated confidence scores usable for the `0.65` IndoBERT fallback gate and `0.80` Soft Top-2 filter gate.
- **Leakage-Free Cross-Validation:** Evaluates a fresh `sklearn.pipeline.Pipeline([("tfidf", ...), ("clf", ...)])` inside `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` so TF-IDF vocabulary is fit only inside each fold.
- **Training Summary:**
  - Sparse matrix shape: `(754, 15000)` (`nnz = 37,591`, sparsity = `99.6676%`).
  - Compressed `.npz` disk size: `236.01 KB`; CSR RAM footprint: `443.47 KB`.
  - **5-Fold CV Macro F1:** `0.8802 (+/- 0.0367)`.
  - Serialized model (`artifacts/svm_classifier.joblib`): `2,937.12 KB`, pickled under **`scikit-learn 1.6.1`**.

### 6.2 Fine-Tuned IndoBERT (`src/train_indobert.py`)

`run_train_indobert()` fine-tunes **`indobenchmark/indobert-base-p1`** (`BertForSequenceClassification`) as both a strong neural baseline and the low-confidence fallback model:

- **Model Architecture (`artifacts/indobert_model/config.json`):**
  - 12 Transformer encoder layers, 12 attention heads, `hidden_size=768`, `intermediate_size=3072`, `vocab_size=50000`, `max_position_embeddings=512`, `problem_type="single_label_classification"`, `num_labels=5`, saved with `transformers 5.24.0`.
- **Internal Train/Val Split:** Stratified `85% / 15%` split of `train_ref.parquet` on `label_id` (`random_state=42`), yielding **640 training samples** and **114 internal validation samples**.
- **Deterministic Seeding:** `_set_deterministic_seeds(42)` sets `random`, `numpy`, `torch` (CPU + CUDA), and `transformers.set_seed(42)`.
- **Training Configuration (`TrainingArguments`):**

| Parameter | Value | Parameter | Value |
| :--- | :--- | :--- | :--- |
| `max_length` (tokenizer) | `256` (truncated) | `per_device_train_batch_size` | `16` |
| Padding | Dynamic (`DataCollatorWithPadding`) | `per_device_eval_batch_size` | `32` |
| `learning_rate` | `3e-5` | `num_train_epochs` | `5` |
| `weight_decay` | `0.01` | `warmup_steps` | `0.1` (fraction) |
| `fp16` | `torch.cuda.is_available()` | `metric_for_best_model` | `"macro_f1"` (`greater_is_better=True`) |
| `eval_strategy` / `save_strategy` | `"epoch"` / `"epoch"` | `load_best_model_at_end` | `True` (`save_total_limit=2`) |
| Early Stopping | `EarlyStoppingCallback(patience=2)` | Checkpoints cleanup | `INDOBERT_CHECKPOINT_DIR` deleted post-save |

- **Colab GPU Training Metrics (`32.62 s` runtime):**
  - `val_loss = 0.1309`
  - `val_accuracy = 0.9386`
  - `val_macro_f1 = 0.9342`
  - `val_weighted_f1 = 0.9373`

---

## 7. In-Memory Retrieval Index & Engine (`src/build_retrieval_index.py` & `src/retriever.py`)

### Index Construction (`run_build_retrieval_index()`)

Reads `train_ref.parquet` (`754` questions) and builds three complementary in-memory indices:

1. **Tuned TF-IDF CSR:** `754 x 3,270` (`119.19 KB` disk, `204.04 KB` RAM).
2. **Okapi BM25 Term-Frequency CSR:** `754 x 3,270` integer counts (`34.92 KB` disk, `204.04 KB` RAM).
3. **Multilingual Dense Embeddings:** Encoded with `intfloat/multilingual-e5-small` (`SentenceTransformer`, `batch_size=64`, `normalize_embeddings=True`, `dtype=float32`) using the E5 asymmetric **`"passage: "`** prefix on every reference document. Shape: `(754, 384)` (`1,131.12 KB` disk, `1,131.00 KB` RAM; encoded in `8.45 s` on Colab GPU).

- **Total Hybrid Retrieval RAM Footprint:** `204.04 + 204.04 + 1,131.00 = 1,539.08 KB` (**~1.50 MB**).

### Mathematical Scoring & Fusion (`QuestionRetriever`)

#### 1. Okapi BM25 (`_score_bm25`, `k1=1.5`, `b=0.75`)

At initialization, `QuestionRetriever` precomputes document lengths $\text{dl}_i = \sum_t \text{tf}_{i,t}$, average document length $\text{avgdl}$, document frequencies $\text{df}_t$, and Robertson–Sparck Jones IDF:

$$
\text{IDF}(t) = \ln\left(\frac{N - \text{df}_t + 0.5}{\text{df}_t + 0.5} + 1.0\right)
$$

For a query $q$ with unique matched term counts $q_t$ over filtered candidate indices $i$:

$$
\text{BM25}(q, d_i) = \sum_{t \in q} q_t \cdot \text{IDF}(t) \cdot \frac{\text{tf}_{i,t} \cdot (k_1 + 1)}{\max\left(\text{tf}_{i,t} + k_1 \cdot \left(1 - b + b \cdot \frac{\text{dl}_i}{\text{avgdl}}\right),\; 10^{-9}\right)}
$$

#### 2. Asymmetric Dense Cosine Similarity (`encode_query`)

Queries are prefixed with **`"query: "`** and L2-normalized (`float32`), so cosine similarity reduces to a matrix-vector dot product over candidate rows:

$$
s_{\text{dense}}(q, d_i) = \mathbf{E}_{i} \cdot \mathbf{q}_{\text{dense}}
$$

#### 3. Hybrid Reciprocal Rank Fusion (`mode="hybrid"`, `rrf_k=60`)

To eliminate scale incompatibility between unbounded BM25 scores and bounded cosine similarities:

1. Compute tie-broken sparse scores: $s_{\text{sparse\_rank}} = \text{BM25} + 10^{-4} \cdot s_{\text{tuned\_tfidf}}$.
2. Compute descending ranks ($1 =$ best, using stable `mergesort`): $r_{\text{sparse}}$ and $r_{\text{dense}}$.
3. Fuse via weighted Reciprocal Rank Fusion:

$$
\text{RRF}(q, d_i) = \frac{0.40}{60 + r_{\text{sparse}}(i)} + \frac{0.60}{60 + r_{\text{dense}}(i)}
$$

4. Compute human-readable bounded `similarity_score` (`display_scores`) for UI display and `low_similarity_warning` checks:

$$
s_{\text{display}}(q, d_i) = 0.35 \cdot s_{\text{tuned\_tfidf}}(i) + 0.65 \cdot \max\bigl(0.0,\; s_{\text{dense}}(i)\bigr)
$$

#### 4. Soft Top-2 Course Weighting & Exact-Match Filtering

- **Candidate Masking:**
  - If `course_weights` is provided (`soft_top2`), restricts candidates to rows whose `course_label` is in `course_weights.keys()` and scales ranking scores by a gentle prior multiplier:
    $$
    \text{score}_{\text{final}}(i) = \text{rank\_score}(i) \cdot \bigl(0.85 + 0.15 \cdot w_{\text{course}}(d_i)\bigr)
    $$
  - Else if `subject_filter` is provided (`hard_top1`), restricts candidates to `course_label == subject_filter`.
  - Else searches the entire 754-question bank.
- **Exact-Match Exclusion (`exclude_exact_match=True`, `exact_match_threshold=0.999`):** Skips any candidate where `raw_scores >= 0.999` or `tuned_scores >= 0.999`.

### Supported Retrieval Modes (`QuestionRetriever.search`)

| `mode` | Ranking Signal (`rank_scores`) | Displayed `similarity_score` | Requires Dense Index? |
| :--- | :--- | :--- | :---: |
| `"tfidf_raw"` | Baseline 15k TF-IDF cosine | Baseline TF-IDF cosine | No |
| `"tfidf_tuned"` | Tuned 3,270 TF-IDF cosine (with stopwords) | Tuned TF-IDF cosine | No |
| `"bm25"` | Okapi BM25 (`k1=1.5`, `b=0.75`) | Okapi BM25 score | No |
| `"dense"` | `max(0.0, dense_scores)` | E5-Small cosine similarity | Yes |
| `"hybrid"` *(default)* | Weighted RRF (`0.40` sparse + `0.60` dense, `k=60`) | `0.35 * tuned_tfidf + 0.65 * max(0, dense)` | Yes |

### Per-Hit Result Dictionary Schema

Each entry in `similar_questions` returned by `QuestionRetriever.search()` contains:
- `rank` (`int`): 1-based rank (`1..top_k`)
- `similarity_score` (`float`): Mode-specific rounded display score (4 decimals)
- `sparse_score` (`float`): `tuned_scores` if available (`tfidf_tuned` / `hybrid`), else `raw_scores` (4 decimals)
- `bm25_score` (`float | None`): BM25 score for `bm25` and `hybrid` modes (4 decimals)
- `dense_score` (`float | None`): E5-Small cosine score for `dense` and `hybrid` modes (4 decimals)
- `rrf_score` (`float | None`): RRF score for `hybrid` mode (6 decimals)
- `sample_id`, `dataset_source`, `subject`, `course_label`, `question`, `options` (`{"A", "B", "C", "D"}`), `answer`

---

## 8. End-to-End Inference Pipeline (`src/pipeline.py`)

`ExamQuestionPipeline` orchestrates classification, fallback routing, retrieval filtering, and similarity diagnostics.

### Initialization & Public Methods

- `__init__(..., device=None, load_dense=True)`: Loads `tfidf_vectorizer.joblib`, `svm_classifier.joblib`, `QuestionRetriever.from_artifacts(..., load_v2_indices=True, load_dense=load_dense)`, and `artifacts/indobert_model` (`AutoTokenizer` + `AutoModelForSequenceClassification`, set to `.eval()`). Auto-selects `"cuda"` if available, else `"cpu"`.
- `warmup()`: Runs one dummy query through `predict_svm()`, `predict_indobert()`, `retriever.warmup_dense()`, and `retriever.search(..., mode="tfidf_raw")` to eliminate cold-start timing skew.
- `predict_svm_proba(question_text)` / `predict_svm(question_text)`: Returns `(label, confidence, [proba_dict], latency_ms)`.
- `predict_indobert_proba(question_text)` / `predict_indobert(question_text)`: Tokenizes with `max_length=256, truncation=True`, runs `torch.no_grad()` + `softmax`, synchronizes CUDA if active, and resolves labels via model `config.id2label` (falling back to `src.config.ID2LABEL`).
- `predict_and_retrieve(question_text, top_k=3, threshold=0.65, retrieval_mode="hybrid", soft_filter_threshold=0.80)`:

### Routing & Warning Logic

1. **Classifier Cascade:**
   - Always runs `predict_svm_proba(question_text)`.
   - If `svm_conf >= threshold` (`0.65`): sets `model_used = "LinearSVM"`, `cls_latency_ms = svm_latency_ms`.
   - Else: calls `predict_indobert_proba(question_text)`, sets `model_used = "IndoBERT_Fallback"`, `cls_latency_ms = svm_latency_ms + bert_latency_ms`.
2. **Filter Mode Selection:**
   - Extracts `top2` sorted `(course, prob)` pairs from the winning model's `proba_dict`.
   - If `confidence >= soft_filter_threshold` (`0.80`) or `len(top2) < 2`: uses `filter_mode = "hard_top1"` (`subject_filter = predicted_label`).
   - Else: normalizes `course_weights = {c: p / max(1e-9, p1 + p2)}` and uses `filter_mode = "soft_top2"`.
3. **Low-Similarity Guard (`low_similarity_warning`):**
   - `True` if `similar_questions` is empty.
   - For `retrieval_mode in {"hybrid", "dense"}` (when `top1["dense_score"]` is present): `True` iff `top1["sparse_score"] < 0.12` **AND** `top1["dense_score"] < 0.80`.
   - For sparse-only modes (`tfidf_raw`, `tfidf_tuned`, `bm25`): `True` iff `top1["similarity_score"] < 0.12`.

### `predict_and_retrieve()` Output Schema

```json
{
  "predicted_course": "Algoritma, Struktur Data & Teori Komputasi",
  "confidence": 0.7649,
  "model_used": "LinearSVM",
  "retrieval_mode": "hybrid",
  "filter_mode": "soft_top2",
  "top2_courses": [
    {"course": "Algoritma, Struktur Data & Teori Komputasi", "probability": 0.7649},
    {"course": "Kecerdasan Buatan & Machine Learning", "probability": 0.1709}
  ],
  "low_similarity_warning": false,
  "classification_latency_ms": 3.746,
  "retrieval_latency_ms": 16.981,
  "similar_questions": [
    {
      "rank": 1,
      "similarity_score": 0.6765,
      "sparse_score": 0.2974,
      "bm25_score": 15.1943,
      "dense_score": 0.8806,
      "rrf_score": 0.015897,
      "sample_id": "high_school_computer_science/test/52",
      "dataset_source": "global_mmlu_id",
      "subject": "high_school_computer_science",
      "course_label": "Algoritma, Struktur Data & Teori Komputasi",
      "question": "...",
      "options": {"A": "...", "B": "...", "C": "...", "D": "..."},
      "answer": "A"
    }
  ]
}
```

---

## 9. Evaluation Methodology & Benchmark Results (`src/evaluate.py`)

All benchmark metrics below are recorded in [`artifacts/eval_report.json`](artifacts/eval_report.json) on the held-out **`test_eval.parquet` (`N = 189`)** set using Colab GPU (`CUDA=True`).

### 9.1 Classification Benchmark & Threshold Sweep

| Model / Strategy | Macro F1 | Accuracy | Weighted F1 | Avg Latency (ms) | Fallback Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `LinearSVM (Calibrated)` | `0.9329` | `0.9418` | `0.9413` | `3.869` | `0.00%` |
| `IndoBERT (Fine-Tuned)` | `0.9239` | `0.9312` | `0.9311` | `9.802` | `100.00%` |
| `Hybrid (threshold=0.55)` | **`0.9544`** | **`0.9577`** | **`0.9576`** | `4.593` | `7.41%` |
| `Hybrid (threshold=0.65)` *(default)* | `0.9358` | `0.9418` | `0.9414` | `5.563` | `17.46%` |
| `Hybrid (threshold=0.75)` | `0.9285` | `0.9365` | `0.9358` | `6.075` | `22.75%` |

- **SVM Confidence Distribution on Test Set:** `min = 0.3916`, `p25 = 0.7972`, `median = 0.8963`, `p75 = 0.9551`, `max = 0.9917`.
- **Per-Source Breakdown for `Hybrid (threshold=0.65)`:**
  - `global_mmlu_id` (`N = 163`, all 5 classes): Accuracy = `0.9509`, Macro F1 = `0.9458`.
  - `mmlu_prox_id` (`N = 26`, only 2 true classes present): Accuracy = `0.8846`, Macro F1 = `0.6151` *(note: macro-F1 averages over any out-of-subset class predicted with 0 true support)*.

### 9.2 Per-Class Classification Reports (`N = 189`)

| Course (`support`) | LinearSVM (P / R / F1) | IndoBERT (P / R / F1) | Hybrid `t=0.65` (P / R / F1) |
| :--- | :---: | :---: | :---: |
| `Algoritma, Struktur Data & Teori Komputasi` (`54`) | `0.8689 / 0.9815 / 0.9217` | `0.9123 / 0.9630 / 0.9369` | `0.8983 / 0.9815 / 0.9381` |
| `Keamanan Siber & Jaringan` (`21`) | `0.9412 / 0.7619 / 0.8421` | `1.0000 / 0.8571 / 0.9231` | `1.0000 / 0.8095 / 0.8947` |
| `Kecerdasan Buatan & Machine Learning` (`23`) | `1.0000 / 0.9130 / 0.9545` | `0.8696 / 0.8696 / 0.8696` | `0.9545 / 0.9130 / 0.9333` |
| `Matematika Diskrit & Logika` (`47`) | `0.9574 / 0.9574 / 0.9574` | `0.9375 / 0.9574 / 0.9474` | `0.9375 / 0.9574 / 0.9474` |
| `Sistem Digital & Arsitektur Komputer` (`44`) | `1.0000 / 0.9773 / 0.9885` | `0.9535 / 0.9318 / 0.9425` | `0.9767 / 0.9545 / 0.9655` |

- **Primary Error Mode:** Confusion between `Keamanan Siber & Jaringan` (actual) and `Algoritma, Struktur Data & Teori Komputasi` (predicted): `5` errors in LinearSVM, reduced to `3` in Hybrid (`t=0.65`) and `2` in IndoBERT.

### 9.3 Retrieval Ablation Study (End-to-End with `Hybrid t=0.65` Classifier)

Sub-subject consistency measures the fraction of Top-K retrieved hits sharing the exact fine-grained `subject` (e.g., `abstract_algebra` vs `formal_logic` within `Matematika Diskrit & Logika`, or `college_computer_science` vs `high_school_computer_science` within `Algoritma`).

| Retrieval Strategy | Course Hit@3 | Sub-Subj C@3 | Sub-Subj C@5 | MatDisk C@3 | MatDisk C@5 | Algo C@3 | Avg Lat (ms) | P95 Lat (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TF-IDF Baseline (Hard)` | `0.9418` | `0.8536` | `0.8402` | `0.9433` | `0.9404` | `0.7346` | `2.007` | `2.261` |
| `TF-IDF Tuned + Stopword (Hard)` | `0.9418` | `0.8501` | `0.8339` | `0.9433` | `0.9404` | `0.7222` | `3.407` | `3.806` |
| `Okapi BM25 CSR (Hard)` | `0.9418` | `0.8430` | `0.8169` | `0.9433` | `0.9447` | `0.7037` | `2.431` | `2.753` |
| `Dense E5-small (Hard)` | `0.9418` | `0.8413` | `0.8201` | `0.9504` | `0.9362` | `0.7099` | `14.848` | `16.461` |
| `Hybrid BM25+E5 RRF (Hard)` | `0.9418` | **`0.8642`** | **`0.8370`** | `0.9574` | `0.9574` | **`0.7469`** | `16.491` | `17.789` |
| `Hybrid BM25+E5 RRF (Soft Top-2)` | `0.9400` | `0.8624` | `0.8339` | **`0.9716`** | **`0.9702`** | `0.7346` | `16.483` | `17.692` |

- **Oracle Upper Bound (True Course Filter):**
  - `tfidf_raw`: Sub-Subject C@3 = `0.9083`, C@5 = `0.8899`
  - `hybrid`: Sub-Subject C@3 = `0.9206`, C@5 = `0.8931`
- **Generated Visualizations:** [`artifacts/confusion_matrices.png`](artifacts/confusion_matrices.png) and [`artifacts/retrieval_comparison.png`](artifacts/retrieval_comparison.png).

### 9.4 Paraphrase Stress Test (`tfidf_raw` vs `hybrid` + Soft Top-2)

| Stress Query | Expected Course | `tfidf_raw` Rank-1 Sim & Hit | `hybrid` Rank-1 Sim (`dense`) & Hit |
| :--- | :--- | :--- | :--- |
| *Parafrase Binary Search vs Quicksort* | Algoritma, Struktur Data & Teori Komputasi | `0.2354` (`high_school_computer_science/test/48`) | `0.7122` (`0.8864`, `high_school_computer_science/test/48`) |
| *Parafrase MITM / Peladen Web* | Keamanan Siber & Jaringan | `0.1812` (`computer_security/test/45`) | `0.6172` (`0.8658`, `computer_security/test/44`) |
| *Parafrase Overfitting Jaringan Saraf* | Kecerdasan Buatan & Machine Learning | `0.1998` (`machine_learning/test/11`) | `0.6451` (`0.8696`, `machine_learning/test/11`, `soft_top2`) |
| *Parafrase Kontraposisi Logika* | Matematika Diskrit & Logika | `0.2856` (`formal_logic/dev/3`) | `0.5931` (`0.8349`, `formal_logic/test/56`) |

### 9.5 Qualitative End-to-End Demo Results (5/5 Correct)

| Demo Title | Predicted Course | Confidence | Model & Filter | Cls / Ret Latency (ms) | Rank-1 `similarity_score` (`dense`) |
| :--- | :--- | ---: | :--- | :---: | :---: |
| *Kompleksitas Waktu & Struktur Data (Dijkstra)* | Algoritma, Struktur Data & Teori Komputasi | `0.7649` | `LinearSVM` / `soft_top2` | `3.746` / `16.981` | `0.6765` (`0.8806`) |
| *Kriptografi & Keamanan Jaringan (TLS / MITM)* | Keamanan Siber & Jaringan | `0.9210` | `LinearSVM` / `hard_top1` | `3.871` / `17.083` | `0.6410` (`0.8927`) |
| *Regularisasi & Evaluasi Model ML* | Kecerdasan Buatan & Machine Learning | `0.9153` | `LinearSVM` / `hard_top1` | `3.831` / `16.013` | `0.6725` (`0.8990`) |
| *Logika Predikat & Teori Grup* | Matematika Diskrit & Logika | `0.6529` | `LinearSVM` / `soft_top2` | `3.891` / `17.321` | `0.6989` (`0.9001`) |
| *Rangkaian Logika Sekuensial (Flip-Flop JK)* | Sistem Digital & Arsitektur Komputer | `0.8281` | `LinearSVM` / `hard_top1` | `3.929` / `17.588` | `0.7256` (`0.8679`) |

---

## 10. Orchestration, Notebook & Streamlit Inference Demo

### 10.1 Full Pipeline Orchestrator (`run_all.py`)

`run_all.py` logs PyTorch / CUDA availability and executes the five pipeline stages sequentially:
1. `run_data_prep()` (`src/data_prep.py`)
2. `run_train_svm()` (`src/train_svm.py`)
3. `run_build_retrieval_index()` (`src/build_retrieval_index.py`)
4. `run_train_indobert()` (`src/train_indobert.py`)
5. `run_evaluation()` (`src/evaluate.py`)

Each stage also exposes a standalone `if __name__ == "__main__"` entry point so stages can be re-run individually.

### 10.2 Google Colab Notebook (`UAS_ML.ipynb`)

`UAS_ML.ipynb` contains **14 cells** (7 Markdown headers + 7 Code cells) mirroring the 5 stages (`Tahap 1`, `Tahap 2`, `Tahap 2b`, `Tahap 3`, `Tahap 4`, `Tahap 5`) with inline display of distribution DataFrames, training summaries, confusion matrix / retrieval ablation charts, paraphrase stress tests, and qualitative demo outputs.

### 10.3 Streamlit Inference Demo (`app.py`)

`app.py` provides an interactive Indonesian web interface over `ExamQuestionPipeline`:

- **Caching & Resilience (`load_pipeline`):** Decorated with `@st.cache_resource`. Calls `_validate_required_artifacts()` first; if `load_dense=True` fails (e.g., offline environment unable to download `intfloat/multilingual-e5-small`), automatically retries `ExamQuestionPipeline(load_dense=False)` and returns a warning banner so sparse modes (`bm25`, `tfidf_tuned`, `tfidf_raw`) remain operational. Calls `pipeline.warmup()` on load.
- **Sidebar Controls:**
  - `Aktifkan Dense Embedding (E5-Small)` checkbox (default `True`)
  - `Mode Retrieval` selectbox (`["hybrid", "bm25", "tfidf_tuned", "dense", "tfidf_raw"]` when dense is active; sparse-only subset otherwise)
  - `Top-K Soal Serupa` slider (`1`–`10`, default `3`)
  - `Threshold Fallback IndoBERT` slider (`0.30`–`0.95`, default `0.65`, step `0.05`)
  - `Threshold Soft Top-2 Filter` slider (`0.50`–`0.99`, default `0.80`, step `0.05`)
  - Device readout (`pipeline.device`) and target course list (`COURSE_LABELS`)
- **Input & Presets:**
  - `DEMO_EXAMPLES`: 7 built-in presets (5 full multiple-choice examples across all 5 courses + 2 short paraphrase queries) loaded via `_load_selected_example` callback into `st.session_state["question_input"]` (clearing `opt_a`..`opt_d`).
  - `compose_query_text(question, opt_a, opt_b, opt_c, opt_d)`: appends non-empty `A.`–`D.` options to the question stem in `build_full_text` format.
- **Results Rendering:**
  - `_render_classification_result()`: Predicted course card, 4 KPI metrics (`Confidence`, `Model Digunakan`, `Filter Retrieval`, `Total Latensi`), latency split caption, and Top-2 probability progress bars.
  - `_render_similar_questions()`: Low-similarity warning banner (if triggered) and Top-K question cards displaying rank, course, subject, dataset source, similarity score, markdown question stem, options `A`–`D`, and an expandable `Lihat Kunci Jawaban dan Detail Skor` panel (`answer`, `sample_id`, `sparse`, `bm25`, `dense`, `rrf`).
- **Verified Local CPU Performance (`AppTest`):** End-to-end execution of the Dijkstra preset on Windows CPU (`torch 2.15.0+cpu`) produced `76.5%` confidence (`Linear SVM`, `Soft Top-2`) in `133.6 ms` total latency with 3 similar question cards rendered.

---

## 11. Environment, Dependencies & Operational Runbook

### Dependencies (`requirements.txt` & Verified `.venv` Versions)

`requirements.txt` declares:
`datasets`, `transformers`, `accelerate`, `sentence-transformers`, `scikit-learn`, `scipy`, `joblib`, `pandas`, `pyarrow`, `torch`, `matplotlib`, `seaborn`, `streamlit`.

Verified working local environment (Windows 11, CPU):
- **Python:** `3.12.16`
- **Core Packages:** `torch 2.15.0+cpu`, `transformers 5.26.0`, `sentence-transformers 6.3.0`, `scikit-learn 1.6.1`, `streamlit 1.68.0`, `scipy 1.18.1`, `pandas`, `pyarrow`, `joblib`, `seaborn 0.13.2`, `matplotlib`

### Setup & Launch Commands (Windows PowerShell)

```powershell
# 1. Create a Python 3.12 virtual environment and install dependencies
uv venv --python 3.12 --seed
uv pip install --python .\.venv\Scripts\python.exe --link-mode copy -r requirements.txt "scikit-learn==1.6.1"

# 2. Launch the Streamlit inference demo (opens http://localhost:8501)
.\.venv\Scripts\streamlit.exe run app.py

# 3. (Optional) Re-run the full training, indexing, and evaluation pipeline
.\.venv\Scripts\python.exe run_all.py

# 4. (Optional) Run individual pipeline stages
.\.venv\Scripts\python.exe -m src.data_prep
.\.venv\Scripts\python.exe -m src.train_svm
.\.venv\Scripts\python.exe -m src.build_retrieval_index
.\.venv\Scripts\python.exe -m src.train_indobert
.\.venv\Scripts\python.exe -m src.evaluate
```

### Troubleshooting

1. **`scikit-learn` Unpickling / Version Mismatch:** `artifacts/svm_classifier.joblib` was serialized with `scikit-learn 1.6.1`. Pin `"scikit-learn==1.6.1"` when installing to prevent `InconsistentVersionWarning` or estimator attribute incompatibilities.
2. **Missing `artifacts/indobert_model/*` After Fresh Clone:** Because `artifacts/indobert_model/*` is gitignored (~497.8 MB), run `python -m src.train_indobert` (or `python run_all.py`) to regenerate the fine-tuned IndoBERT directory before starting `app.py`.
3. **First-Run Download of `intfloat/multilingual-e5-small`:** On first execution without a local HuggingFace cache (`~/.cache/huggingface/hub`), `ExamQuestionPipeline(load_dense=True)` downloads `intfloat/multilingual-e5-small`. In `app.py`, if the download fails offline, the app automatically degrades to sparse-only retrieval (`bm25`, `tfidf_tuned`, `tfidf_raw`).
4. **Windows Symlink & File-Lock Issues:**
   - HuggingFace hub may warn that Windows symlinks are disabled unless Developer Mode is enabled; set `$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"` if desired.
   - If `uv pip install` hits `os error 5` (Access denied) while unpacking large wheels like `torch`, use `--link-mode copy` and `$env:UV_CONCURRENT_INSTALLS = "1"`.

---

## 12. Known Limitations & Future Work

- **Default Fallback Threshold Suboptimality:** On the `189`-sample test set, `threshold=0.55` achieved higher Macro F1 (`0.9544`) and Accuracy (`0.9577`) with lower fallback rate (`7.41%`) and lower average latency (`4.593 ms`) than the configured default `DEFAULT_THRESHOLD = 0.65` (`0.9358` Macro F1, `17.46%` fallback, `5.563 ms`). Threshold tuning on a dedicated calibration split could replace the fixed `0.65` default.
- **Cybersecurity vs. CS Overlap:** `Keamanan Siber & Jaringan` has the lowest LinearSVM recall (`0.7619`, with 5 of 21 samples misclassified as `Algoritma, Struktur Data & Teori Komputasi`), largely due to overlapping networking/protocol/systems terminology and smaller training support (`84` samples).
- **Corpus Scale & OOD Coverage:** The reference bank currently holds `754` questions (`943` total) across 5 courses. Questions outside these 5 CS domains rely on `low_similarity_warning` rather than an explicit out-of-distribution rejection class. While exact in-memory CSR + `float32` scanning takes only ~`16.5 ms` (GPU) / ~`133.6 ms` total (CPU) at `N=754`, scaling to tens of thousands of questions would benefit from approximate nearest-neighbor indexing (e.g., FAISS HNSW) for the dense leg.
- **Probability Payload Granularity:** `ExamQuestionPipeline.predict_and_retrieve()` currently returns only `top2_courses` rather than the full 5-class probability vector; exposing all 5 probabilities would allow richer confidence visualization in `app.py`.
