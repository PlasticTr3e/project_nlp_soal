# Technical Documentation — Indonesian Exam Question Classification & Similar-Question Retrieval (`project_nlp_soal`)

> **Version:** V2 (Multi-Source Dataset + Hybrid Multi-Signal In-Memory Retrieval + Streamlit Inference Demo)  
> **Domain:** Bahasa Indonesia Computer Science / Informatics Multiple-Choice Exam Questions  
> **Entry Points:** [`run_all.py`](run_all.py) (training & evaluation), [`app.py`](app.py) (Streamlit demo), [`UAS_ML.ipynb`](UAS_ML.ipynb) (Colab notebook), [`src/pipeline.py`](src/pipeline.py) (`ExamQuestionPipeline`)

---

## Table of Contents

1. [Executive Summary, System Architecture & Decision Register](#1-executive-summary-system-architecture--decision-register)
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

## 1. Executive Summary, System Architecture & Decision Register

`project_nlp_soal` is an end-to-end Indonesian Natural Language Processing (NLP) system that accepts an exam question (optionally accompanied by multiple-choice options `A`–`D`) and produces **two synchronized outputs** in a single inference pass:

1. **Course Classification (5-Class):** Predicts which Computer Science / Informatics course scope the question belongs to using a **Calibrated Linear SVM** over sparse TF-IDF n-grams as the primary fast classifier, backed by a confidence-gated **fine-tuned IndoBERT** (`indobenchmark/indobert-base-p1`) fallback when SVM confidence falls below `0.65`.
2. **In-Memory Top-K Similar-Question Retrieval:** Retrieves the `K` most similar reference questions directly from RAM—without any external vector database—by fusing **Okapi BM25 + Tuned TF-IDF** (using a logic-preserving Indonesian exam stopword list) and **Multilingual Dense Embeddings** (`intfloat/multilingual-e5-small`) via **Reciprocal Rank Fusion (RRF)**, guided by **Soft Top-2 Course Filtering** (`confidence < 0.80`) and guarded by a **`low_similarity_warning`** detector.

### Problem Statement & Motivation (Why This Project Was Created)

1. **Real-World Academic Pain Points (Exam-Bank Curation & Student Self-Study):**
   - **For Lecturers & Exam-Bank Maintainers:** University Informatics / Computer Science question banks accumulate across semesters without consistent course tags. Manually categorizing new or legacy questions—and checking whether a newly drafted question overlaps with existing bank items—is slow and error-prone, especially for interdisciplinary topics (e.g., cryptographic protocols vs. graph/complexity algorithms, or Boolean logic vs. digital circuits).
   - **For Students:** When practicing from mixed, unlabeled past-exam collections or paraphrased study notes, students need two answers at once: *which course topic* a problem belongs to and *which solved reference questions* in the bank test the same underlying concept.
2. **Why Naive Solutions Fall Short:**
   - **Pure keyword search (raw TF-IDF)** breaks down under Indonesian paraphrasing and Indonesian–English code-switching (e.g., searching *"pencarian biner"* vs. *"binary search"*, or *"peladen web"* vs. *"server"*), and gets misled by generic Indonesian exam boilerplate (*"manakah pernyataan berikut yang benar"*).
   - **Always-on large Transformers + external Vector Databases** introduce unnecessary inference latency, GPU/RAM pressure, and infrastructure overhead for university-scale question banks intended to run cleanly on Google Colab or standard CPU laptops.
3. **Project Origin (`UAS_ML`) & V1-to-V2 Evolution:**
   - Created as an end-to-end **Machine Learning Final Project (`UAS_ML`)** to bridge classical sparse NLP (`TF-IDF`, calibrated `LinearSVC`, `Okapi BM25`) and neural NLP (`IndoBERT`, `intfloat/multilingual-e5-small`) inside a single measurable, resource-conscious Indonesian pipeline.
   - **Why V2 Was Built Over V1:** A minimal single-source TF-IDF prototype suffers from narrow corpus coverage, vocabulary mismatch on paraphrased queries, and `0%` retrieval recall whenever a hard Top-1 course filter misses a borderline question. V2 resolves these gaps by (a) merging `Global-MMLU` with deterministically normalized `MMLU-ProX` STEMEZ (`943` deduplicated questions), and (b) introducing logic-preserving stopwords, Hybrid BM25 + E5-Small RRF, Soft Top-2 course filtering, and `low_similarity_warning`.

### Design Principles & System-Level Rationale (Why)

- **Why Dual-Output (Classification + Retrieval) in One Pipeline?**  
  Running retrieval directly over an unfiltered bank mixes questions that share surface phrasing across unrelated subjects (e.g., *"manakah pernyataan yang benar"* or generic complexity/circuit questions). Predicting the course first shrinks the candidate pool by `~71%–89%` (e.g., from `754` to `84–216` items) while sharing the input representation and in-memory state, cutting cross-domain false positives and keeping retrieval latency low.
- **Why Fast-Path (Linear SVM) + Slow-Path (IndoBERT Fallback) Instead of SVM-Only or IndoBERT-Only?**  
  - *SVM-only* is ultra-fast (`3.869 ms` on GPU test run) and strong on technical keywords (`0.9329` Macro F1), but misses semantic nuances in cross-disciplinary questions (e.g., `Keamanan Siber & Jaringan` recall drops to `0.7619`).  
  - *IndoBERT-only* does not dominate on a `754`-sample corpus (`0.9239` Macro F1 vs `0.9329` for SVM) while incurring `2.53x` higher GPU latency (`9.802 ms` vs `3.869 ms`) and substantially higher CPU latency.  
  - *Hybrid cascading* combines their complementary error profiles: `82.54%` of queries (`threshold=0.65`) or `92.59%` (`threshold=0.55`) stay on the fast SVM path, while ambiguous cases escalate to IndoBERT, raising Macro F1 to `0.9358` (`t=0.65`) and `0.9544` (`t=0.55`).
- **Why In-Memory CSR + NumPy Arrays Instead of a Vector Database (FAISS / Qdrant / Chroma / Milvus)?**  
  With `754` reference questions, the entire hybrid index (Tuned TF-IDF CSR + BM25 CSR + `float32` E5-Small dense matrix) occupies only **`1,539.08 KB` (~`1.50 MB`) of RAM**. Exact in-memory dot products and CSR matrix slicing run in `~16.5 ms` (GPU) with `100%` exact recall (zero approximate nearest-neighbor loss), zero external daemon/container overhead, and zero friction across Google Colab and local Windows environments.

### Architectural Decision Register (ADR)

| ADR ID | Decision | Core Rationale (Why) | Rejected Alternative(s) | Details |
| :--- | :--- | :--- | :--- | :--- |
| **ADR-01** | Dual-output sequential cascade (Classify -> Retrieve) | Narrows retrieval search space to predicted course scope, eliminating cross-domain noise | Unfiltered global retrieval; independent dual models | [§1](#1-executive-summary-system-architecture--decision-register), [§8](#8-end-to-end-inference-pipeline-srcpipelinepy) |
| **ADR-02** | Calibrated Linear SVM fast path + IndoBERT fallback | Captures keyword precision at `3.87 ms` while escalating ambiguous queries (`< 0.65`) to contextual Transformer | SVM-only (low CyberSec recall); IndoBERT-only (slower, lower F1 `0.9239`) | [§1](#1-executive-summary-system-architecture--decision-register), [§6](#6-classification-models--training-pipelines) |
| **ADR-03** | In-memory `scipy.sparse.csr_matrix` + `float32` NumPy | Total hybrid index is `1.50 MB` RAM; exact search takes `~16.5 ms` with zero ANN approximation or DB ops | External Vector DB (FAISS, Qdrant, Chroma) | [§1](#1-executive-summary-system-architecture--decision-register), [§7](#7-in-memory-retrieval-index--engine-srcbuild_retrieval_indexpy--srcretrieverpy) |
| **ADR-04** | Gitignore `artifacts/indobert_model/*` only | `model.safetensors` is `~497.8 MB` (above GitHub's 100 MB limit); all other artifacts total `< 6 MB` | Tracking IndoBERT weights without LFS; ignoring all artifacts | [§2](#2-repository-structure--artifact-inventory) |
| **ADR-05** | Map 9 source subjects into 5 CS courses (`RANDOM_STATE=42`) | Prevents extreme data scarcity on small subsets (e.g., 60-item STEMEZ) while keeping fine-grained `subject` for retrieval eval | 9-class classifier (too sparse); uncentralized per-script config | [§3](#3-configuration--course-taxonomy-srcconfigpy) |
| **ADR-06** | Multi-source (`Global-MMLU id` + `MMLU-ProX id` STEMEZ) | Expands small ~105-item CS subjects and tests cross-source generalization (`global_mmlu_id` vs `mmlu_prox_id`) | Single-source `Global-MMLU` only | [§4](#4-data-preparation--corpus-specification-srcdata_preppy) |
| **ADR-07** | Deterministic 10-to-4 option normalization on `MMLU-ProX` | Prevents format leakage (MMLU-ProX only exists in 2 courses; 10 options `E–J` would leak the label) | Keeping 10 options in MMLU-ProX; random unseeded sampling | [§4](#4-data-preparation--corpus-specification-srcdata_preppy) |
| **ADR-08** | Concatenate `question + A–D` into `full_text` + dedup + `subject`-stratified 80/20 split | Domain terms often reside inside options; dedup removes 2 cross-source leaks; `subject` stratification preserves all 9 sub-topics | Question stem only; `course_label`-only split | [§4](#4-data-preparation--corpus-specification-srcdata_preppy) |
| **ADR-09** | Separate Classifier TF-IDF (`15k`, `min_df=1`) from Retrieval TF-IDF/BM25 (`3,270`, `min_df=2`, `max_df=0.85`) | Supervised SVM weights rare jargon safely; unsupervised retrieval needs exam boilerplate removed (`-78%` vocab, `-54%` RAM) | Sharing a single raw TF-IDF matrix for both tasks | [§5](#5-feature-engineering--vectorization-srcfeaturespy) |
| **ADR-10** | Custom 74-term `INDONESIAN_EXAM_STOPWORDS` keeping logic words | Generic stopword lists strip `jika`, `tidak`, `bukan`, `semua`, `atau`, `dan`, breaking logic/discrete math polarity | Standard Sastrawi/NLTK Indonesian stopword lists; no stopwords | [§5](#5-feature-engineering--vectorization-srcfeaturespy) |
| **ADR-11** | `LinearSVC(class_weight="balanced")` + 5-fold Platt sigmoid calibration | High-dim sparse text (`99.67%` sparse) is linearly separable; sigmoid calibration resists overfitting on 84–216 class counts | RBF SVM; uncalibrated `decision_function`; isotonic calibration | [§6](#6-classification-models--training-pipelines) |
| **ADR-12** | Fine-tune `indobenchmark/indobert-base-p1` on `85/15` split (`macro_f1` checkpointing) | Native Indonesian 4B-word pretraining; keeps `test_eval` unseen; `macro_f1` prevents majority bias | Multilingual mBERT; checkpointing on accuracy | [§6](#6-classification-models--training-pipelines) |
| **ADR-13** | Hybrid Okapi BM25 + `intfloat/multilingual-e5-small` fused via RRF (`k=60`, `0.40/0.60`) | Sparse catches exact symbols (`O(n log n)`, `NAND`); dense catches paraphrases (`0.83–0.90`); RRF avoids raw score scale mismatch | Sparse-only; dense-only; naive raw score addition | [§7](#7-in-memory-retrieval-index--engine-srcbuild_retrieval_indexpy--srcretrieverpy) |
| **ADR-14** | Soft Top-2 Course Filter (`conf < 0.80`) with `0.85 + 0.15 * w` prior | Prevents `0%` retrieval recall on borderline classifier errors without flooding results with all 5 courses (MatDisk C@3 reaches `0.9716`) | Always Hard Top-1; always unfiltered global search | [§8](#8-end-to-end-inference-pipeline-srcpipelinepy) |
| **ADR-15** | Conjunctive `low_similarity_warning` (`sparse < 0.12` AND `dense < 0.80`) | Valid paraphrases have low sparse overlap but high E5 cosine (`> 0.83`); jargon queries have high sparse; requires both low to warn | Single-signal threshold; lower dense threshold (`0.5` fails due to E5 anisotropy) | [§8](#8-end-to-end-inference-pipeline-srcpipelinepy) |
| **ADR-16** | Streamlit demo (`@st.cache_resource` + sparse fallback + Python 3.12 + `sklearn 1.6.1`) | Fast UI with native LaTeX rendering, single model load, offline resilience, prebuilt Windows wheels, and exact pickle match | Flask/FastAPI + separate frontend; Python 3.15; unpinned sklearn | [§10](#10-orchestration-notebook--streamlit-inference-demo), [§11](#11-environment-dependencies--operational-runbook) |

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

### Design Rationale (Why)

- **Why Separate `src/` Modules Instead of Keeping All Code Inside `UAS_ML.ipynb`?**  
  Modularizing into single-responsibility Python modules (`data_prep`, `features`, `train_svm`, `build_retrieval_index`, `train_indobert`, `retriever`, `pipeline`, `evaluate`) allows the exact same tested code to be driven from Colab (`UAS_ML.ipynb`), CLI batch execution (`run_all.py`), individual stage scripts (`python -m src.<module>`), and the live Streamlit UI (`app.py`) without code duplication or notebook-to-production drift.
- **Why Exclude `artifacts/indobert_model/*` in `.gitignore` While Keeping Other Artifacts Tracked?**  
  `artifacts/indobert_model/model.safetensors` alone is `486,137.01 KB` (~`497.8 MB`), which exceeds GitHub's 100 MB file-size limit without Git LFS. By contrast, all 14 remaining model, index, dataset, and evaluation artifacts combined total `< 6 MB`, making it practical to track them in Git for immediate inspection, SVM/retrieval inference, and reproducible evaluation reports while regenerating IndoBERT locally or on Colab when needed.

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

### Design Rationale (Why)

- **Why Centralize All Paths, Thresholds, and Taxonomies in `src/config.py`?**  
  Every training, indexing, evaluation, and serving module (`data_prep.py`, `train_svm.py`, `build_retrieval_index.py`, `train_indobert.py`, `retriever.py`, `pipeline.py`, `evaluate.py`, `app.py`) imports the exact same `Path` constants and thresholds. Using `Path(__file__).resolve().parents[1]` eliminates hardcoded `/content/...` Colab paths in runtime code so the exact same repository runs identically on Colab Linux and local Windows.
- **Why Map 9 Source Subjects into 5 Coarse CS Courses Instead of Training a 9-Class Classifier?**  
  Several original sub-domains are either closely overlapping levels of the same curriculum subject (e.g., `high_school_computer_science`, `college_computer_science`, `stemez-ComputerScience` -> *Algoritma, Struktur Data & Teori Komputasi*; `abstract_algebra` + `formal_logic` -> *Matematika Diskrit & Logika*) or too small to support reliable 9-way stratified splits and neural fine-tuning (e.g., `stemez-ComputerScience` has only `60` total questions and `stemez-ElectricCircuits` has `67`). Consolidating to 5 curriculum courses gives `105`–`270` samples per class while preserving the original `subject` column in Parquet metadata for fine-grained `Sub-Subject Consistency@K` retrieval evaluation.
- **Why Derive `COURSE_LABELS` via `sorted(set(...))` and Persist `label_mapping.json`?**  
  Sorting guarantees deterministic `label_id` (`0`–`4`) across Python invocations regardless of dictionary insertion order, and writing `artifacts/label_mapping.json` + storing `id2label` inside IndoBERT's `config.json` prevents label-index mismatch during inference.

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
   - **Deterministic 10-to-4 Option Normalization:** Extracts the gold option `raw_opts[answer_index]` and all valid non-empty distractors (requiring at least 3), seeds `rng = random.Random(RANDOM_STATE + qid)` where `qid = int(row["question_id"])`, samples 3 distractors, shuffles them with the gold option into `option_a`–`option_d`, updates `answer` (`"A"`–`"D"`), and sets `sample_id = f"mmlu_prox/{src_name}/{qid}"` and `dataset_source = "mmlu_prox_id"`.
3. **Unified Text Representation (`build_full_text()`):**
   $$
   \texttt{full\_text} = \texttt{"\{question\} A. \{option\_a\} B. \{option\_b\} C. \{option\_c\} D. \{option\_d\}"}
   $$
4. **Cross-Source Deduplication:**
   - Normalizes question stems via `question.astype(str).str.strip().str.lower()` and drops duplicates (`keep="first"`).
   - Across the 945 raw combined rows (818 Global-MMLU + 127 MMLU-ProX), **2 cross-source duplicates were removed**, yielding **943 unique questions** (note: `PROJECT.md` references the pre-dedup raw count of 945; actual stored splits total 943).
5. **Stratified Train/Test Split:**
   - Uses `train_test_split(..., test_size=0.20, random_state=42, stratify=combined_df["subject"])`.
   - Outputs `artifacts/train_ref.parquet` (**754 rows**, `80%`) and `artifacts/test_eval.parquet` (**189 rows**, `20%`), plus `artifacts/label_mapping.json`.

### Design Rationale (Why)

- **Why Combine `Global-MMLU` (`test` + `dev`) with `MMLU-ProX` (`stemez-*`)?**  
  In `Global-MMLU`, each individual CS subject only contains ~`105–150` Indonesian questions across `test` and `dev`. Merging `high_school_computer_science` (`105`) with `college_computer_science` (`105`) and adding `MMLU-ProX` STEMEZ (`127` non-MMLU university-level questions) raises total corpus size to `943` unique questions and enables out-of-source generalization analysis (`global_mmlu_id` vs `mmlu_prox_id`) in `evaluate.py`.
- **Why Deterministically Normalize MMLU-ProX from 10 Options to 4 (`A`–`D`) Using `RANDOM_STATE + qid`?**  
  `MMLU-ProX` exists **only** in 2 of the 5 target courses (`Algoritma` and `Sistem Digital`), and natively uses up to 10 options (`A`–`J`). Without normalization, classifiers and dense embeddings would experience **format leakage**: any question containing `"E."`–`"J."` could be shortcut-classified into those two courses purely from option count/labels rather than subject matter. Seeding per row via `RANDOM_STATE + qid` guarantees identical 4-option normalization regardless of dataframe row order.
- **Why Build `full_text` from Question + Options `A`–`D` Rather Than the Question Stem Alone?**  
  Exam question stems are frequently short or context-starved (e.g., *"Manakah yang terkecil secara asimtotik?"* or *"Salah satu dari berikut ini adalah fungsi utama osilator"*), while the domain-identifying technical vocabulary (`O(1)`, `O(log n)`, `NOR, NAND`, `Regularisasi L1 (Lasso)`, `Wireshark`) resides in the answer choices. Including options `A`–`D` supplies critical lexical and semantic signal for both classification and retrieval.
- **Why Deduplicate Before Splitting, and Stratify by `subject` Rather Than `course_label`?**  
  Deduplicating on `question.strip().lower()` prior to splitting prevents identical questions from appearing in both `train_ref` and `test_eval` (eliminating `2` cross-source duplicates). Stratifying by the 9 fine-grained `subject` values ensures every sub-topic and both dataset sources maintain exact `80/20` proportions across splits.
- **Why Reuse `train_ref` (80%) as Both Model Training Data and Retrieval Bank?**  
  Keeping `test_eval` (20%) strictly out of both training and the retrieval reference bank ensures zero leakage during end-to-end classification + retrieval benchmarking.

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

Contains **74 sorted terms** covering Indonesian function words and generic multiple-choice exam phrasing (`"apakah"`, `"berikut"`, `"manakah"`, `"opsi"`, `"pernyataan"`, `"pertimbangkan"`, `"pilihan"`, `"tentukan"`, `"jawaban"`, `"diberikan"`, etc.), while explicitly preserving logical, quantifier, and negation operators: `jika`, `maka`, `tidak`, `bukan`, `semua`, `setiap`, `atau`, `dan`, `benar`, `salah`, `hanya`.

### Design Rationale (Why)

- **Why Maintain Separate Vectorizers for Classification (`15,000`, `min_df=1`, no stopwords) vs. Retrieval (`3,270`, `min_df=2`, `max_df=0.85`, custom stopwords)?**  
  - *Supervised classification* (`LinearSVC`) learns per-token weights: uninformative boilerplate gets near-zero weights automatically, whereas rare technical unigrams/bigrams (`min_df=1`) remain valuable discriminative cues.  
  - *Unsupervised lexical retrieval* (cosine TF-IDF / BM25) has no learned task weights: generic exam scaffolding (*"manakah dari pernyataan berikut yang benar"*) inflates false similarity across unrelated questions. Filtering boilerplate (`INDONESIAN_EXAM_STOPWORDS`), tokens appearing in `> 85%` of documents (`max_df=0.85`), and single-occurrence noise (`min_df=2`) shrinks the retrieval vocabulary by **`78.2%`** (`15,000` -> `3,270` terms) and cuts CSR RAM footprint by **`54.0%`** (`443.47 KB` -> `204.04 KB`).
- **Why Craft a Custom Logic-Safe `INDONESIAN_EXAM_STOPWORDS` Instead of Using Generic Indonesian Stopword Lists (e.g., Sastrawi / NLTK)?**  
  Standard Indonesian stopword lists strip logical connectives and negations (`jika`, `maka`, `tidak`, `bukan`, `semua`, `setiap`, `atau`, `dan`, `benar`, `salah`, `hanya`). In *Matematika Diskrit & Logika* (quantifiers, implications, truth tables) and *Sistem Digital* (Boolean logic gates), removing these terms destroys semantic polarity and collapses distinct questions together.
- **Why Use `ngram_range=(1, 2)`, `sublinear_tf=True`, and `strip_accents="unicode"`?**  
  Bigrams capture core compound technical phrases (*"binary heap"*, *"regresi linear"*, *"gerbang logika"*, *"lintasan terpendek"*); `sublinear_tf=True` ($1 + \ln(\text{tf})$) dampens repeated terms across 4 options; and `strip_accents="unicode"` normalizes diacritics from translated texts.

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

`run_train_svm()` fits `build_tfidf_vectorizer()` on all `754` `train_ref` `full_text` documents and trains `CalibratedClassifierCV(estimator=LinearSVC(class_weight="balanced", random_state=42), cv=5, method="sigmoid")`.

- **Training Summary:**
  - Sparse matrix shape: `(754, 15000)` (`nnz = 37,591`, sparsity = `99.6676%`).
  - Compressed `.npz` disk size: `236.01 KB`; CSR RAM footprint: `443.47 KB`.
  - **Leakage-Free 5-Fold CV Macro F1 (`Pipeline`):** `0.8802 (+/- 0.0367)`.
  - Serialized model (`artifacts/svm_classifier.joblib`): `2,937.12 KB`, pickled under **`scikit-learn 1.6.1`**.

#### Design Rationale (Why — Linear SVM)

- **Why `LinearSVC(class_weight="balanced")` Over RBF SVM, Logistic Regression, or Multinomial Naive Bayes?**  
  In high-dimensional (`15,000` features), ultra-sparse (`99.67%` zeros) text classification with `754` samples, linear hyperplanes find maximum-margin boundaries without kernel overfitting or tuning overhead, while `class_weight="balanced"` counteracts the `2.57:1` class imbalance (`216` *Algoritma* vs `84` *Keamanan Siber*).
- **Why `CalibratedClassifierCV(cv=5, method="sigmoid")` (Platt Scaling) Instead of Raw Margins or Isotonic Calibration?**  
  Both the IndoBERT fallback gate (`threshold=0.65`) and Soft Top-2 filter gate (`soft_filter_threshold=0.80`) require well-calibrated `[0, 1]` probabilities comparable to IndoBERT's `softmax`. Raw `LinearSVC.decision_function` scores are unbounded margins, and non-parametric `method="isotonic"` overfits when minority classes have only `84`–`92` samples; 5-fold parametric Platt sigmoid calibration stays smooth and stable.
- **Why Run 5-Fold Cross-Validation Inside a Fresh `sklearn.pipeline.Pipeline`?**  
  Refitting `build_tfidf_vectorizer()` inside each CV fold avoids IDF vocabulary leakage from held-out validation folds, giving an honest `0.8802` internal CV estimate.

### 6.2 Fine-Tuned IndoBERT (`src/train_indobert.py`)

`run_train_indobert()` fine-tunes **`indobenchmark/indobert-base-p1`** (`BertForSequenceClassification`, 12 layers, 12 heads, `hidden_size=768`, `intermediate_size=3072`, `vocab_size=50000`, `max_position_embeddings=512`, 5 labels, saved with `transformers 5.24.0`).

- **Internal Train/Val Split:** Stratified `85% / 15%` split of `train_ref.parquet` on `label_id` (`random_state=42`) -> **640 training samples** and **114 internal validation samples**.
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

- **Colab GPU Training Metrics (`32.62 s` runtime):** `val_loss = 0.1309`, `val_accuracy = 0.9386`, `val_macro_f1 = 0.9342`, `val_weighted_f1 = 0.9373`.

#### Design Rationale (Why — IndoBERT)

- **Why Choose `indobenchmark/indobert-base-p1`?**  
  Pretrained specifically on the Indonesian Indo4B corpus, `indobert-base-p1` handles Indonesian morphological affixes (*di-*, *me-*, *ber-*, *-kan*) and academic phrasing better than multilingual mBERT at a compact base-encoder footprint (`32.62 s` fine-tuning time on Colab GPU).
- **Why Carve an Internal `85/15` Validation Split From `train_ref`?**  
  Using `test_eval.parquet` for checkpoint selection or early stopping would leak the test set. An internal stratified `85/15` split (`640` / `114`) keeps `test_eval` strictly blind.
- **Why Select Best Checkpoint on `macro_f1` + `EarlyStoppingCallback(patience=2)` + `max_length=256` + `fp16`?**  
  - `metric_for_best_model="macro_f1"` ensures minority classes (*Keamanan Siber*, *AI & ML*) weigh equally with larger classes during model selection.  
  - `EarlyStoppingCallback(patience=2)` + `weight_decay=0.01` prevents overfitting on `640` training rows.  
  - `max_length=256` covers typical MCQ length (`question + A–D`) while avoiding unnecessary quadratic self-attention cost at `512` tokens, and `DataCollatorWithPadding` avoids padding short sequences unnecessarily.  
  - `fp16=torch.cuda.is_available()` halves GPU training memory/time while staying safe on CPU inference; deleting `INDOBERT_CHECKPOINT_DIR` after saving the final model avoids storing redundant ~500 MB epoch checkpoints.

---

## 7. In-Memory Retrieval Index & Engine (`src/build_retrieval_index.py` & `src/retriever.py`)

### Index Construction (`run_build_retrieval_index()`)

Reads `train_ref.parquet` (`754` questions) and builds three complementary in-memory indices totaling **`1,539.08 KB` (~1.50 MB) of RAM**:

1. **Tuned TF-IDF CSR:** `754 x 3,270` (`119.19 KB` disk, `204.04 KB` RAM).
2. **Okapi BM25 Term-Frequency CSR:** `754 x 3,270` integer counts (`34.92 KB` disk, `204.04 KB` RAM).
3. **Multilingual Dense Embeddings:** `intfloat/multilingual-e5-small` (`SentenceTransformer`, `"passage: "` prefix, `batch_size=64`, `normalize_embeddings=True`, `float32`), shape `(754, 384)` (`1,131.12 KB` disk, `1,131.00 KB` RAM; `8.45 s` encode time on Colab GPU).

### Mathematical Scoring & Fusion (`QuestionRetriever`)

#### 1. Okapi BM25 (`_score_bm25`, `k1=1.5`, `b=0.75`)

$$
\text{IDF}(t) = \ln\left(\frac{N - \text{df}_t + 0.5}{\text{df}_t + 0.5} + 1.0\right)
$$

$$
\text{BM25}(q, d_i) = \sum_{t \in q} q_t \cdot \text{IDF}(t) \cdot \frac{\text{tf}_{i,t} \cdot (k_1 + 1)}{\max\left(\text{tf}_{i,t} + k_1 \cdot \left(1 - b + b \cdot \frac{\text{dl}_i}{\text{avgdl}}\right),\; 10^{-9}\right)}
$$

#### 2. Asymmetric Dense Cosine Similarity (`encode_query`)

Queries are prefixed with **`"query: "`** and L2-normalized (`float32`), reducing cosine similarity to a dot product:

$$
s_{\text{dense}}(q, d_i) = \mathbf{E}_{i} \cdot \mathbf{q}_{\text{dense}}
$$

#### 3. Hybrid Reciprocal Rank Fusion (`mode="hybrid"`, `rrf_k=60`)

1. Tie-broken sparse score: $s_{\text{sparse\_rank}} = \text{BM25} + 10^{-4} \cdot s_{\text{tuned\_tfidf}}$.
2. Descending ranks ($1 =$ best, stable `mergesort`): $r_{\text{sparse}}$, $r_{\text{dense}}$.
3. Weighted RRF ranking score and bounded display score:

$$
\text{RRF}(q, d_i) = \frac{0.40}{60 + r_{\text{sparse}}(i)} + \frac{0.60}{60 + r_{\text{dense}}(i)}
$$

$$
s_{\text{display}}(q, d_i) = 0.35 \cdot s_{\text{tuned\_tfidf}}(i) + 0.65 \cdot \max\bigl(0.0,\; s_{\text{dense}}(i)\bigr)
$$

#### 4. Soft Top-2 Course Weighting & Exact-Match Filtering

- When `course_weights` is passed (`soft_top2`), candidates are restricted to those courses and ranked by:
  $$
  \text{score}_{\text{final}}(i) = \text{rank\_score}(i) \cdot \bigl(0.85 + 0.15 \cdot w_{\text{course}}(d_i)\bigr)
  $$
- When `exclude_exact_match=True` (`exact_match_threshold=0.999`), any candidate with `raw_scores >= 0.999` or `tuned_scores >= 0.999` is skipped.

### Design Rationale (Why)

- **Why Choose `intfloat/multilingual-e5-small` + Asymmetric `"passage: "` / `"query: "` Prefixes?**  
  Indonesian Computer Science questions frequently code-switch between Indonesian prose and English technical terms (*"man-in-the-middle"*, *"binary min-heap"*, *"overfitting"*, *"flip-flop JK"*). `multilingual-e5-small` bridges Indonesian paraphrases and English jargon in a compact `384`-dim vector (`1.13 MB` for 754 rows) rather than the `768`+ dims (`> 2.2 MB`) and slower CPU inference of larger models. The `"passage: "` and `"query: "` prefixes are required by E5's contrastive pretraining objective; omitting them degrades retrieval alignment.
- **Why Pair Okapi BM25 (`k1=1.5`, `b=0.75`) With Tuned TF-IDF?**  
  Pure TF-IDF cosine lacks document-length penalization when short 1-line questions are compared against long multi-statement MMLU questions (such as TLS scenario questions with numbered statements). Okapi BM25 adds term-frequency saturation ($k_1=1.5$) and length normalization ($b=0.75$) using classic IR defaults to avoid tuning on a small bank.
- **Why Hybrid Sparse + Dense Instead of Dense-Only or Sparse-Only?**  
  Empirically in [§9.3](#93-retrieval-ablation-study-end-to-end-with-hybrid-t065-classifier) and [§9.4](#94-paraphrase-stress-test-tfidf_raw-vs-hybrid--soft-top-2):  
  - *Sparse-only* fails on paraphrases/vocabulary-mismatch (Rank-1 TF-IDF similarity drops to `0.1812–0.2856` on stress queries) and fails when *"peladen web"* is queried instead of *"server"*.  
  - *Dense-only* handles paraphrases (`0.8349–0.8864`) but blurs exact symbolic/acronym matches (*`Z_7^*`*, *`O(n log n)`*, *`NAND`*), scoring lower on `Sub-Subject C@3` (`0.8413` vs `0.8536` TF-IDF).  
  - *Hybrid* combines exact lexical anchoring with paraphrase recall to achieve the highest `Sub-Subject C@3` (`0.8642` Hard / `0.8624` Soft) and `MatDisk C@3` (`0.9716` Soft).
- **Why Fuse via Weighted RRF (`rrf_k=60`, `0.40/0.60`) + `1e-4 * tuned_scores` Tie-Breaker + Separate `display_scores`?**  
  BM25 scores are unbounded (`~7` to `71+`), whereas E5 cosine scores cluster in `[0.75, 0.92]`. Naive linear addition lets BM25 dominate; **RRF** operates purely on ranks, making fusion scale-invariant. Using `rrf_k=60` dampens extreme rank-1 outliers; weighting `0.60` dense / `0.40` sparse favors paraphrase recall while preserving exact keyword hits; adding `1e-4 * tuned_scores` breaks ties when BM25 produces `0.0` (e.g., out-of-vocabulary query tokens); and computing a separate bounded `display_scores` (`0.35 * tuned + 0.65 * max(0, dense)`) gives users interpretable `[0, 1]` similarity percentages rather than tiny `~0.016` RRF constants.
- **Why `exclude_exact_match=True` (`>= 0.999`)?**  
  If a user pastes a question already stored in the bank, returning that identical item at Rank 1 is unhelpful; skipping near-exact matches (`>= 0.999` on either raw or tuned TF-IDF) surfaces genuine *related* practice questions instead.

### Supported Retrieval Modes & Output Schema

| `mode` | Ranking Signal (`rank_scores`) | Displayed `similarity_score` | Requires Dense Index? |
| :--- | :--- | :--- | :---: |
| `"tfidf_raw"` | Baseline 15k TF-IDF cosine | Baseline TF-IDF cosine | No |
| `"tfidf_tuned"` | Tuned 3,270 TF-IDF cosine (with stopwords) | Tuned TF-IDF cosine | No |
| `"bm25"` | Okapi BM25 (`k1=1.5`, `b=0.75`) | Okapi BM25 score | No |
| `"dense"` | `max(0.0, dense_scores)` | E5-Small cosine similarity | Yes |
| `"hybrid"` *(default)* | Weighted RRF (`0.40` sparse + `0.60` dense, `k=60`) | `0.35 * tuned_tfidf + 0.65 * max(0, dense)` | Yes |

Each hit dictionary contains: `rank`, `similarity_score`, `sparse_score`, `bm25_score`, `dense_score`, `rrf_score`, `sample_id`, `dataset_source`, `subject`, `course_label`, `question`, `options` (`A`–`D`), and `answer`.

---

## 8. End-to-End Inference Pipeline (`src/pipeline.py`)

`ExamQuestionPipeline` orchestrates classification, fallback routing, retrieval filtering, and similarity diagnostics.

### Routing & Warning Rules

1. **Classifier Cascade:** Runs `predict_svm_proba()`. If `svm_conf >= threshold` (`0.65`), uses `LinearSVM`; else runs `predict_indobert_proba()` (`IndoBERT_Fallback`, `cls_latency_ms = svm_ms + bert_ms`).
2. **Filter Mode Selection:** From the winning model's `proba_dict`, extracts `top2` courses. If `confidence >= soft_filter_threshold` (`0.80`) or `< 2` classes, uses `hard_top1` (`subject_filter=predicted_label`); else uses `soft_top2` (`course_weights = {c: p / max(1e-9, p1 + p2)}`).
3. **Low-Similarity Guard (`low_similarity_warning`):** `True` if `similar_questions` is empty; for `hybrid`/`dense` (when `dense_score` exists), `True` iff `sparse_score < 0.12` **AND** `dense_score < 0.80`; for sparse-only modes, `True` iff `similarity_score < 0.12`.

### Design Rationale (Why)

- **Why `DEFAULT_THRESHOLD = 0.65` for IndoBERT Fallback?**  
  With 5 classes (uniform random baseline `0.20`), `0.65` acts as a conservative confidence gate: SVM handles high-certainty queries (`82.54%` of test set; median SVM confidence is `0.8963`) in `~3.87 ms`, while the lower `~17.5%` tail escalates to IndoBERT. *(Note: post-hoc test evaluation in [§9.1](#91-classification-benchmark--threshold-sweep) showed `0.55` yielded higher Macro F1 `0.9544` with only `7.41%` fallback, making `0.55` a strong candidate for future defaults.)*
- **Why Soft Top-2 Course Filtering (`SOFT_FILTER_THRESHOLD = 0.80`) with Gentle Prior `0.85 + 0.15 * w`?**  
  - *Hard Top-1 filtering everywhere* has a brittle failure mode: if the classifier mispredicts a borderline question (e.g., `65%` *Matematika Diskrit* vs `33%` *Algoritma*), Hard Top-1 blocks `100%` of the true course's questions (`0%` recall).  
  - *Unfiltered global search everywhere* reintroduces cross-domain lexical collisions.  
  - *Soft Top-2* triggers only when confidence `< 0.80`, retaining only the Top-2 plausible courses and applying a gentle `0.85 + 0.15 * w` prior multiplier. That allows a genuinely strong retrieval match in the runner-up course to outrank weak matches in the Top-1 course, boosting `MatDisk C@3` from `0.9574` (Hard) to `0.9716` (Soft) and `MatDisk C@5` from `0.9574` to `0.9702`.
- **Why Conjunctive (`AND`) `low_similarity_warning` (`sparse < 0.12` AND `dense < 0.80`)?**  
  Valid Indonesian paraphrases naturally exhibit low sparse TF-IDF overlap (`0.15–0.39`) while maintaining strong E5 dense similarity (`0.83–0.89`), whereas rare acronym/formula queries can score modestly on dense embeddings while matching exact sparse tokens. Requiring **both** signals to fall below threshold avoids false alarms on legitimate in-domain queries while catching truly out-of-domain prompts. The `0.80` dense threshold reflects E5-Small's anisotropic cosine distribution (in-domain pairs cluster around `0.83–0.90`, whereas unrelated pairs sit below `0.80`).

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

### Design Rationale (Why — Evaluation Protocol)

- **Why Prioritize Macro F1 Alongside Accuracy and Weighted F1?**  
  Class counts in `test_eval` range from `21` (*Keamanan Siber*) to `54` (*Algoritma*). Accuracy and Weighted F1 reward getting majority classes right and can mask poor recall on smaller courses; Macro F1 weights all 5 courses equally.
- **Why Measure `Sub-Subject Consistency@K`, Oracle Upper Bounds, and Paraphrase Stress Tests?**  
  - *Sub-Subject Consistency@K* exploits the 9 hidden original `subject` labels (`abstract_algebra` vs `formal_logic`, etc.) to measure fine-grained semantic relevance without manual human annotation of all `189 x 5` retrieved pairs.  
  - *Oracle Upper Bound* runs retrieval with the ground-truth `course_label` filter (`0.9206` vs `0.8642` end-to-end C@3), isolating retrieval ceiling from upstream classifier mistakes (`94.18%` Course Hit@3 ceiling).  
  - *Paraphrase Stress Tests* explicitly probe vocabulary mismatch (*"pencarian biner vs pengurutan cepat"*, *"peladen web"*), which standard random MMLU splits do not stress.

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
  - `mmlu_prox_id` (`N = 26`, only 2 true classes present): Accuracy = `0.8846`, Macro F1 = `0.6151` *(macro-F1 averages over any out-of-subset class predicted with 0 true support)*.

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

| Retrieval Strategy | Course Hit@3 | Sub-Subj C@3 | Sub-Subj C@5 | MatDisk C@3 | MatDisk C@5 | Algo C@3 | Avg Lat (ms) | P95 Lat (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TF-IDF Baseline (Hard)` | `0.9418` | `0.8536` | `0.8402` | `0.9433` | `0.9404` | `0.7346` | `2.007` | `2.261` |
| `TF-IDF Tuned + Stopword (Hard)` | `0.9418` | `0.8501` | `0.8339` | `0.9433` | `0.9404` | `0.7222` | `3.407` | `3.806` |
| `Okapi BM25 CSR (Hard)` | `0.9418` | `0.8430` | `0.8169` | `0.9433` | `0.9447` | `0.7037` | `2.431` | `2.753` |
| `Dense E5-small (Hard)` | `0.9418` | `0.8413` | `0.8201` | `0.9504` | `0.9362` | `0.7099` | `14.848` | `16.461` |
| `Hybrid BM25+E5 RRF (Hard)` | `0.9418` | **`0.8642`** | **`0.8370`** | `0.9574` | `0.9574` | **`0.7469`** | `16.491` | `17.789` |
| `Hybrid BM25+E5 RRF (Soft Top-2)` | `0.9400` | `0.8624` | `0.8339` | **`0.9716`** | **`0.9702`** | `0.7346` | `16.483` | `17.692` |

- **Oracle Upper Bound (True Course Filter):** `tfidf_raw` C@3 = `0.9083`, C@5 = `0.8899`; `hybrid` C@3 = `0.9206`, C@5 = `0.8931`.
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

### 10.1 Full Pipeline Orchestrator (`run_all.py`) & Colab Notebook (`UAS_ML.ipynb`)

- **`run_all.py`:** Logs PyTorch/CUDA device status and executes `run_data_prep()` -> `run_train_svm()` -> `run_build_retrieval_index()` -> `run_train_indobert()` -> `run_evaluation()` sequentially. Each module also exposes `if __name__ == "__main__"` so individual stages can be re-run without retraining IndoBERT.
- **`UAS_ML.ipynb`:** Contains **14 cells** (7 Markdown + 7 Code) mirroring the 5 stages (`Tahap 1`–`Tahap 5`) with inline display of distribution tables, training logs, confusion matrices, retrieval ablation plots, and qualitative JSON payloads.

### 10.2 Streamlit Inference Demo (`app.py`)

`app.py` wraps `ExamQuestionPipeline` in a clean Indonesian web interface:

- **Cached Pipeline Loader (`load_pipeline`):** Uses `@st.cache_resource` + `_validate_required_artifacts()`, calls `pipeline.warmup()`, and automatically degrades to `ExamQuestionPipeline(load_dense=False)` with a warning if `intfloat/multilingual-e5-small` cannot be loaded.
- **Sidebar Controls:** Toggle for Dense Embedding (`E5-Small`), retrieval mode (`hybrid`, `bm25`, `tfidf_tuned`, `dense`, `tfidf_raw` — automatically filtered to sparse modes if dense is inactive), `Top-K` (`1–10`), `Threshold Fallback IndoBERT` (`0.30–0.95`), and `Threshold Soft Top-2 Filter` (`0.50–0.99`), plus active device and course list.
- **Input & Presets:** 7 `DEMO_EXAMPLES` presets loaded via `_load_selected_example` callback into `st.session_state["question_input"]`, main `st.text_area`, and optional collapsible A–D inputs combined via `compose_query_text()`.
- **Results Rendering:** `_render_classification_result()` (predicted course, 4 KPI metrics, latency split, Top-2 probability bars) and `_render_similar_questions()` (low-similarity warning banner, Top-K cards rendered with `st.markdown` for LaTeX support, and collapsed `Lihat Kunci Jawaban dan Detail Skor` expanders).
- **Verified Local CPU Performance (`AppTest`):** End-to-end execution of the Dijkstra preset on Windows CPU (`torch 2.15.0+cpu`) produced `76.5%` confidence (`Linear SVM`, `Soft Top-2`) in `133.6 ms` total latency with 3 similar question cards rendered.

#### Design Rationale (Why — Streamlit UI Architecture)

- **Why `@st.cache_resource` + `pipeline.warmup()`?**  
  Streamlit re-executes the script top-to-bottom on every slider/button interaction. Caching the `ExamQuestionPipeline` instance globally prevents reloading `~498 MB` of IndoBERT weights and `E5-Small` on every rerun, and `warmup()` avoids cold-start latency spikes on the user's first query.
- **Why Automatic Sparse Fallback in `load_pipeline()`?**  
  If the demo runs in an offline environment without cached HuggingFace weights for `intfloat/multilingual-e5-small`, failing hard would block all inference. Catching dense initialization errors and falling back to `load_dense=False` keeps `bm25`, `tfidf_tuned`, and `tfidf_raw` working immediately.
- **Why Embed `DEMO_EXAMPLES` Directly in `app.py` Instead of Importing `src/evaluate.py`?**  
  Importing `src/evaluate.py` eagerly pulls in `matplotlib` and `seaborn` (`matplotlib.use("Agg")`), slowing down Streamlit cold startup unnecessarily.
- **Why Use Collapsible `A`–`D` Inputs, `st.markdown` for Questions, and Collapsed Answer Expanders?**  
  Users may enter either short free-text questions (paraphrases) or full 4-option exam items; hiding optional A–D fields inside an expander keeps the main form uncluttered. Rendering questions via `st.markdown` cleanly renders inline LaTeX present in MMLU items (e.g., `$\ell_2$`), while hiding `answer` and raw `bm25`/`dense`/`rrf` scores inside per-card expanders keeps demos scannable and spoiler-free.

---

## 11. Environment, Dependencies & Operational Runbook

### Dependencies (`requirements.txt` & Verified `.venv` Versions)

`requirements.txt`: `datasets`, `transformers`, `accelerate`, `sentence-transformers`, `scikit-learn`, `scipy`, `joblib`, `pandas`, `pyarrow`, `torch`, `matplotlib`, `seaborn`, `streamlit`.

Verified local Windows 11 CPU `.venv` versions:
- **Python:** `3.12.16`
- **Core Packages:** `torch 2.15.0+cpu`, `transformers 5.26.0`, `sentence-transformers 6.3.0`, `scikit-learn 1.6.1`, `streamlit 1.68.0`, `scipy 1.18.1`, `pandas`, `pyarrow`, `joblib`, `seaborn 0.13.2`, `matplotlib`

### Design Rationale (Why — Environment & Pinning)

- **Why Python `3.12` Instead of `3.15`?**  
  Prebuilt Windows binary wheels (`cp312-win_amd64`) are consistently available for `torch`, `pyarrow`, `scipy`, and `scikit-learn==1.6.1` on Python 3.12, avoiding missing-wheel build failures on bleeding-edge Python 3.15.
- **Why Pin `scikit-learn==1.6.1`?**  
  `artifacts/svm_classifier.joblib` was serialized on Google Colab with `scikit-learn 1.6.1`. Matching `1.6.1` avoids `InconsistentVersionWarning` and potential pickle incompatibility on `CalibratedClassifierCV` / `LinearSVC` internal attributes.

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

1. **`scikit-learn` Unpickling / Version Mismatch:** Pin `"scikit-learn==1.6.1"` when installing to match `artifacts/svm_classifier.joblib`.
2. **Missing `artifacts/indobert_model/*` After Fresh Clone:** Because `artifacts/indobert_model/*` is gitignored (~497.8 MB), run `python -m src.train_indobert` (or `python run_all.py`) to regenerate it before launching `app.py`.
3. **First-Run Download of `intfloat/multilingual-e5-small`:** Without a local HuggingFace cache (`~/.cache/huggingface/hub`), `load_dense=True` downloads `intfloat/multilingual-e5-small`; offline, `app.py` automatically falls back to sparse retrieval.
4. **Windows Symlink & File-Lock Issues:** Set `$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"` to silence HuggingFace symlink warnings on Windows, and use `--link-mode copy` with `$env:UV_CONCURRENT_INSTALLS = "1"` if `uv` hits `os error 5` (Access denied) while extracting large wheels like `torch`.

---

## 12. Known Limitations & Future Work

- **Default Fallback Threshold Suboptimality:** On the `189`-sample test set, `threshold=0.55` achieved higher Macro F1 (`0.9544`) and Accuracy (`0.9577`) with lower fallback rate (`7.41%`) and lower average latency (`4.593 ms`) than `DEFAULT_THRESHOLD = 0.65` (`0.9358` Macro F1, `17.46%` fallback, `5.563 ms`). Tuning the routing threshold on a dedicated held-out calibration split can improve both accuracy and speed.
- **Cybersecurity vs. CS Overlap:** `Keamanan Siber & Jaringan` has the lowest LinearSVM recall (`0.7619`, with 5 of 21 test items predicted as `Algoritma, Struktur Data & Teori Komputasi`) due to shared systems/networking terminology and smaller training support (`84` items). Domain-specific augmentation or threshold adjustment would directly target this gap.
- **Corpus Scale & OOD Coverage:** The bank holds `754` reference questions (`943` total) across 5 CS courses. Out-of-domain queries rely on `low_similarity_warning` rather than an explicit rejection class. Scaling past tens of thousands of questions would warrant replacing exact `np.ndarray` dense scans with an approximate nearest-neighbor index (e.g., FAISS HNSW).
- **Probability Payload Granularity:** `ExamQuestionPipeline.predict_and_retrieve()` currently exposes only `top2_courses` rather than all 5 class probabilities; returning the full `class_probabilities` map would allow complete distribution visualization in `app.py`.
