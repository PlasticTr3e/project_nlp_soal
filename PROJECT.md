# PROJECT.md — Sistem Klasifikasi Mata Kuliah & Retrieval Soal Serupa (NLP Dual-Output V2)

## 1. Ringkasan Proyek & Tujuan
Membangun pipeline NLP *end-to-end* berbahasa Indonesia pada lingkungan **Google Colab** yang menerima input berupa teks soal ujian, lalu menghasilkan dua output sekaligus:
1. **Prediksi Mata Kuliah (Lingkup Materi)** dalam rumpun jurusan **Teknik Informatika / Ilmu Komputer**.
2. **Rekomendasi Top-K Contoh Soal Serupa** yang ditarik langsung dari bank soal referensi menggunakan pencarian kesamaan *in-memory*.

### Prinsip Desain Utama
- **Ringan & Cepat:** Menggunakan representasi *sparse* **TF-IDF** + **Calibrated Linear SVM** sebagai classifier utama dan matriks **`scipy.sparse.csr_matrix`** di RAM tanpa overhead Vector Database eksternal.
- **Akurat & Terukur:** Menggunakan **IndoBERT** (*fine-tuned*) sebagai **baseline benchmark** sekaligus **fallback model** ketika skor kepercayaan (*confidence score*) SVM berada di bawah ambang batas (`< 0.65`).
- **Retrieval Hybrid Multi-Sinyal (V2):** Menggabungkan **Okapi BM25 / Tuned TF-IDF** (dengan filter stopword Indonesia aman-logika) dan **Multilingual Dense Embedding (`intfloat/multilingual-e5-small`)** via **Reciprocal Rank Fusion (RRF)** di RAM, dilengkapi **Soft Top-2 Course Filtering** (`confidence < 0.80`) dan **`low_similarity_warning`**.

---

## 2. Peningkatan V2: Dataset Multi-Sumber & Retrieval Hybrid

### A. Sumber Dataset Gabungan (945 Soal Bahasa Indonesia, 0 Duplikat)
1. **`CohereLabs/Global-MMLU` (`name="id"`, split `test` + `dev`)** — 818 soal:
   - `college_computer_science` (105) + `high_school_computer_science` (105) -> **Algoritma, Struktur Data & Teori Komputasi**
   - `computer_security` (105) -> **Keamanan Siber & Jaringan**
   - `machine_learning` (117) -> **Kecerdasan Buatan & Machine Learning**
   - `abstract_algebra` (105) + `formal_logic` (131) -> **Matematika Diskrit & Logika**
   - `electrical_engineering` (150) -> **Sistem Digital & Arsitektur Komputer**
2. **`li-lab/MMLU-ProX` (`name="id"`, split `test`, subset non-MMLU STEMEZ)** — 127 soal:
   - `stemez-ComputerScience` (60) -> **Algoritma, Struktur Data & Teori Komputasi**
   - `stemez-ElectricCircuits` (67) -> **Sistem Digital & Arsitektur Komputer**
   - Seluruh soal `MMLU-ProX` dinormalisasi secara deterministik ke 4 opsi (`A`–`D`) agar format input seragam dengan `Global-MMLU` dan bebas kebocoran format.

### B. Modul Baru & Peningkatan Arsitektur
- `src/features.py`: Stopword Bahasa Indonesia + frasa generik MMLU (`INDONESIAN_EXAM_STOPWORDS`) yang mempertahankan operator logika/negasi (`jika`, `maka`, `tidak`, `bukan`, `semua`, `setiap`, `atau`, `dan`, `benar`, `salah`, `hanya`).
- `src/build_retrieval_index.py`: Membangun indeks retrieval Tuned TF-IDF, matriks TF Okapi BM25 (`scipy.sparse.csr_matrix`), dan embedding dense `float32` `intfloat/multilingual-e5-small`.
- `src/retriever.py`: Mendukung mode `"tfidf_raw"`, `"tfidf_tuned"`, `"bm25"`, `"dense"`, dan `"hybrid"` (RRF) serta `course_weights` untuk *soft filtering*.
- `src/pipeline.py`: Menambahkan *Soft Top-2 Course Filtering* saat *confidence* `< 0.80` dan flag `low_similarity_warning`.
- `src/evaluate.py`: Ablasi lengkap 6 strategi retrieval, uji parafrase/vocabulary-mismatch, breakdown metrik per sumber dataset, dan visualisasi [retrieval_comparison.png](file:///content/project_nlp_soal/artifacts/retrieval_comparison.png).
