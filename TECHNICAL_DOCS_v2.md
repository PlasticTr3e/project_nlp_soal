# Dokumentasi Teknis v2: Bank Soal Cerdas Indonesia

> Dokumen ini menjelaskan **kode versi V3** (branch `v3-23matkul`): apa yang dibangun, kenapa begitu, dan hasil akhirnya.
> Dokumen versi 1 (untuk kode V2, Informatika saja) disimpan di `legacy_v2/TECHNICAL_DOCS.md` sebagai studi pendahuluan.

---

## 1. Ringkasan

**Masalah.** Mahasiswa S1/D4 sering punya soal latihan tanpa tahu soal itu masuk mata kuliah apa, dan sulit mencari soal lain yang serupa. Bank soal kuliah berbahasa Indonesia juga langka.

**Produk.** Aplikasi Streamlit dengan tiga bagian:
1. **Klasifikasi.** Pengguna menempelkan soal, aplikasi menebak mata kuliahnya. Ada tiga kemungkinan jawaban: *mata kuliah* (yakin), *rumpun saja* (ragu di antara mata kuliah yang mirip), atau *ditolak* (soal di luar cakupan).
2. **Soal serupa.** Menampilkan 5 soal latihan yang paling mirip dari bank soal, lengkap dengan kunci dan sumbernya.
3. **Katalog.** Menjelajah bank soal per rumpun dan mata kuliah.

**Cakupan.** 23 mata kuliah dalam 7 rumpun, berbahasa Indonesia, tingkat kuliah. Tidak memakai LLM, dan tidak ada soal yang dibuat LLM.

**Peran model.**

| Komponen | Peran |
|---|---|
| TF-IDF + Linear SVM terkalibrasi | **Model aplikasi** (menebak mata kuliah) |
| IndoBERT (`indobert-base-p1`, 3 seed) | **Pembanding di paper**, tidak dipasang di aplikasi |
| TF-IDF + cosine similarity | Pencarian soal serupa (tanpa pelatihan) |
| Naive Bayes, tebak kelas terbanyak | Baseline |

---

## 2. Data

### 2.1 Sumber dan perannya

| Data | Sumber | Jumlah | Peran |
|---|---|---|---|
| Soal kuliah terjemahan | Global-MMLU, subset `id` (CohereLabs, Apache-2.0) | 4.542 setelah dibersihkan | Latih / setel / uji-terjemahan / katalog |
| **Soal asli** | Ditulis tim (4 orang), ditinjau silang | 230 (10 per mata kuliah) | **Uji utama**, tidak pernah dipakai melatih |
| Soal di luar cakupan (OOD) | IndoMMLU, mapel SMA (Sejarah, PPKn, Agama, Kesenian, Penjaskes) | 231 | Uji kemampuan menolak (115 setel, 116 uji) |

### 2.2 Pemetaan mata kuliah

25 subjek Global-MMLU dipetakan ke 23 mata kuliah dalam 7 rumpun (lihat `src/config.py`, `SUBJECT_TO_COURSE`):

| Rumpun | Mata kuliah |
|---|---|
| Informatika | Algoritma & Struktur Data, Pembelajaran Mesin, Keamanan Komputer, Logika |
| Teknik Elektro | Dasar Teknik Elektro |
| Matematika & Statistika | Kalkulus & Aljabar Linear, Struktur Aljabar, Statistika Dasar |
| Sains | Fisika Dasar, Kimia Dasar, Biologi Umum, Pengantar Astronomi |
| Psikologi | Psikologi Umum (2 subjek digabung) |
| Ekonomi & Bisnis | Ekonometrika, Etika Bisnis, Manajemen Pemasaran, Pengantar Manajemen, Pengantar Ekonomi Makro, Pengantar Ekonomi Mikro |
| Sosial & Humaniora | Pengantar Sosiologi, Pengantar Filsafat, Hubungan Masyarakat, Hukum Internasional |

**Tidak dipakai (beserta alasannya):**
- Kedokteran dan Akuntansi: diputuskan tim dikeluarkan dari cakupan (akuntansi berbasis standar AS).
- Hukum AS dan kebijakan luar negeri AS: terlalu khas Amerika.
- MMLU-ProX (dipakai di V2): menjadi jalan pintas "gaya sumber". Di V2, skor pada soal dari sumber ini jatuh ke 0,615.

### 2.3 Pembersihan data

| Langkah | Dibuang |
|---|---|
| Soal bertanda sensitif budaya (label CS di Global-MMLU) | 190 |
| **Audit manual** 250 sampel (10 per subjek, rubrik `data/manual/RUBRIK_AUDIT.md`) | 35 |
| Deteksi otomatis kerusakan sistematis (pecahan berubah jadi tanggal Excel; daftar pernyataan 1–4 hilang) | 19 |
| Duplikat persis | 27 |
| Hampir-duplikat (cosine ≥ 0,90) | 51 |

Hasil audit per kode: terjemahan rusak 10, kunci salah 10, rusak teknis 7, khas Amerika 5, salah mata kuliah 3 (total 14% sampel). Ada 7 subjek dengan ≥ 3 dari 10 soal bermasalah (Kalkulus, Kimia, Psikologi profesional, Elektro, Etika Bisnis, Hukum Internasional, Sosiologi). Subjek-subjek ini **tetap dipakai**, karena masalahnya ada di kunci jawaban atau kerusakan teknis, bukan di label mata kuliah. Ini dicatat sebagai keterbatasan.

Soal yang lolos audit diberi tanda `kunci_diverifikasi = True`. Di aplikasi, tanda ini ditampilkan pada kunci jawaban.

### 2.4 Pembagian data

Global-MMLU dibagi **70 / 15 / 15** secara terstratifikasi per subjek (seed 42): latih 3.179, setel (val) 681, uji-terjemahan 682. Katalog aplikasi berisi seluruh 4.542 soal.

Pembagian data dikunci dengan **sidik jari** (hash ID soal) `81ebe7ba06419eee`. Evaluasi final menolak jalan kalau pembagian berubah sejak model dilatih.

**Cek kebocoran soal asli:** tidak ada soal asli yang mirip soal Global-MMLU (kemiripan maksimum 0,50, batas bahaya 0,80).

Rincian per mata kuliah ada di `data/processed/dataset_stats.csv`. Psikologi Umum adalah kelas terbesar (25% data), kelas terkecil sekitar 60 soal latih.

---

## 3. Metode

### 3.1 Klasifikasi (model aplikasi)

- **Fitur:** TF-IDF kata unigram, `min_df = 1`, kosakata 11.292. Teks berisi soal ditambah keempat opsi jawaban. Kata logika ("tidak", "jika", "maka") **tidak** dibuang, karena penting untuk mata kuliah Logika (keputusan dari V2 yang dipertahankan).
- **Model:** `LinearSVC(C = 10, class_weight = "balanced")`, dibungkus `CalibratedClassifierCV(sigmoid, cv = 5, ensemble = False)` supaya keluarannya berupa probabilitas.
- **Pemilihan hyperparameter:** grid analyzer (kata / karakter), n-gram, `min_df`, dan C, semuanya dinilai di **data setel**, bukan data uji (`artifacts/eval/grid_svm.csv`).
- **Probabilitas rumpun** = jumlah probabilitas mata kuliah di dalam rumpun itu.

### 3.2 Keputusan tiga status (`src/decision.py`)

```
jika p(mata kuliah teratas) ≥ τ_course            → "mata_kuliah"
selain itu, jika p(rumpun teratas) ≥ τ_rumpun     → "rumpun"
selain itu                                        → "ditolak"
dan: jika kemiripan maksimum ke data latih < sim_gate → "ditolak"
```

- **τ** dipilih di data setel: ambang terkecil yang membuat akurasi soal yang dijawab ≥ 90%. Hasilnya τ_course = 0,51, τ_rumpun = 0,51.
- **τ_rumpun** dipilih hanya dari soal yang lolos ke tingkat 2, supaya akurasinya sesuai tingkat itu.
- **sim_gate** = 0,179, yaitu persentil ke-5 kemiripan soal setel. Gerbang ini hanya dipasang kalau menaikkan penolakan soal OOD-setel minimal 10 poin (naik dari 50% ke 65%).

### 3.3 IndoBERT (pembanding)

`indobenchmark/indobert-base-p1`, panjang maksimum 126 token (persentil 95), learning rate 2e-5, batch 16, maksimal 5 epoch, loss berbobot kelas, early stopping pada macro-F1 setel. Dilatih dengan 3 seed (13, 42, 2026) di Colab T4, sekitar 3–5 menit per seed. Bobot model (sekitar 500 MB per seed) disimpan di Google Drive, tidak di git.

### 3.4 Soal serupa

- **Indeks:** TF-IDF kata yang di-fit pada katalog, dengan stopword yang disesuaikan untuk soal ujian.
- **Pencarian:** cosine similarity, difilter ke mata kuliah (atau rumpun) hasil prediksi. Soal kueri dan soal yang hampir identik (≥ 0,95) dibuang dari hasil.
- **Ablasi di data setel** (proksi otomatis "mata kuliah sama di 5 teratas"): TF-IDF kata 0,647, TF-IDF karakter 0,669, BM25 0,647. Aplikasi memakai TF-IDF kata karena 2× lebih cepat dan selisih skornya kecil.

---

## 4. Protokol evaluasi

1. **Mode dev** (`run_all.py --mode dev`): semua pemilihan model dan ambang hanya memakai data setel.
2. **Mode final** (`run_all.py --mode final`): membuka uji-terjemahan, soal asli, dan OOD-uji **sekali**. Lari pertama tercatat di `artifacts/eval/FINAL_RUN.json` (**2026-12-10 09:53 UTC, "first run"**). Lari ulang butuh alasan tertulis (`--rerun-reason`).
3. **Statistik:** CI bootstrap 95% (1.000 resampel), uji McNemar eksak untuk SVM vs IndoBERT (memakai seed median IndoBERT, dipilih di data setel), dan selisih skor terjemahan vs asli beserta CI-nya.
4. **Soal serupa:** dinilai manusia secara buta oleh 2 orang.

---

## 5. Hasil

### 5.1 Data setel (dasar pemilihan model)

| Model | Macro-F1 | Akurasi | Akurasi rumpun |
|---|---|---|---|
| Tebak kelas terbanyak | 0,017 | 0,245 | 0,245 |
| TF-IDF + Complement NB | 0,785 | 0,825 | 0,878 |
| **TF-IDF + SVM** | **0,841** [0,80; 0,87] | 0,860 | 0,921 |
| IndoBERT (3 seed) | 0,857 ± 0,010 | 0,88 | 0,93 |

**Learning curve SVM** (macro-F1 setel): 795 soal latih 0,70 → 1.588 soal 0,78 → 2.384 soal 0,81 → 3.179 soal 0,85. Kurva **masih naik**, jadi menambah data per mata kuliah kemungkinan masih membantu.

### 5.2 Uji final: klasifikasi

| Model | Uji-terjemahan (682) | **Soal asli (230)** |
|---|---|---|
| **SVM** (aplikasi) | **0,863** [0,826; 0,889] | **0,694** [0,627; 0,745] |
| IndoBERT, rata-rata 3 seed | 0,849 ± 0,013 | 0,779 ± 0,016 |
| IndoBERT per seed (13 / 42 / 2026) | 0,849 / 0,835 / 0,861 | 0,764 / 0,797 / 0,777 |
| McNemar SVM vs IndoBERT | p = 0,91 (setara) | **p = 0,012 (IndoBERT lebih baik)** |

Angka di tabel adalah macro-F1. Akurasi rumpun di soal asli: SVM 0,78, IndoBERT 0,87.

**Selisih skor terjemahan vs asli (SVM):** 0,169 [0,106; 0,245]. Penurunannya nyata secara statistik.

### 5.3 Uji final: keputusan tiga status

| | SVM, terjemahan | SVM, asli | IndoBERT (s2026), asli |
|---|---|---|---|
| Dijawab "mata kuliah" | 84% | 71% | 85% |
| Dijawab "rumpun" | 4% | 7% | 2% |
| Ditolak | 12% | 21% | 13% |
| Akurasi saat menjawab mata kuliah | 93% | 80% | 81% |
| Jawaban berguna dan benar (dari semua soal) | 82% | 64% | 70% |

**Soal SMA (OOD) yang berhasil ditolak:** SVM 52%, IndoBERT 43% ± 4,5. Ini lebih rendah dari perkiraan di data setel (65%).

Dari 70 kesalahan SVM di soal asli, 30 sudah tertangkap sebagai "ditolak", jadi tidak tampil sebagai jawaban salah.

### 5.4 Analisis kesalahan (SVM, soal asli)

| Terlemah (F1) | Pola |
|---|---|
| Logika 0,33 | Tertukar dengan Dasar Teknik Elektro (kata "dan / atau / negasi" juga muncul di soal gerbang logika) |
| Etika Bisnis 0,46, Sosiologi 0,47, Filsafat, Manajemen | Tertarik ke **Psikologi Umum** (kelas terbesar, 25% data latih) |
| Pembelajaran Mesin 0,50 | Tertukar dengan Statistika Dasar (istilah beririsan) |
| Fisika ↔ Astronomi, Ekonomi Mikro ↔ Makro | Mata kuliah yang memang berdekatan, masih dalam rumpun yang sama |

Terkuat: Hukum Internasional 1,00, Kimia Dasar 0,95, Astronomi 0,91. Rincian ada di `per_class_f1.csv`, `confused_pairs.csv`, dan `errors_svm_test_asli.csv`.

### 5.5 Soal serupa: penilaian manusia

| Ronde | Desain | Kesepakatan | P@5 konsensus |
|---|---|---|---|
| 1 | 50 kueri × 5, skala 0/1 | κ = 0,35 (lemah) | 0,22 |
| **2** | 20 kueri × 5, skala 0/1/2 (`RUBRIK_PENILAIAN_v2.md`) | **κ berbobot = 0,65** (baik); κ longgar 0,56, κ ketat 0,48 | **topik sama 0,48**, konsep sama 0,11 |

Kenapa ada ronde 2: di ronde 1, penilai paling sering berbeda pendapat pada kandidat yang "topiknya sama tapi konsepnya beda". Rubrik 0/1/2 memberi tingkat tersendiri untuk kasus ini.

Relevansi turun sesuai urutan: rata-rata skor hasil ke-1 0,90, hasil ke-5 0,60. 83% kandidat berasal dari mata kuliah yang sama dengan kueri.

### 5.6 Biaya

| | SVM | IndoBERT |
|---|---|---|
| Ukuran model | ±14 MB | ±500 MB |
| Waktu per soal (CPU) | ±3 ms | belum diukur (perkiraan ratusan ms) |
| Kebutuhan | scikit-learn | torch + transformers |

---

## 6. Keputusan desain dan alasannya

| # | Keputusan | Alasan | Alternatif yang ditolak |
|---|---|---|---|
| 1 | 23 mata kuliah lintas 7 rumpun | Sesuai target "bank soal kuliah lintas prodi". Uji cepat menunjukkan 23 kelas tetap layak (macro-F1 ±0,85) | Informatika saja (V2): terlalu sempit, dan harus menambal data dengan sumber lain |
| 2 | Satu sumber latih (Global-MMLU) | Mencegah model belajar "gaya sumber" | Menambah MMLU-ProX: di V2 skornya jatuh ke 0,615 pada soal dari sumber itu |
| 3 | Soal asli sebagai uji utama | Data latih berupa terjemahan, sedangkan pengguna menulis bahasa Indonesia asli | Hanya uji-terjemahan: akan melaporkan 0,86, padahal kenyataannya ±0,69 |
| 4 | SVM di aplikasi, IndoBERT di paper | Diputuskan **sebelum** uji final. SVM ringan, cepat, dan bisa dijelaskan. Mengganti model setelah melihat data uji membuat angka uji bias | IndoBERT di aplikasi: lebih akurat di soal asli, tapi 35× lebih besar dan pemilihannya jadi post-hoc |
| 5 | Ambang dipilih di data setel dengan target akurasi 90% | Bisa dipertanggungjawabkan, tidak ditebak | Ambang tetap 0,65 (V2): tanpa dasar |
| 6 | Tiga status (mata kuliah / rumpun / ditolak) | Soal ambigu tetap mendapat jawaban berguna (rumpun). Soal di luar cakupan tidak dipaksa diberi label | Selalu menebak satu mata kuliah |
| 7 | Gerbang kemiripan | Menaikkan penolakan OOD-setel dari 50% ke 65% | Hanya mengandalkan probabilitas |
| 8 | TF-IDF + cosine untuk soal serupa | Cukup, cepat (±3–9 ms), dan mudah dijelaskan. BM25 / E5 / hybrid disimpan sebagai ablasi | Hybrid E5 di aplikasi (V2): butuh model besar |
| 9 | Evaluasi final sekali, dikunci sidik jari | Mencegah "menyetel di data uji" | Evaluasi berulang di data uji |
| 10 | Penilaian soal serupa oleh 2 orang secara buta | Proksi otomatis (mata kuliah sama) tidak menangkap kesamaan konsep | Hanya proksi otomatis |

---

## 7. Keterbatasan

1. **Data latih adalah terjemahan mesin.** Skor SVM turun 17 poin pada soal asli.
2. **Soal asli hanya 10 per mata kuliah.** Skor per mata kuliah kasar, dan CI keseluruhan selebar ±6 poin.
3. **Penolakan soal di luar cakupan baru ±50%.** Ambang ditentukan dari 115 soal OOD-setel.
4. **Soal serupa jarang menemukan konsep yang persis sama** (0,11), sebagian karena bank soal hanya ±60–1.100 soal per mata kuliah.
5. **Ketidakseimbangan kelas.** Psikologi 25% data, sehingga mata kuliah sosial cenderung tertarik ke sana.
6. **Mutu Global-MMLU.** 14% sampel audit bermasalah. Hanya 250 soal yang diaudit manual, sisanya hanya disaring otomatis.
7. **Konteks Amerika** masih ada di sebagian soal (statistika, ekonomi, psikologi).
8. Soal asli ditulis oleh 4 anggota tim, bukan dosen pengampu, jadi gaya soalnya belum tentu mewakili soal ujian di semua prodi.

## 8. Kerja lanjutan

- Pasang IndoBERT (atau versi yang dipangkas / distilasi) bila sumber daya memungkinkan, karena unggul signifikan di soal asli.
- Tambah soal asli berlisensi jelas, misalnya dari modul UT, untuk melatih model. Learning curve masih naik.
- Pencarian soal serupa berbasis makna (E5 / hybrid), untuk menaikkan P@5 "konsep sama".
- Detektor di luar cakupan yang dilatih khusus, dengan contoh negatif yang lebih banyak.

---

## 9. Cara menjalankan

```bash
# Aplikasi (laptop, tanpa GPU)
pip install -r requirements-app.txt
streamlit run app.py

# Pelatihan ulang (Colab GPU disarankan)
pip install -r requirements-train.txt
python run_all.py --mode dev          # data_prep, SVM, indeks, IndoBERT, metrik di data setel
python run_all.py --mode final        # SEKALI SAJA: buka data uji
python -m src.retrieval_rating        # P@5 ronde 1 (setelah lembar penilaian diisi)
python -m src.retrieval_rating --v2   # P@5 ronde 2
```

`colab_run.ipynb` menjalankan semua langkah di atas di Colab. `scikit-learn` dikunci di versi **1.10.0** karena model disimpan sebagai pickle.

## 10. Peta file

| Lokasi | Isi |
|---|---|
| `src/config.py` | Pemetaan mata kuliah dan rumpun, path, konstanta |
| `src/data_prep.py` | Unduh, audit, deteksi otomatis, dedup, split, OOD, soal asli |
| `src/train_svm.py` | Baseline, grid, learning curve, kalibrasi, ambang |
| `src/train_indobert.py` | Fine-tune IndoBERT dengan 3 seed |
| `src/decision.py` | Keputusan tiga status |
| `src/retriever.py`, `src/build_retrieval_index.py` | Pencarian soal serupa |
| `src/evaluate.py` | Evaluasi dev dan final |
| `src/retrieval_rating.py` | Lembar penilaian, P@5, κ |
| `src/pipeline.py`, `app.py` | Pipeline aplikasi dan antarmuka Streamlit |
| `data/manual/` | Audit, soal asli, lembar penilaian, rubrik (semua kerja manusia) |
| `artifacts/eval/` | Semua hasil (`results.csv`, `eval_report.json`, `FINAL_RUN.json`, dll.) |
| `artifacts/figures/` | Confusion matrix, learning curve, risk-coverage, loss IndoBERT |
| `legacy_v2/` | Versi sebelumnya (studi pendahuluan) |
