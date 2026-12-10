# Bank Soal Cerdas Indonesia (V3)

Aplikasi untuk mahasiswa S1/D4: tempel sebuah soal, lalu aplikasi
1. **menebak mata kuliahnya** (23 mata kuliah dalam 7 rumpun), atau hanya rumpunnya bila ragu, atau menolak menebak bila soal di luar cakupan;
2. **menampilkan 5 soal latihan serupa** dari bank soal;
3. menyediakan **katalog** soal per rumpun dan mata kuliah.

| Bagian | Metode | Peran |
|---|---|---|
| Klasifikasi | TF-IDF (kata unigram, dipilih lewat grid di data validasi) + Linear SVM terkalibrasi (Platt) | **Model aplikasi** |
| Keputusan | Ambang yakin mata kuliah / rumpun + gerbang kemiripan, dipilih di data validasi | Mata kuliah, rumpun saja, atau ditolak |
| Soal serupa | TF-IDF + cosine similarity di dalam mata kuliah/rumpun yang ditebak | Aplikasi |
| IndoBERT (`indobert-base-p1`, 3 seed) | Fine-tuning, deep learning | **Pembanding untuk paper saja**, tidak dipasang di aplikasi |
| BM25, E5, hybrid RRF | Retrieval alternatif | Ablasi di paper |

## Data

| Split | Sumber | Isi | Dipakai untuk |
|---|---|---|---|
| train / val / test_terj (70/15/15) | Global-MMLU `id` (Apache-2.0), 25 subjek | 4.542 soal kuliah terjemahan (setelah dibersihkan) | latih / pilih model & ambang / uji |
| test_asli | ditulis tim (`data/manual/test_asli.csv`) | 230 soal asli, 10 per mata kuliah | **uji utama** |
| ood_val / ood_test | IndoMMLU (CC BY-NC-SA 4.0), SMA/PTN: Sejarah, PPKN, Kesenian, Penjaskes, Agama | ~230 soal di luar cakupan | setel / uji penolakan |

Soal berlabel *culturally sensitive* dibuang, duplikat persis dan nyaris kembar (cosine ≥ 0,90) dibuang, tanpa augmentasi dan tanpa data buatan LLM.

## Hasil akhir (evaluasi final sekali, 2026-12-10)

| Macro-F1 | Uji-terjemahan (682) | Soal asli (230) |
|---|---|---|
| **SVM (aplikasi)** | **0,863** [0,826; 0,889] | **0,694** [0,627; 0,745] |
| IndoBERT (3 seed) | 0,849 ± 0,013 | 0,779 ± 0,016 |
| McNemar SVM vs IndoBERT | p = 0,91 | p = 0,012 |

- Skor SVM turun 0,169 [0,106; 0,245] dari soal terjemahan ke soal asli. IndoBERT lebih tahan terhadap penurunan ini.
- Soal SMA yang ditolak: SVM 52%. Akurasi saat aplikasi yakin menjawab mata kuliah: 93% (terjemahan), 80% (asli).
- Soal serupa (2 penilai, skala 0/1/2): P@5 topik sama 0,48, konsep sama 0,11, κ berbobot 0,65.

Penjelasan lengkap (data, metode, hasil, keputusan desain, keterbatasan): **`TECHNICAL_DOCS_v2.md`**.

## Cara menjalankan

**Colab (GPU) - Fase 3 dan 5:** buka `colab_run.ipynb`.

**Laptop - aplikasi saja:**
```bash
pip install -r requirements-app.txt
streamlit run app.py
```

**Laptop - latih ulang tanpa GPU:** `python run_all.py --mode dev --skip-indobert --no-dense`

| Perintah | Kapan | Membuka data uji? |
|---|---|---|
| `python run_all.py --mode dev` | Fase 3, boleh diulang | Tidak (val saja) |
| `python run_all.py --mode final` | Fase 5, **sekali** setelah `test_asli.csv` ada | Ya, lalu terkunci |
| `python -m src.retrieval_rating` | Fase 6, setelah 2 penilai mengisi lembar | - |

Pengaman: `--mode final` menolak jalan kedua kali tanpa `--rerun-reason "..."` (alasan dicatat untuk paper), dan menolak jalan bila pembagian data berubah sejak model dilatih.

## File manual (dikerjakan manusia)

| File | Isi | Fase |
|---|---|---|
| `data/manual/audit_sampel.csv` | 250 soal (10/subjek) untuk dicek mutu terjemahan, level, dan kunci | 2 |
| `data/manual/audit_buang.csv` | `sample_id,alasan` soal yang dibuang hasil audit | 2 |
| `data/manual/test_asli.csv` | 230 soal asli tim (kolom: `id,question,option_a..d,answer,course,topic,author,reviewer,source_ref`) | 4 |
| `data/manual/penilaian_rater{1,2}.csv` | kolom `relevan` diisi 0/1, lihat `RUBRIK_PENILAIAN.md` | 6 |

## Struktur

```
src/config.py            taksonomi 23 mata kuliah/7 rumpun, path, setelan tetap
src/data_prep.py         unduh, bersihkan, dedup, split, OOD, test_asli + cek kebocoran, sampel audit
src/features.py          normalisasi teks, vectorizer
src/decision.py          aturan keputusan 3 status + pemilihan ambang (dipakai training, evaluasi, aplikasi)
src/train_svm.py         baseline, grid search di val, kalibrasi, ambang, gerbang OOD, learning curve
src/train_indobert.py    pembanding IndoBERT 3 seed
src/build_retrieval_index.py, src/retriever.py   indeks dan pencarian soal serupa
src/evaluate.py          dev (val) / final (uji, sekali): CI bootstrap, McNemar, selisih terjemahan-asli, OOD
src/retrieval_rating.py  lembar penilaian buta dan P@5 + kappa
app.py                   Streamlit: Klasifikasi & soal serupa, Katalog, Tentang
legacy_v2/               versi sebelumnya (5 mata kuliah Informatika) - studi pendahuluan untuk paper
```

## Perubahan dari V2 dan alasannya

| V2 | V3 | Alasan |
|---|---|---|
| 5 mata kuliah Informatika | 23 mata kuliah, 7 rumpun | sesuai lingkup "soal kuliah lintas prodi"; uji cepat: SVM tetap ~0,85 macro-F1 |
| Global-MMLU + MMLU-ProX | Global-MMLU saja | di V2 skor pada soal MMLU-ProX jatuh ke 0,615: model belajar gaya sumber, bukan topik |
| `high_school_computer_science` | dibuang | soal SMA tidak sesuai produk kuliah |
| split 80/20, tanpa validasi | 70/15/15 + val | ambang dan hiperparameter harus dipilih di val, bukan di test |
| ambang tetap 0,65 / 0,80 / 0,12 | dipilih otomatis di val | angka tetap tidak punya dasar; perbandingan ambang di V2 dilakukan di test |
| IndoBERT sebagai fallback di aplikasi | IndoBERT hanya pembanding | di V2 akurasi SVM+fallback = SVM saja (0,942); 500 MB tanpa manfaat |
| selalu menebak salah satu kelas | bisa "rumpun saja" atau "ditolak" | soal Sejarah tidak boleh dicap mata kuliah Informatika |
| hybrid BM25+E5 di aplikasi | TF-IDF cosine di aplikasi, hybrid jadi ablasi | aplikasi ringan; perbandingan tetap dilaporkan |
| evaluasi soal serupa otomatis | penilaian 2 manusia (P@5, kappa) + proxy otomatis | "subjek sama" belum tentu "soal serupa" |
| tanpa uji soal asli | 230 soal asli tim | satu-satunya bukti untuk klaim soal kuliah berbahasa Indonesia |

Yang dipertahankan dari V2: struktur modul, SVM terkalibrasi, stopword yang menjaga kata logika (untuk retrieval), stratifikasi per subjek, indeks in-memory tanpa database vektor.
