# Rubrik audit `audit_sampel.csv` (Fase 2)

**Pertanyaan utama untuk setiap soal:** *"Apakah soal ini layak jadi contoh belajar untuk model DAN layak dibaca mahasiswa di katalog?"*

Isi kolom **`buang`** dengan `ya` bila soal kena **minimal satu** kriteria BUANG di bawah. Kosongkan bila layak.
Jika `ya`, tulis kode alasan di kolom **`alasan`** (T1, K1, A1, L1, D1), boleh ditambah keterangan singkat.

## Kriteria BUANG

| Kode | Kriteria | Contoh BUANG | Contoh TETAP (jangan dibuang) |
|---|---|---|---|
| **T1** Terjemahan rusak | Kalimat tidak bisa dipahami, makna berubah, atau opsi tidak nyambung dengan pertanyaan | Kalimat terpotong; istilah salah sampai maknanya lain; opsi masih bahasa Inggris semua padahal soal butuh bahasa Indonesia | Kalimat agak kaku tapi maknanya jelas; istilah asing yang memang lazim dipakai (*overfitting*, *marketing mix*) |
| **K1** Kunci jawaban salah | Kamu **yakin** jawaban di kolom `answer` salah, atau ada 2 opsi yang sama-sama benar, atau tidak ada yang benar | Kunci B, padahal jelas C | Kamu tidak tahu jawabannya: **cari di buku/internet dulu**, jangan langsung buang |
| **A1** Terlalu khas Amerika | Untuk menjawab, mahasiswa Indonesia harus tahu hukum/lembaga/sejarah/budaya AS yang **tidak diajarkan** di mata kuliah tersebut di Indonesia | "Biro Audit Sirkulasi" (lembaga AS); pasal konstitusi AS; tokoh lokal AS | Konteks AS hanya sebagai latar dan konsepnya universal: "dolar AS dan yuan" (kurs), "sekolah county" (statistika) |
| **L1** Bukan level/mata kuliahnya | Soal jelas bukan materi mata kuliah di kolom `course_label`, atau terlalu dasar (setara SMP) | Soal Psikologi Umum yang isinya murni statistika; soal hitung sederhana di Kalkulus | Soal mudah tapi memang materi pengantar kuliah |
| **D1** Rusak teknis | Rumus/notasi hilang atau kacau sehingga soal tidak bisa dikerjakan, gambar/tabel yang dirujuk tidak ada | "Perhatikan grafik berikut" tanpa grafik; `x^2` jadi `x2` sampai ambigu | Notasi sederhana yang masih bisa dibaca |

## Jangan dibuang hanya karena
- soalnya **sulit** atau kamu tidak tahu jawabannya (cek dulu);
- bahasanya **kaku** tapi bisa dipahami;
- ada **nama/angka asing** yang tidak memengaruhi konsep;
- kamu merasa soal itu "lebih cocok" ke mata kuliah lain yang **masih satu rumpun** (tulis di `cek_level`, jangan dibuang).

## Kolom lain (opsional, berguna untuk paper)
- `cek_terjemahan`: `ok` / `kaku` / `rusak`
- `cek_level`: `ok` / `terlalu_mudah` / `salah_matkul`
- `cek_kunci`: `ok` / `salah` / `ragu`

## Aturan tambahan
- Kerjakan **tanpa** melihat hasil model.
- Ragu antara buang/tetap → **tetap**, tulis `ragu` di `cek_kunci` atau keterangan di `alasan`.
- Jika dalam satu subjek ≥ 3 dari 10 soal dibuang, beri tahu: subjek itu akan dievaluasi ulang (dibuang/digabung).
