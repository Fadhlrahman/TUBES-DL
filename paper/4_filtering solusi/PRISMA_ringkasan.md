# Penyaringan Literatur (PRISMA): Asal Usulan CNN-BiGRU dan ResMLP

Pencarian di Scopus dilakukan dalam dua ronde pada 23 Desember 2026. Ronde 1 berangkat dari masalah yang ditemukan saat replikasi untuk mencari komponen solusinya. Ronde 2 mencari paper yang menggabungkan komponen tersebut menjadi model. Rincian keputusan untuk setiap paper ada di `hasil_filtering_PRISMA.csv`.

## Masalah dari replikasi yang menjadi titik awal

| Kode | Masalah | Bukti di eksperimen |
|---|---|---|
| P1 | RNN sigmoid biasa sulit dilatih (*vanishing gradient*) | RNN-IDS replikasi 77,91% (biner) |
| P2 | *Overfitting* karena tanpa regularisasi | Akurasi latih 99,17% dan akurasi uji 77,91% |
| P3 | Kelas langka sulit dideteksi | DR R2L 8,84% (5 kelas) |

## Kriteria

- **Screening (judul dan abstrak):** paper IDS atau data tabel yang inti solusinya berbasis CNN + recurrent atau jaringan MLP. Paper di luar IDS dan data tabel, serta solusi yang intinya GNN, Transformer, GAN, LLM, atau ensemble ML klasik, dikeluarkan.
- **Eligibility:** data berupa koneksi jaringan atau data tabel, dan komponennya menjawab P1, P2, atau P3. Paper yang intinya framework lain (blockchain, attention multi-modul) atau residualnya bukan di MLP dikeluarkan.

## Alur PRISMA

```
                    RONDE 1 (masalah -> komponen)        RONDE 2 (komponen -> model)
Identification      Rekaman dari 5 file ekspor   35      Rekaman dari 4 file ekspor   21
                    Duplikat dihapus             10      Duplikat dihapus              3
                              |                                    |
Screening           Rekaman unik                 25      Rekaman unik                 18
                    Dikeluarkan                  11      Dikeluarkan                   7
                              |                                    |
Eligibility         Dinilai                      14      Dinilai                      11
                    Dikeluarkan                   7      Dikeluarkan                   4
                              |                                    |
Included            Paper komponen                7      Paper model                   7
                              \____________________________________/
                                   Total paper yang dipakai: 14
```

Tidak ada paper yang sama di kedua ronde.

## Dari masalah sampai terpilih model

**Langkah 1: masalah RNN (P1) mengarah ke CNN + GRU dua arah.**
Ronde 1 menemukan tiga komponen yang menjawab P1. GRU mengatasi *vanishing gradient* (Zulfiqar dkk. 2024, Chitty & Sathyanarayana 2024). CNN mengambil pola lokal antar fitur (Zulfiqar dkk. 2024, Zhang dkk. 2026). Lapisan dua arah (bidirectional) memperkuat pembacaan pola (Zhang dkk. 2026).

**Langkah 2: gabungan komponen itu adalah CNN-BiGRU (Usulan 1).**
Ronde 2 menunjukkan gabungan CNN dan BiGRU banyak dipakai untuk IDS (Wang dkk. 2026, Mahdi & Hoomod 2026 pada NSL-KDD, Liu dkk. 2026, V. A. & V. P. 2026). Karena itu CNN-BiGRU dipilih sebagai usulan pertama.

**Langkah 3: hasil eksperimen CNN-BiGRU tidak lebih baik dari replikasi.**
CNN-BiGRU mencapai 77,87% (biner) dan 74,68% (5 kelas). NSL-KDD adalah data tabel yang urutan kolomnya tidak bermakna, sehingga konvolusi dan pembacaan urutan kurang berguna.

**Langkah 4: masalah overfitting (P2) dan data tabel mengarah ke MLP residual.**
Ronde 1 menemukan *skip connection* dan dropout (Folino dkk. 2021), BatchNorm, Dropout, dan *early stopping* (Sharma dkk. 2026), serta MLP pada NSL-KDD (Kamal & Mashaly 2026). Ronde 2 menunjukkan MLP residual dipakai untuk data tabel keamanan siber (Tejada & Gerardo 2026) dan IDS (Almarri 2027), serta bersaing dengan Gradient Boosting pada data tabel (Azarvand dkk. 2026).

**Langkah 5: gabungan komponen itu adalah ResMLP (Usulan 2).**
ResMLP terdiri dari blok Linear, BatchNorm, GELU, dan Dropout yang dihubungkan dengan *skip connection*. ResMLP mencapai 80,84 ± 0,62% (biner) dan 78,46 ± 0,81% (5 kelas).

**Pendukung lain.** *Class weight* untuk P3 didukung oleh Zhang dkk. 2026, Folino dkk. 2021, Sharma dkk. 2026, dan Kamal & Mashaly 2026. Pemangkasan fitur 122 menjadi 115 didukung oleh Al-Slivani dkk. 2026 dan Liu dkk. 2026.

## Keterbatasan

1. Pencarian dilakukan setelah eksperimen selesai. Literatur ini menjelaskan dasar pemilihan model, bukan catatan pencarian yang dilakukan saat model dipilih.
2. Penilaian hanya berdasarkan abstrak. Teks lengkap belum dibaca.
3. Beberapa file ekspor berisi tepat 10 rekaman, sehingga kemungkinan hanya hasil teratas yang diekspor. Query dan jumlah total hasil dari Scopus perlu dicatat.
4. Banyak paper melaporkan akurasi sekitar 99%. Angka ini kemungkinan memakai pembagian acak, sehingga tidak bisa dibandingkan langsung dengan hasil kami di KDDTest+.
