# Penyaringan Literatur (PRISMA): Asal Usulan CNN-BiGRU dan ResMLP

Pencarian literatur di Scopus dilakukan dalam dua ronde pada **2 Desember 2026**, kemudian seluruh hasil ekspor CSV disaring secara lokal menggunakan **Claude Code di terminal lokal milik Aliza Nurfitrian M.** (diperbarui pada **2 Desember 2026 pukul 10.42 WIB**).

> **Catatan Log / Akses Percakapan:** Karena proses *filtering* dijalankan langsung melalui **Claude Code di terminal lokal** (bukan melalui aplikasi web yang menyediakan tautan berbagi), **riwayat chat tidak dapat dibagikan dalam bentuk *share link***. Sebagai penggantinya, seluruh alur mulai dari akses Scopus, daftar kueri (*keyword*), proses ekspor CSV, kriteria seleksi, hingga hasil penyaringan tiap artikel didokumentasikan secara lengkap pada berkas ini dan di `hasil_filtering_PRISMA.csv`.

Ronde 1 berangkat dari masalah yang ditemukan saat replikasi untuk mencari komponen solusinya. Ronde 2 mencari paper yang menggabungkan komponen tersebut menjadi model utuh. Rincian keputusan untuk setiap artikel tersimpan di `hasil_filtering_PRISMA.csv`.

---

## Alur Proses: Akses Scopus, Ekspor CSV, hingga Filtering di Claude Code

1. **Akses Scopus & Pencarian dengan Kueri (2 Desember 2026):**
   Pencarian dilakukan pada basis data **Scopus** menggunakan 6 kombinasi kueri berikut (dibatasi artikel berbahasa Inggris untuk rentang publikasi terkini):

   - **Kueri 1 (Residual MLP / ResNet / Skip Connection untuk IDS):**
     ```text
     TITLE-ABS-KEY ( ( "residual MLP" OR "ResMLP" OR "residual multilayer perceptron" OR "residual network" OR "ResNet" OR "skip connection" ) AND ( "intrusion detection" OR "network anomaly detection" ) ) AND PUBYEAR > 2018 AND PUBYEAR < 2027 AND LANGUAGE ( english )
     ```
   - **Kueri 2 (Deep Learning Tabular — MLP / ResNet vs Gradient Boosting & Regularisasi):**
     ```text
     TITLE-ABS-KEY ( ( "tabular data" OR "tabular learning" ) AND ( "MLP" OR "multilayer perceptron" OR "ResNet" OR "residual network" ) AND ( "deep learning" OR "neural network" ) AND ( "benchmark" OR "comparison" OR "gradient boosting" OR "regularization" ) ) AND PUBYEAR > 2018 AND PUBYEAR < 2027 AND LANGUAGE ( english )
     ```
   - **Kueri 3 (CNN-BiGRU / BiGRU untuk IDS):**
     ```text
     TITLE-ABS-KEY ( ( "CNN-BiGRU" OR "CNN-GRU" OR "BiGRU" OR "bidirectional GRU" OR "bidirectional gated recurrent unit" ) AND ( "intrusion detection" OR "network anomaly detection" ) ) AND PUBYEAR > 2018 AND PUBYEAR < 2027 AND LANGUAGE ( english )
     ```
   - **Kueri 4 (NSL-KDD dengan BiGRU / Residual / MLP):**
     ```text
     TITLE-ABS-KEY ( "NSL-KDD" AND ( "BiGRU" OR "CNN-GRU" OR "bidirectional GRU" OR "residual" OR "ResNet" OR "MLP" OR "multilayer perceptron" ) ) AND PUBYEAR > 2018 AND PUBYEAR < 2027 AND LANGUAGE ( english )
     ```
   - **Kueri 5 (Arsitektur Gabungan CNN-BiGRU untuk IDS):**
     ```text
     TITLE-ABS-KEY ( ( "CNN-BiGRU" OR "CNN BiGRU" OR "BiGRU-CNN" OR ( "CNN" AND "BiGRU" ) ) AND "intrusion detection" )
     ```
   - **Kueri 6 (Arsitektur ResMLP / Residual MLP untuk IDS & Trafik Jaringan):**
     ```text
     TITLE-ABS-KEY ( ( "ResMLP" OR "Res-MLP" OR "residual MLP" OR "residual multilayer perceptron" OR "residual multi-layer perceptron" ) AND ( "intrusion detection" OR "network traffic" OR "anomaly detection" ) )
     ```

2. **Ekspor Hasil ke CSV (2 Desember 2026):**
   Hasil pencarian Scopus diekspor ke dalam **9 berkas CSV** bertanggal `2026-12-02` pada folder `paper/4_filtering solusi/` — terdiri dari **5 berkas ekspor untuk Ronde 1** (35 rekaman) dan **4 berkas ekspor untuk Ronde 2** (21 rekaman), total 56 rekaman mentah.

3. **Proses Filtering di Claude Code Terminal Lokal (Aliza Nurfitrian M., 2 Desember 2026 pukul 10.42 WIB):**
   - Seluruh 9 berkas CSV dibaca dan digabungkan melalui **Claude Code di terminal lokal**.
   - Dilakukan penghapusan duplikat otomatis (Ronde 1: 35 → 25 rekaman unik; Ronde 2: 21 → 18 rekaman unik).
   - Dilakukan *screening* judul dan abstrak serta penilaian *eligibility* terhadap masalah P1–P3 berdasarkan kriteria inklusi dan eksklusi di bawah.
   - Hasil akhir berupa **14 paper terpilih** (7 paper komponen dari Ronde 1 dan 7 paper model dari Ronde 2) beserta alasan penerimaan/penolakan seluruh 43 rekaman unik disimpan ke `hasil_filtering_PRISMA.csv` dan dirangkum dalam dokumen ini.

---

## Masalah dari Replikasi yang Menjadi Titik Awal

| Kode | Masalah | Bukti di eksperimen |
|---|---|---|
| P1 | RNN sigmoid biasa sulit dilatih (*vanishing gradient*) | RNN-IDS replikasi 77,91% (biner) |
| P2 | *Overfitting* karena tanpa regularisasi | Akurasi latih 99,17% dan akurasi uji 77,91% |
| P3 | Kelas langka sulit dideteksi | DR R2L 8,84% (5 kelas) |

## Kriteria Seleksi

- **Screening (judul dan abstrak):** paper IDS atau data tabel yang inti solusinya berbasis CNN + recurrent atau jaringan MLP. Paper di luar IDS dan data tabel, serta solusi yang intinya GNN, Transformer, GAN, LLM, atau ensemble ML klasik, dikeluarkan.
- **Eligibility:** data berupa koneksi jaringan atau data tabel, dan komponennya menjawab P1, P2, atau P3. Paper yang intinya framework lain (blockchain, attention multi-modul) atau residualnya bukan di MLP dikeluarkan.

## Alur PRISMA

```text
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

## Dari Masalah Sampai Terpilih Model

**Langkah 1: masalah RNN (P1) mengarah ke CNN + GRU dua arah.**
Ronde 1 menemukan tiga komponen yang menjawab P1. GRU mengatasi *vanishing gradient* (Zulfiqar dkk. 2024, Chitty & Sathyanarayana 2024). CNN mengambil pola lokal antar fitur (Zulfiqar dkk. 2024, Zhang dkk. 2026). Lapisan dua arah (*bidirectional*) memperkuat pembacaan pola (Zhang dkk. 2026).

**Langkah 2: gabungan komponen itu adalah CNN-BiGRU (Usulan 1).**
Ronde 2 menunjukkan gabungan CNN dan BiGRU banyak dipakai untuk IDS (Wang dkk. 2026, Mahdi & Hoomod 2026 pada NSL-KDD, Liu dkk. 2026, V. A. & V. P. 2026). Karena itu CNN-BiGRU dipilih sebagai usulan pertama.

**Langkah 3: hasil eksperimen CNN-BiGRU tidak lebih baik dari replikasi.**
CNN-BiGRU mencapai 77,87% (biner) dan 74,68% (5 kelas). NSL-KDD adalah data tabel yang urutan kolomnya tidak bermakna, sehingga konvolusi dan pembacaan urutan kurang berguna.

**Langkah 4: masalah overfitting (P2) dan data tabel mengarah ke MLP residual.**
Ronde 1 menemukan *skip connection* dan dropout (Folino dkk. 2021), BatchNorm, Dropout, dan *early stopping* (Sharma dkk. 2026), serta MLP pada NSL-KDD (Kamal & Mashaly 2026). Ronde 2 menunjukkan MLP residual dipakai untuk data tabel keamanan siber (Tejada & Gerardo 2026) dan IDS (Almarri 2027), serta bersaing dengan Gradient Boosting pada data tabel (Azarvand dkk. 2026).

**Langkah 5: gabungan komponen itu adalah ResMLP (Usulan 2).**
ResMLP terdiri dari blok Linear, BatchNorm, GELU, dan Dropout yang dihubungkan dengan *skip connection*. ResMLP mencapai 80,84 ± 0,62% (biner) dan 78,46 ± 0,81% (5 kelas).

**Pendukung lain.** *Class weight* untuk P3 didukung oleh Zhang dkk. 2026, Folino dkk. 2021, Sharma dkk. 2026, dan Kamal & Mashaly 2026. Pemangkasan fitur 122 menjadi 115 didukung oleh Al-Slivani dkk. 2026 dan Liu dkk. 2026.


