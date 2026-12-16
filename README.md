# Replikasi dan Pengembangan RNN-IDS pada Dataset NSL-KDD

**Tugas Besar Mata Kuliah Pembelajaran Mendalam — Kelompok 6**
1. Fahlrahman Fitra Arsil (201012610007)
2. Aliza Nurfitrian Meizahara (201012610012)
3. Faridz Ramadhan Kampi (201012610032)

**Dosen Pengampu:**
1. Dr. Inung Wijayanto, S.T., M.T.
2. Dr. Nur Ibrahim, S.T., M.T.
3. Dr. Suci Aulia, S.T., M.T.

---

## Ringkasan Proyek

Repositori ini berisi kode, hasil eksperimen, dan dokumentasi tugas besar deteksi intrusi jaringan pada dataset **NSL-KDD** untuk dua skenario klasifikasi:
- **Biner (2 kelas):** membedakan lalu lintas Normal dan Serangan (Anomaly).
- **Multikelas (5 kelas):** membedakan lalu lintas Normal, DoS, Probe, R2L, dan U2R.

Semua model dievaluasi dengan metrik yang sama seperti di paper utama, yaitu akurasi (**AC**), *detection rate* (**DR**), dan *false positive rate* (**FPR**). Secara garis besar, ada tiga hal utama yang kami kerjakan di notebook [TUBES_DL.ipynb](TUBES_DL.ipynb):

1. **Replikasi RNN-IDS (Yin dkk., 2017)** secara jujur tanpa kebocoran data pada pembagian resmi KDDTrain+ dan KDDTest+ (termasuk KDDTest-21), lengkap dengan pembanding ML klasik.
2. **Pengembangan metode usulan** melalui dua arsitektur — **CNN_BiGRU_IDS** dan **ResMLP_IDS** — disertai pemangkasan 7 fitur konstan/kembar (122 menjadi 115 fitur), pemisahan data validasi dari KDDTrain+, pembobotan kelas langka, serta evaluasi 5 *random seed*.
3. **Perbandingan dengan dua paper terbitan 2026** (Jain dkk., 2026 dan Kumar dkk., 2026), ditambah pembuktian langsung Protocol-A vs Protocol-B, uji ablasi panjang sekuens, pengukuran bias pemilihan *hyperparameter* di data uji, dan uji statistik McNemar.

---

## Struktur Folder

```text
.
├── archive/                                 # Dataset NSL-KDD (KDDTrain+.txt, KDDTest+.txt, KDDTest-21.txt)
├── paper/                                   # Paper acuan utama (Yin dkk., 2017)
├── paper perbandingan/                      # Dua paper pembanding 2026 (Jain dkk. & Kumar dkk.)
├── outputs/                                 # 17 tabel .csv hasil eksperimen + grafik 7_grafik_perbandingan.png
├── TUBES_DL.ipynb                           # Notebook utama (100 sel, 27 sel kode lengkap dengan hasil dan analisis)
├── Panduan_Tugas_Besar_Ganjil_2627.pdf
├── .gitignore
└── README.md
```

---

## Dataset NSL-KDD

Dataset yang dipakai adalah **NSL-KDD** dari Canadian Institute for Cybersecurity, University of New Brunswick (https://www.unb.ca/cic/datasets/nsl.html; Tavallaee dkk., 2009). Kami membaca versi file .txt (bukan .arff) karena file .txt memuat nama serangan spesifik untuk klasifikasi 5 kelas.

- **KDDTrain+.txt (125.973 baris):** data latih utama, terdiri dari Normal (67.343), DoS (45.927), Probe (11.656), R2L (995), dan U2R (52), mencakup 22 jenis serangan.
- **KDDTest+.txt (22.544 baris):** data uji resmi yang memuat **17 jenis serangan baru** (3.750 baris atau 16,63%) yang tidak ada di data latih.
  - Pemetaan standar: Normal 9.711, DoS 7.460, Probe 2.421, R2L 2.885, U2R 67.
  - Pemetaan gaya paper Yin (Bagian 6.2): Normal 9.711, DoS 7.458, Probe 2.421, R2L 2.754, U2R 200 (cocok 100% dengan Tabel 1 paper).
- **KDDTest-21.txt (11.850 baris):** subset uji yang lebih sulit dari KDDTest+ karena sampel mudah (difficulty_level == 21) dibuang; 81,84% isinya berupa serangan.

---

## Spesifikasi Lingkungan & Cara Menjalankan

Eksperimen dijalankan di Windows menggunakan GPU NVIDIA GeForce RTX 3070 Laptop GPU dengan versi library berikut:
- Python 3.14.8
- PyTorch 2.11.0+cu128 (CUDA aktif)
- pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, scipy 1.18.1
- matplotlib 3.11.2, seaborn 0.13.2, ipykernel 7.4.0

Langkah menjalankan ulang dari awal di PowerShell:

```powershell
# 1. Buat dan aktifkan virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instal library yang dibutuhkan
python -m pip install --upgrade pip
python -m pip install ipykernel pandas scikit-learn scipy matplotlib seaborn
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

*(Jika tidak memakai GPU NVIDIA/CUDA, cukup jalankan perintah python -m pip install torch.)*

Setelah itu, buka **TUBES_DL.ipynb** di VS Code atau Jupyter Lab, pilih kernel **.venv**, lalu jalankan sel secara berurutan. Menjalankan seluruh notebook dari awal sampai akhir memakan waktu sekitar 1–2 jam karena ada pengujian 5 seed dan uji ablasi. Seluruh tabel hasil (.csv) dan grafik (.png) sudah tersimpan siap pakai di folder **outputs/**.

---

## Ringkasan Hasil Eksperimen

### 1. Klasifikasi Biner (Normal vs Anomaly)

| Cara Uji | Sumber / Tahap | Model | AC (%) | DR (%) | FPR (%) | KDDTest-21 AC (%) |
|---|---|---|---:|---:|---:|---:|
| **Protocol-B (KDDTest+)** | Paper Acuan (2017) | Yin dkk. (2017) — RNN-IDS | 83,28 | 72,95 | 3,07 | 68,55 |
| **Protocol-B (KDDTest+)** | Replikasi (sebelum usulan) | RNN-IDS (sigmoid + SGD, 122 fitur) | 77,91 | 66,76 | 7,36 | 57,97 |
| **Protocol-B (KDDTest+)** | Usulan 1 (1 seed) | CNN_BiGRU_IDS (115 fitur) | 77,87 | 66,53 | 7,15 | 57,95 |
| **Protocol-B (KDDTest+)** | **Usulan 2 (5 seed)** | **ResMLP_IDS (115 fitur)** | **80,84 ± 0,62** | **71,23 ± 0,75** | **6,47 ± 1,07** | **63,85 ± 1,24** |
| **Protocol-B (KDDTest+)** | Baseline ML (5 seed) | MLP (fixed, 128-64, Adam) | 81,31 ± 0,97 | 70,66 ± 0,44 | 4,63 ± 2,04 | 64,49 ± 1,81 |
| **Protocol-B (KDDTest+)** | Baseline ML (5 seed) | Gradient Boosting | 79,83 ± 0,41 | 66,70 ± 0,71 | 2,82 ± 0,04 | 61,63 ± 0,78 |
| **Protocol-B (KDDTest+)** | Paper Pembanding 1 (2026) | Jain dkk. (2026) — CNN–LSTM (Tabel 6) | 79,36 | 69,43 | ~7,5 | — |
| **Protocol-A (80:20 Train+)** | **Usulan 2 (5 seed)** | **ResMLP_IDS (122 fitur)** | **99,80 ± 0,02** | **99,72 ± 0,04** | **0,12 ± 0,02** | — |
| **Protocol-A (70:15:15 Train+)** | Paper Pembanding 1 (2026) | Jain dkk. (2026) — CNN–LSTM (Tabel 5) | 99,28 | 98,95 | — | — |

### 2. Klasifikasi 5-Kelas (Normal, DoS, Probe, R2L, U2R)

| Cara Uji | Sumber / Tahap | Model | AC (%) | KDDTest-21 AC (%) | DoS DR (%) | Probe DR (%) | R2L DR (%) | U2R DR (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Protocol-B (Yin map)** | Paper Acuan (2017) | Yin dkk. (2017) — RNN-IDS | 81,29 | 64,67 | 83,49 | 83,40 | 24,69 | 11,50 |
| **Protocol-B (Std / Yin)** | Replikasi (sebelum usulan) | RNN-IDS (sigmoid + SGD) | 75,26 | 53,27 | 78,97 | 74,56 | 8,84 / 9,22 | 11,94 / 4,00 |
| **Protocol-B (Std map)** | Usulan 1 (tanpa bobot) | CNN_BiGRU_IDS (122 fitur) | 74,68 | 52,45 | 74,99 | 71,29 | 1,53 | 0,00 |
| **Protocol-B (Std map)** | **Usulan 2 (5 seed)** | **ResMLP_IDS (115 fitur, tanpa bobot)** | **78,46 ± 0,81** | **59,33 ± 1,53** | **80,11 ± 2,44** | **70,93 ± 1,98** | **27,31 ± 4,50** | **36,72 ± 3,61** |
| **Protocol-B (Yin map)** | **Usulan 2 (5 seed)** | **ResMLP_IDS (pemetaan gaya Yin)** | **78,46 ± 0,81** | **59,33 ± 1,53** | — | — | **28,61 ± 4,72** | **12,30 ± 1,21** |
| **Protocol-B (Std map)** | Usulan 2b (seed 42) | ResMLP_IDS + Pembobotan Kelas | 79,20 | 60,82 | 82,73 | 72,41 | 27,35 | 44,78 |
| **Protocol-B (Std map)** | Baseline ML (5 seed) | Gradient Boosting | 78,22 ± 0,70 | 58,60 ± 1,33 | — | — | — | — |
| **Protocol-B (Std map)** | Paper Pembanding 1 (2026) | Jain dkk. (2026) — CNN–LSTM (Tabel 9) | 77,61 | — | 79,23 | 58,41 | 26,59 | 44,78 |
| **Protocol-A (80:20 Train+)** | **Usulan 2 (5 seed)** | **ResMLP_IDS (122 fitur)** | **99,82 ± 0,01** | — | — | — | — | — |
| **Protocol-A (80:20 Train+)** | Paper Pembanding 2 (2026) | Kumar dkk. (2026) — DNN / RNN | 99,96 / 99,13 | — | 99,93* | 100* | 100* | 100* |

*\*Angka per kelas pada Kumar dkk. (2026) adalah akurasi per kelas dari Gambar 3 paper mereka (bukan DR), dan eksperimen mereka hanya untuk 5 kelas.*

---

## Temuan Utama dari Eksperimen

1. **Kenapa replikasi RNN-IDS terpaut ~5–6% dari paper Yin (2017)?**
   Akurasi latih kami (99,17% biner dan 99,57% 5-kelas) sudah hampir sama persis dengan paper (99,81% dan 99,53%). Selisih di KDDTest+ dipengaruhi oleh beberapa hal: paper menulis rentang duration [0, 58329] yang nilai maksimumnya berasal dari data uji (skala gabungan), memilih pengaturan terbaik langsung dari skor KDDTest+ (uji kami di Bagian 6.6 menunjukkan tambahan semu +0,72 poin dari 4 kombinasi saja), tidak merilis kode Theano 2017 maupun detail *batch size*/inisialisasi, serta adanya 16,63% serangan baru di data uji. Kami sengaja tidak memaksa mengecilkan selisih ini dengan cara mengintip data uji agar eksperimen tetap bersih dari kebocoran data.

2. **Kenapa ResMLP_IDS lebih baik dari replikasi RNN-IDS?**
   Urutan baris NSL-KDD praktis acak (peluang dua baris bersebelahan punya label sama 0,503 vs acak 0,502 di Bagian 6.5). Uji terkontrol juga memperlihatkan bahwa mengaktifkan rekurensi hanya menambah +0,59 poin, sedangkan beralih ke aktivasi ReLU dan optimizer Adam langsung menambah +4,42 poin. ResMLP_IDS mengungguli replikasi RNN-IDS secara signifikan (uji McNemar p < 0,001), dan sedikit lebih tinggi atau setara dengan CNN–LSTM Jain dkk. (2026).

3. **Posisi jujur terhadap baseline ML klasik:**
   ResMLP_IDS bukan model dengan angka tertinggi di semua skenario. Pada klasifikasi biner, MLP scikit-learn yang dilatih sampai konvergen mencapai 81,31 ± 0,97% (sedikit di atas ResMLP_IDS 80,84%), sedangkan pada 5-kelas, ResMLP_IDS (78,46%) setara dengan Gradient Boosting (78,22%). Temuan utama kami justru menunjukkan bahwa pada data tabel seperti NSL-KDD, cara melatih yang baik jauh lebih menentukan daripada kerumitan arsitektur rekuren.

4. **Kenapa angka paper Kumar dkk. (2026) bisa tembus 99,9%?**
   Perbedaan 19–21 poin antara hasil KDDTest+ dan Kumar dkk. (2026) murni disebabkan oleh perbedaan cara uji. Kumar dkk. memakai split acak 80:20 dari KDDTrain+ tanpa serangan baru. Ketika ResMLP_IDS kami uji dengan cara 80:20 yang sama di Bagian 6.4, akurasinya langsung naik ke **99,80% (biner)** dan **99,82% (5-kelas)** — bahkan Decision Tree saja mencapai 99,84%.

---

## Isi Notebook (TUBES_DL.ipynb)

| Bagian | Pembahasan |
|---|---|
| **Pengantar** | Identitas kelompok, ringkasan berkas NSL-KDD, dan penjelasan 5 kelas lalu lintas |
| **0** | Persiapan library dan cek GPU CUDA |
| **1 (1.1–1.4)** | EDA: jumlah sampel, ketimpangan kelas, fitur teks, rentang ekstrem, outlier, fitur kembar, dan 17 serangan baru |
| **2** | Preprocessing sesuai paper: log10(x+1), One-Hot Encoding (41 menjadi 122 fitur), dan MinMaxScaler hanya di KDDTrain+ |
| **3 (3.1–3.5)** | Replikasi RNN-IDS biner & 5-kelas, pembanding 5 ML klasik, serta evaluasi kebocoran data dan overfitting |
| **4 (4.1–4.4)** | Metode usulan: pemangkasan ke 115 fitur, CNN_BiGRU_IDS, pembobotan kelas langka, dan ResMLP_IDS |
| **5** | Ringkasan dua paper pembanding 2026 (Jain dkk. dan Kumar dkk.) |
| **6 (6.0–6.7)** | Pengujian 5 seed (7 baseline ML + ResMLP_IDS), pemetaan gaya Yin, Protocol-A 80:20, ablasi seq_len, uji bias hyperparameter, dan uji McNemar |
| **7 (7.1–7.2B)** | Tabel gabungan akhir, tabel sebelum vs sesudah usulan, grafik 3 panel, dan analisis lengkap penyebab perbedaan akurasi |
| **8** | Kesimpulan, keterbatasan, daftar file di outputs/, dan pernyataan penggunaan AI generatif |

---

## Referensi

- **Paper Acuan:** C. Yin, Y. Zhu, J. Fei, dan X. He, *"A Deep Learning Approach for Intrusion Detection Using Recurrent Neural Networks,"* IEEE Access, vol. 5, hlm. 21954–21961, 2017. DOI: 10.1109/ACCESS.2017.2762418.
- **Paper Pembanding 1:** V. Jain dkk., *"Optimizing intrusion detection using a hybrid CNN LSTM deep learning framework on the NSL KDD dataset,"* Discover Computing, vol. 29:194, 2026. DOI: 10.1007/s10791-026-10056-6.
- **Paper Pembanding 2:** L. K. Suresh Kumar dkk., *"Anomaly-based intrusion detection on benchmark datasets for network security: a comprehensive evaluation,"* Scientific Reports, 16:8507, 2026. DOI: 10.1038/s41598-026-38317-w.
