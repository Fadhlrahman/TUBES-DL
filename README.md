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
├── paper/
│   ├── 1_replikasi/                         # Paper acuan utama (Yin dkk., 2017)
│   ├── 2_pembanding/                        # Dua paper pembanding 2026 (Jain dkk. & Kumar dkk.)
│   ├── 3_sitasi/                            # Paper sitasi pendukung
│   └── 4_filtering solusi/                  # Ekspor CSV Scopus (2 Des 2026), hasil_filtering_PRISMA.csv, & PRISMA_ringkasan.md
├── outputs/                                 # 17 tabel .csv hasil eksperimen + grafik 7_grafik_perbandingan.png
├── TUBES_DL.ipynb                           # Notebook utama (100 sel, 27 sel kode lengkap dengan hasil dan analisis)
├── Panduan_Tugas_Besar_Ganjil_2627.pdf
├── .gitignore
├── LICENSE                                  # Lisensi Apache 2.0
└── README.md
```

---

## Dataset NSL-KDD

Dataset yang dipakai adalah **NSL-KDD** (Tavallaee dkk., 2009). Kami membaca versi file .txt (bukan .arff) karena file .txt memuat nama serangan spesifik untuk klasifikasi 5 kelas.

**Letak Dataset & Sumber Unduhan:**
- **Lokasi di repositori ini:** folder **archive/** (berada di direktori utama, sejajar dengan TUBES_DL.ipynb):
  - archive/KDDTrain+.txt
  - archive/KDDTest+.txt
  - archive/KDDTest-21.txt
- **Sumber resmi (UNB CIC):** https://www.unb.ca/cic/datasets/nsl.html
- **Mirror publik (Kaggle):** https://www.kaggle.com/datasets/hassan06/nslkdd
- *(Jika mengunduh ulang secara manual, letakkan seluruh file .txt tersebut di dalam folder **archive/** di root proyek agar langsung terbaca otomatis oleh notebook.)*

**Rincian Berkas yang Digunakan:**
- **archive/KDDTrain+.txt (125.973 baris):** data latih utama, terdiri dari Normal (67.343), DoS (45.927), Probe (11.656), R2L (995), dan U2R (52), mencakup 22 jenis serangan.
- **archive/KDDTest+.txt (22.544 baris):** data uji resmi yang memuat **17 jenis serangan baru** (3.750 baris atau 16,63%) yang tidak ada di data latih.
  - Pemetaan standar: Normal 9.711, DoS 7.460, Probe 2.421, R2L 2.885, U2R 67.
  - Pemetaan gaya paper Yin (Bagian 6.2): Normal 9.711, DoS 7.458, Probe 2.421, R2L 2.754, U2R 200 (cocok 100% dengan Tabel 1 paper).
- **archive/KDDTest-21.txt (11.850 baris):** subset uji yang lebih sulit dari KDDTest+ karena sampel mudah (difficulty_level == 21) dibuang; 81,84% isinya berupa serangan.

---

## Kebutuhan Hardware, Python, & Library (Requirements)

### 1. Kebutuhan Hardware
| Komponen | Spesifikasi Uji Coba Kami | Minimum yang Disarankan |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 3070 Laptop GPU (CUDA aktif) | Opsional (bisa jalan di CPU saja, namun waktu latih jauh lebih lama) |
| **RAM** | 16 GB | Minimal 8 GB (disarankan 16 GB untuk uji multi-seed & Gradient Boosting) |
| **Penyimpanan** | SSD | Minimal 5 GB ruang kosong (untuk instalasi PyTorch CUDA, dataset, dan output) |
| **Sistem Operasi** | Windows 11 (PowerShell) | Windows 10/11, Linux, atau macOS |

### 2. Versi Python & Library yang Digunakan
Seluruh eksperimen dijalankan menggunakan **Python 3.14.8** dengan daftar library berikut:

| Library | Versi | Fungsi Utama |
|---|---|---|
| **torch (PyTorch)** | 2.11.0+cu128 | Membangun dan melatih model RNN_IDS, CNN_BiGRU_IDS, dan ResMLP_IDS di GPU CUDA |
| **pandas** | 3.1.2 | Membaca file .txt NSL-KDD, memetakan label, dan menyusun tabel hasil (.csv) |
| **numpy** | 2.5.5 | Operasi matriks dan array numerik |
| **scikit-learn** | 1.9.1 | OneHotEncoder, MinMaxScaler, StratifiedShuffleSplit, metrik evaluasi, dan 7 model ML klasik |
| **scipy** | 1.18.1 | Perhitungan uji statistik McNemar (distribusi Chi-Square) |
| **matplotlib** | 3.11.2 | Membuat grafik kurva latihan, distribusi kelas, confusion matrix, dan grafik perbandingan |
| **seaborn** | 0.13.2 | Visualisasi boxplot outlier dan heatmap korelasi fitur |
| **ipykernel** | 7.4.0 | Menjalankan kernel Python (.venv) di VS Code / Jupyter Notebook |

---

## Cara Menjalankan Proyek dari Awal

Ikuti langkah-langkah berikut di terminal **PowerShell** (Windows) untuk menjalankan ulang proyek dari awal:

### Langkah 1 — Unduh / Clone Repositori & Cek Dataset
```powershell
git clone https://github.com/Fadhlrahman/TUBES-DL.git
cd TUBES-DL
```
Pastikan di dalam folder **archive/** sudah tersedia tiga file utama: **KDDTrain+.txt**, **KDDTest+.txt**, dan **KDDTest-21.txt**.

### Langkah 2 — Buat dan Aktifkan Virtual Environment (.venv)
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```
*(Jika menggunakan Linux/macOS, aktifkan dengan perintah source .venv/bin/activate.)*

### Langkah 3 — Instal Semua Library yang Dibutuhkan
Untuk komputer dengan **GPU NVIDIA (CUDA 12.8)**:
```powershell
python -m pip install --upgrade pip
python -m pip install ipykernel pandas numpy scikit-learn scipy matplotlib seaborn
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```
Jika menjalankan **tanpa GPU NVIDIA (CPU saja)**, ganti baris instalasi PyTorch terakhir menjadi:
```powershell
python -m pip install torch
```

### Langkah 4 — Verifikasi Environment & GPU (Opsional)
```powershell
python -c "import torch, pandas, sklearn; print('PyTorch:', torch.__version__, '| CUDA aktif:', torch.cuda.is_available())"
```

### Langkah 5 — Jalankan Notebook
1. Buka file **TUBES_DL.ipynb** menggunakan VS Code (dengan ekstensi Jupyter) atau Jupyter Lab.
2. Pilih kernel Python yang mengarah ke **.venv**.
3. Jalankan seluruh sel secara berurutan dari atas ke bawah (**Run All**).

**Catatan waktu eksekusi:**
- Menjalankan seluruh 27 sel kode dari awal sampai akhir memakan waktu sekitar **1–2 jam** di GPU RTX 3070 (karena mencakup replikasi 100/80 epoch, evaluasi 5 seed untuk 7 baseline ML + ResMLP, Protocol-A 80:20, dan uji ablasi).
- Jika hanya ingin melihat hasil tanpa melatih ulang, seluruh output sudah tersimpan lengkap di dalam **TUBES_DL.ipynb** serta diekspor ke folder **outputs/** (17 file .csv dan 1 grafik .png).

---

## Mengenal Metode Usulan: ResMLP_IDS vs RNN-IDS

**Apa itu ResMLP?**
ResMLP adalah singkatan dari *Residual Multilayer Perceptron*, yaitu pengembangan modern dari jaringan saraf MLP biasa yang ditambah *skip connection* (jalan pintas seperti pada ResNet). Arsitektur ini memang dirancang agar stabil dan kuat membaca pola pada data berbentuk tabel seperti NSL-KDD.

**Bagaimana cara kerja ResMLP_IDS?**
1. **Input 1 baris sekaligus:** model langsung membaca seluruh 115 fitur dari satu koneksi jaringan secara bersamaan (tidak dipotong menjadi urutan waktu).
2. **Proyeksi awal:** 115 fitur dipetakan ke lapisan tersembunyi (*hidden layer*) agar siap diolah.
3. **Blok Residual (*ResBlock*):** di dalam tiap blok, data melewati Linear → BatchNorm1d → GELU → Dropout. Hasil olahan blok tersebut lalu dijumlahkan kembali dengan input awal bloknya (y = F(x) + x). Jalan pintas ini menjaga agar informasi fitur asli tidak hilang dan gradien saat latihan mengalir lancar tanpa mengecil habis (*vanishing gradient*).
4. **Lapisan output dan cara latih modern:** menghasilkan prediksi 2 kelas atau 5 kelas, dilatih menggunakan optimizer AdamW, *label smoothing*, dan *early stopping* dari data validasi untuk menahan *overfitting*.

**Perbedaan utama ResMLP_IDS dengan RNN-IDS (Yin dkk., 2017):**

| Aspek | RNN-IDS (Replikasi) | ResMLP_IDS (Usulan) |
| :--- | :--- | :--- |
| **Cara kerja dasar** | Berulang (*recurrent*): membawa memori (*hidden state*) dari baris sebelumnya ke baris berikutnya (seq_len=10). | Lurus (*feedforward*): mengolah setiap baris (115 fitur) secara mandiri dan paralel tanpa memori antar-baris. |
| **Cocok untuk data** | Data berurutan seperti teks, audio, atau deret waktu. | Data tabel dengan baris independen seperti NSL-KDD. |
| **Aktivasi & Optimizer** | Sigmoid + SGD (lebih lambat dan rentan *vanishing gradient*). | GELU + AdamW (lebih cepat stabil dan mudah konvergen). |
| **Pencegah overfitting** | Tidak ada. | BatchNorm1d, Dropout, Weight Decay, Label Smoothing, dan Early Stopping. |
| **Hasil di KDDTest+** | Biner: 77,91% \| 5-Kelas: 75,26% | Biner: 80,84 ± 0,62% \| 5-Kelas: 78,46 ± 0,81% (McNemar p < 0,001). |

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

## Penyaringan Literatur Solusi (PRISMA)

Untuk mendokumentasikan dasar literatur dari model usulan (**CNN-BiGRU** dan **ResMLP**), kami melakukan pencarian literatur di **Scopus** dalam dua ronde pada **2 Desember 2026** menggunakan 6 kombinasi kueri yang menghasilkan **9 berkas ekspor CSV** (56 rekaman mentah: 35 rekaman di Ronde 1 dan 21 rekaman di Ronde 2).

Proses penyaringan (*deduplikasi*, *screening* judul/abstrak, dan penilaian *eligibility*) dijalankan secara lokal menggunakan **Claude Code di terminal lokal milik Aliza Nurfitrian M.** (diperbarui pada **2 Desember 2026 pukul 10.42 WIB**). Karena dijalankan di terminal lokal, riwayat percakapan tidak memiliki tautan berbagi (*share link*), sehingga seluruh alur pencarian, 6 kueri Scopus, diagram PRISMA, dan rincian keputusan untuk seluruh artikel (menghasilkan **14 paper terpilih**) didokumentasikan lengkap pada:
- [paper/4_filtering solusi/PRISMA_ringkasan.md](paper/4_filtering%20solusi/PRISMA_ringkasan.md)
- [paper/4_filtering solusi/hasil_filtering_PRISMA.csv](paper/4_filtering%20solusi/hasil_filtering_PRISMA.csv)

---

## Referensi

- **Paper Acuan:** C. Yin, Y. Zhu, J. Fei, dan X. He, *"A Deep Learning Approach for Intrusion Detection Using Recurrent Neural Networks,"* IEEE Access, vol. 5, hlm. 21954–21961, 2017. DOI: 10.1109/ACCESS.2017.2762418.
- **Paper Pembanding 1:** V. Jain dkk., *"Optimizing intrusion detection using a hybrid CNN LSTM deep learning framework on the NSL KDD dataset,"* Discover Computing, vol. 29:194, 2026. DOI: 10.1007/s10791-026-10056-6.
- **Paper Pembanding 2:** L. K. Suresh Kumar dkk., *"Anomaly-based intrusion detection on benchmark datasets for network security: a comprehensive evaluation,"* Scientific Reports, 16:8507, 2026. DOI: 10.1038/s41598-026-38317-w.

---

## Lisensi

Kode dan dokumentasi pada repositori ini dilisensikan di bawah **Apache License 2.0** — lihat berkas [LICENSE](LICENSE) untuk rincian lengkapnya.

Dataset **NSL-KDD** tetap tunduk pada atribusi pemilik aslinya (Canadian Institute for Cybersecurity, University of New Brunswick — Tavallaee dkk., 2009), dan seluruh paper referensi tetap menjadi hak cipta penerbit masing-masing.
