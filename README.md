# Network Intrusion Detection Using Deep Learning (NSL-KDD)
**Replication & Improvement of Yin et al. (2017) — *RNN-IDS***

Repositori ini berisi implementasi **Tugas Besar Mata Kuliah Pembelajaran Mendalam** untuk melakukan:
1. **Replikasi** metode *Recurrent Neural Network* (**RNN-IDS**) dari paper acuan **Yin et al. (2017)** pada tugas **Deteksi Intrusi Jaringan** (klasifikasi **Biner** dan **5-Kelas**) dengan metrik **Accuracy (AC)**, **Detection Rate (DR / TPR)**, dan **False Positive Rate (FPR)**.
2. **Pengembangan Metode Usulan** (**`CNN_BiGRU_IDS`** dan **`ResMLP_IDS`**) disertai reduksi fitur ($122 \rightarrow 115$ fitur), *stratified validation split* bebas *data leakage*, penanganan *class imbalance* (*Smoothed Class Weights*), serta evaluasi ketat **5 *random seed***.
3. **Perbandingan Literatur (2026)** terhadap **Jain et al. (2026)** (*Discover Computing*, Springer) dan **Kumar et al. (2026)** (*Scientific Reports*, Nature), dilengkapi uji **Protocol-A vs Protocol-B**, **ablasi `seq_len`**, **audit bias hyperparameter**, dan **uji signifikansi McNemar**.

---

## Struktur Repositori
```text
.
├── archive/                                 # Dataset NSL-KDD (KDDTrain+.txt, KDDTest+.txt, KDDTest-21.txt)
├── paper perbandingan/                      # Paper pembanding terbitan 2026 (Jain et al., 2026 & Kumar et al., 2026)
├── update/
│   ├── Tubes_RNN_IDS.ipynb                  # Notebook final (86 cell, 27 code cell, lengkap dengan analisis & uji statistik)
│   ├── outputs/                             # 17 tabel .csv hasil eksperimen + 7_grafik_perbandingan.png
│   └── README.md                            # Dokumentasi ini
├── A_Deep_Learning_Approach_for_Intrusion_Detection_Using_Recurrent_Neural_Networks.pdf
├── Panduan_Tugas_Besar_Ganjil_2627.pdf
└── .gitignore
```

---

## Sumber Dataset & Kategori Serangan
- **Nama Dataset:** NSL-KDD (*Network Security Laboratory — Knowledge Discovery and Data Mining*)
- **Sumber Resmi:** Canadian Institute for Cybersecurity (CIC), University of New Brunswick (UNB) — https://www.unb.ca/cic/datasets/nsl.html (Tavallaee et al., 2009; mirror publik juga tersedia di Kaggle `kaggle.com/datasets/hassan06/nslkdd`).
- **Pembagian Data (mengikuti Tabel 1 paper acuan):**
  - `archive/KDDTrain+.txt`: **125.973** sampel (Normal: 67.343, DoS: 45.927, Probe: 11.656, R2L: 995, U2R: 52) — berisi 22 jenis serangan.
  - `archive/KDDTest+.txt`: **22.544** sampel — memuat **17 *unseen attacks*** (3.750 baris / 16,63%) yang tidak muncul di `KDDTrain+`.
    - *Pemetaan standar:* Normal 9.711, DoS 7.460, Probe 2.421, R2L 2.885, U2R 67.
    - *Pemetaan gaya Yin (Bagian 6.2):* Normal 9.711, DoS 7.458, Probe 2.421, R2L 2.754, U2R 200 (**cocok 100% Tabel 1 paper**).
  - `archive/KDDTest-21.txt`: **11.850** sampel — subset sulit dari `KDDTest+` yang membuang sampel mudah (`difficulty_level == 21`; 81,84% isinya serangan).

---

## Versi Library & Environment
Eksperimen dijalankan pada environment berikut (GPU: NVIDIA GeForce RTX 3070 Laptop GPU):
- **Python:** `3.14.8`
- **PyTorch:** `2.11.0+cu128` (CUDA enabled)
- **pandas:** `3.1.2`
- **scikit-learn:** `1.9.1`
- **numpy:** `2.5.5`
- **scipy:** `1.18.1`
- **matplotlib:** `3.11.2`
- **seaborn:** `0.13.2`
- **ipykernel:** `7.4.0`

---

## Cara Menjalankan dari Awal

1. **Clone / buka folder proyek** di terminal (PowerShell):
   ```powershell
   git clone <URL_REPO_KAMU>
   cd <NAMA_FOLDER_REPO>
   ```

2. **Buat dan aktifkan virtual environment (`.venv`):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Instal seluruh dependensi:**
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install ipykernel pandas scikit-learn scipy matplotlib seaborn
   python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```
   *(Jika menjalankan tanpa GPU NVIDIA/CUDA, gunakan `python -m pip install torch`.)*

4. **Jalankan Notebook:**
   - Buka `update/Tubes_RNN_IDS.ipynb` di VS Code atau Jupyter Lab.
   - Pilih kernel **`.venv`**.
   - Klik **Run All** (membutuhkan ~1–2 jam di GPU RTX 3070 karena mencakup evaluasi multi-seed 5× dan uji ablasi; seluruh hasil `.csv` & `.png` sudah tersimpan di `update/outputs/`).

---

## Ringkasan Hasil Utama (Multi-Seed `n = 5` & Perbandingan Protokol)

### 1. Klasifikasi Biner (`Normal` vs `Anomaly`)
| Protokol | Sumber / Tahap | Model | AC (%) | DR (%) | FPR (%) | KDDTest-21 AC (%) |
|---|---|---|---:|---:|---:|---:|
| **B (`KDDTest+`)** | Paper Acuan (2017) | Yin et al. (2017) — RNN-IDS | 83.28 | 72.95 | 3.07 | 68.55 |
| **B (`KDDTest+`)** | Sebelum Usulan (Replikasi) | RNN-IDS (`sigmoid + SGD`, 122 fitur) | 77.91 | 66.76 | 7.36 | 57.97 |
| **B (`KDDTest+`)** | Sesudah Usulan 1 (1 seed) | `CNN_BiGRU_IDS` (115 fitur) | 77.87 | 66.53 | 7.15 | 57.95 |
| **B (`KDDTest+`)** | **Sesudah Usulan 2 (5 seed)** | **`ResMLP_IDS` (115 fitur)** | **80.84 ± 0.62** | **71.23 ± 0.75** | **6.47 ± 1.07** | **63.85 ± 1.24** |
| **B (`KDDTest+`)** | Baseline ML (5 seed) | `MLP (fixed, 128-64, Adam)` | 81.31 ± 0.97 | 70.66 ± 0.44 | 4.63 ± 2.04 | 64.49 ± 1.81 |
| **B (`KDDTest+`)** | Baseline ML (5 seed) | `Gradient Boosting` | 79.83 ± 0.41 | 66.70 ± 0.71 | 2.82 ± 0.04 | 61.63 ± 0.78 |
| **B (`KDDTest+`)** | Paper Pembanding 1 (2026) | Jain et al. (2026) — CNN–LSTM (Tabel 6) | 79.36 | 69.43 | ~7.5 | — |
| **A (80:20 `Train+`)** | **Usulan 2 (5 seed)** | **`ResMLP_IDS` (122 fitur)** | **99.80 ± 0.02** | **99.72 ± 0.04** | **0.12 ± 0.02** | — |
| **A (80:20 `Train+`)** | Paper Pembanding 1 (2026) | Jain et al. (2026) — CNN–LSTM (Tabel 5) | 99.28 | 98.95 | — | — |
| **A (80:20 `Train+`)** | Paper Pembanding 2 (2026) | Kumar et al. (2026) — DNN / RNN | 99.96 / 99.13 | 99.99 / 99.13 | 0.38 / 0.19 | — |

### 2. Klasifikasi 5-Kelas (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`)
| Protokol | Sumber / Tahap | Model | AC (%) | KDDTest-21 AC (%) | DoS DR (%) | Probe DR (%) | R2L DR (%) | U2R DR (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **B (Yin map)** | Paper Acuan (2017) | Yin et al. (2017) — RNN-IDS | 81.29 | 64.67 | 83.49 | 83.40 | 24.69 | 11.50 |
| **B (Std / Yin)** | Sebelum Usulan (Replikasi) | RNN-IDS (`sigmoid + SGD`) | 75.26 | 53.27 | 78.97 | 74.56 | 8.84 / 9.22 | 11.94 / 4.00 |
| **B (Std map)** | Sesudah Usulan 1 (NoWeight) | `CNN_BiGRU_IDS` (122 fitur) | 74.68 | 52.45 | 74.99 | 71.29 | 1.53 | 0.00 |
| **B (Std map)** | **Sesudah Usulan 2 (5 seed)** | **`ResMLP_IDS` (115 fitur, NoWeight)** | **78.46 ± 0.81** | **59.33 ± 1.53** | **80.11 ± 2.44** | **70.93 ± 1.98** | **27.31 ± 4.50** | **36.72 ± 3.61** |
| **B (Std map)** | Sesudah Usulan 2b (Seed 42) | `ResMLP_IDS + Class Weights` | 79.20 | 60.82 | 82.73 | 72.41 | 27.35 | **44.78** |
| **B (Std map)** | Baseline ML (5 seed) | `Gradient Boosting` | 78.22 ± 0.70 | 58.60 ± 1.33 | — | — | — | — |
| **B (Std map)** | Paper Pembanding 1 (2026) | Jain et al. (2026) — CNN–LSTM (Tabel 9) | 77.61 | — | 79.23 | 58.41 | 26.59 | 44.78 |
| **A (80:20 `Train+`)** | **Usulan 2 (5 seed)** | **`ResMLP_IDS` (122 fitur)** | **99.82 ± 0.01** | — | — | — | — | — |
| **A (80:20 `Train+`)** | Paper Pembanding 2 (2026) | Kumar et al. (2026) — DNN | 99.96 | — | 100 | 100 | 100 | 100 |

---

## Ringkasan Analisis Mendalam & Temuan Kunci

| Perbandingan | Selisih Akurasi | Penyebab Utama | Bukti Empiris & Sikap Metodologis |
|---|---:|---|---|
| **Replikasi `RNN-IDS` vs Paper Yin (2017)** | `-5,37%` (Biner)<br>`-6,03%` (5-Kelas) | Skala normalisasi global di paper (`duration=58.329`), bias pilih hyperparameter di test set, detail Theano tak tertulis (*batch size/init*), & 16,63% *unseen attacks*. | `Train Acc` sudah identik (`99,17%` / `99,57%`); Bagian `6.6` buktikan bias tuning (`+0,72` poin). Dipertahankan jujur tanpa *data leakage*. |
| **Usulan `ResMLP_IDS` vs Replikasi `RNN-IDS`** | `+2,93%` (Biner 5-seed)<br>`+3,20%` (5-Kelas 5-seed) | NSL-KDD bersifat tabular acak (bukan deret waktu). `ResMLP_IDS` (`GELU + AdamW + BatchNorm + Dropout + Skip`) cocok untuk data tabular dan mencegah *overfitting*. | Bagian `6.5` buktikan urutan baris acak (`0,503` vs `0,502`) & `ReLU/GELU+Adam` naikkan skor `+4,42` poin; **McNemar $p < 0,05$** ($\chi^2 = 120,525$, Bagian `6.7`). |
| **Usulan `ResMLP_IDS` vs Jain et al. (2026)** | `+1,48%` (Biner)<br>`+0,85%` (5-Kelas) | `CNN–LSTM` melakukan konvolusi/pooling sepanjang kolom tabular yang mengaburkan fitur kunci, sedangkan `ResMLP_IDS` menjaga koneksi fitur penuh (115 fitur tereduksi). | Evaluasi *apple-to-apple* pada Protocol-B (*Official `KDDTest+`*): `80,84%` vs `79,36%` (Biner) dan `78,46%` vs `77,61%` (5-Kelas). |
| **Protocol-B (`KDDTest+`) vs Kumar et al. (2026)** | `-19,0` s.d. `-21,4` poin | **Murni perbedaan protokol evaluasi:** Kumar et al. memakai split acak 80:20 dari `KDDTrain+` (*in-distribution*, 0% *unseen attacks*). | Bagian `6.4`: pada protokol 80:20 yang sama, `ResMLP_IDS` juga mencapai **`99,80%` (Biner)** & **`99,82%` (5-Kelas)** (sejajar Kumar `99,96%`). |
| **Mengapa Selisih 5–6% Replikasi Tidak Dipaksa Diperkecil?** | Bisa menyusut ke `~2–3%` | Bisa lewat `lr=0,5` / *batch size* kecil / *global scaler* (`duration=58.329`). | **Tidak dipaksakan** agar bebas *test-set peeking* & *data leakage*; perbaikan dibuktikan bersih lewat `ResMLP_IDS` (`-2,44%` Biner / `-2,83%` 5-Kelas dari paper). |

---

## Isi Notebook (`update/Tubes_RNN_IDS.ipynb`)

| Bagian | Isi |
|---|---|
| **Awal** | Ringkasan Tabel Berkas NSL-KDD & 5 Kategori Serangan |
| **0** | Persiapan lingkungan & cek GPU CUDA |
| **1 (1.1–1.4)** | EDA: distribusi kelas, fitur kategorikal, rentang ekstrem, outlier (IQR + boxplot), korelasi Pearson, fitur konstan, & 17 *unseen attacks* |
| **2** | Preprocessing sesuai paper: `log10(x+1)` + One-Hot Encoding ($41 \rightarrow 122$) + `MinMaxScaler` (*fit* hanya di `KDDTrain+`) |
| **3 (3.1–3.5)** | Replikasi `RNN-IDS` Biner & 5-Kelas + pembanding ML klasik + audit *data leakage* & *overfitting* |
| **4 (4.1–4.4)** | Metode usulan: `CNN_BiGRU_IDS` (122 vs 115 fitur, *Smoothed Class Weights*) dan `ResMLP_IDS` (khusus tabular) |
| **5** | Studi literatur 2 paper pembanding terbitan 2026 (**Jain et al., 2026** & **Kumar et al., 2026**) |
| **6 (6.0–6.7)** | Pengujian ulang ketat: 7 baseline ML (5 seed), verifikasi pemetaan Yin, `ResMLP_IDS` (5 seed), Protocol-A 80:20, ablasi `seq_len`, audit bias hyperparameter, & uji McNemar |
| **7 (7.1–7.3)** | Tabel akhir Protocol-B vs A, Tabel 7.1B Sebelum vs Sesudah Usulan + Paper, grafik 3-panel, & Matriks Analisis 7.2B |
| **8** | Kesimpulan, daftar berkas keluaran (`outputs/`), & pernyataan penggunaan AI generatif |

**Berkas Keluaran (`update/outputs/` — 18 file):**
- `6_1_ml_bin.csv`, `6_1_ml_5cls.csv` — baseline 7 ML klasik (5 seed)
- `6_2_cm_rnn_yinmap.csv` — *confusion matrix* `RNN-IDS` pemetaan gaya Yin
- `6_3_resmlp_bin_perseed.csv`, `6_3_resmlp_5cls_perseed.csv`, `6_3_resmlp_multiseed.csv` — hasil 5 seed `ResMLP_IDS`
- `6_4_protokolA_*.csv` — bukti empiris Protocol-A (80:20 `KDDTrain+`)
- `6_5_ablasi_seqlen.csv`, `6_6_grid_rnn_bersih.csv`, `6_7_mcnemar.csv` — ablasi, audit bias, & uji McNemar
- `7_tabel_akhir_biner.csv`, `7_tabel_akhir_5kelas.csv` — tabel perbandingan akhir
- `7_1b_sebelum_vs_sesudah_biner.csv`, `7_1b_sebelum_vs_sesudah_5kelas.csv` — tabel sebelum vs sesudah usulan + paper
- `7_grafik_perbandingan.png` — grafik perbandingan 3-panel untuk laporan

---

## Referensi & Atribusi
- **Paper Acuan:** C. Yin, Y. Zhu, J. Fei, and X. He, *"A Deep Learning Approach for Intrusion Detection Using Recurrent Neural Networks,"* IEEE Access, vol. 5, pp. 21954–21961, 2017. DOI: `10.1109/ACCESS.2017.2762418`.
- **Paper Pembanding 1:** V. Jain et al., *"Optimizing intrusion detection using a hybrid CNN LSTM deep learning framework on the NSL KDD dataset,"* Discover Computing, vol. 29:194, 2026. DOI: `10.1007/s10791-026-10056-6`.
- **Paper Pembanding 2:** L. K. Suresh Kumar et al., *"Anomaly-based intrusion detection on benchmark datasets for network security: a comprehensive evaluation,"* Scientific Reports, 2026. DOI: `10.1038/s41598-026-38317-w`.
- **Atribusi Kode:** Seluruh implementasi preprocessing, model (`RNN_IDS`, `CNN_BiGRU_IDS`, `ResMLP_IDS`), pelatihan multi-seed, uji ablasi, dan uji statistik McNemar ditulis menggunakan **PyTorch**, **Scikit-Learn**, dan **SciPy** berdasarkan spesifikasi algoritma pada paper acuan.
