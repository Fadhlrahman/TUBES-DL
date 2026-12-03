# Network Intrusion Detection Using Deep Learning (NSL-KDD)
**Replication & Improvement of Yin et al. (2017) — *RNN-IDS***

Repositori ini berisi implementasi **Tugas Besar Mata Kuliah Pembelajaran Mendalam** untuk melakukan:
1. **Replikasi** metode *Recurrent Neural Network* (**RNN-IDS**) dari paper acuan **Yin et al. (2017)** pada tugas **Deteksi Intrusi Jaringan** (klasifikasi **Biner** dan **5-Kelas**) dengan metrik **Accuracy (AC)**, **Detection Rate (DR / TPR)**, dan **False Positive Rate (FPR)**.
2. **Pengembangan Metode Usulan** (**`CNN_BiGRU_IDS`** dan **`ResMLP_IDS`**) disertai reduksi fitur ($122 \rightarrow 115$ fitur), *stratified validation split* bebas *data leakage*, dan penanganan *class imbalance* (*Smoothed Class Weights*).
3. **Perbandingan Literatur (2026)** terhadap **Jain et al. (2026)** (*Discover Computing*, Springer) dan **Kumar et al. (2026)** (*Scientific Reports*, Nature).

---

## Struktur Repositori
```text
.
├── archive/                                 # Dataset NSL-KDD (KDDTrain+.txt, KDDTest+.txt, KDDTest-21.txt)
├── paper perbandingan/                      # Paper pembanding terbitan 2026 (Jain et al., 2026 & Kumar et al., 2026)
├── Tubes_RNN_IDS.ipynb                      # Notebook utama (EDA, Preprocessing, Replikasi, Usulan, Perbandingan)
├── A_Deep_Learning_Approach_for_Intrusion_Detection_Using_Recurrent_Neural_Networks.pdf
├── Panduan_Tugas_Besar_Ganjil_2627.pdf
├── .gitignore
└── README.md
```

---

## Sumber Dataset
- **Nama Dataset:** NSL-KDD (*Network Security Laboratory — Knowledge Discovery and Data Mining*)
- **Sumber Resmi:** Canadian Institute for Cybersecurity (CIC), University of New Brunswick (UNB) — https://www.unb.ca/cic/datasets/nsl.html (Tavallaee et al., 2009).
- **Pembagian Data (mengikuti paper acuan):**
  - `archive/KDDTrain+.txt`: **125.973** sampel (Normal: 67.343, DoS: 45.927, Probe: 11.656, R2L: 995, U2R: 52)
  - `archive/KDDTest+.txt`: **22.544** sampel (Normal: 9.711, DoS: 7.460, Probe: 2.421, R2L: 2.885, U2R: 67)
  - `archive/KDDTest-21.txt`: **11.850** sampel (subset uji tingkat kesulitan tinggi)

---

## Versi Library & Environment
Eksperimen dijalankan pada environment berikut (GPU: NVIDIA GeForce RTX 3070 Laptop GPU):
- **Python:** `3.14.8`
- **PyTorch:** `2.11.0+cu128` (CUDA enabled)
- **pandas:** `3.1.2`
- **scikit-learn:** `1.9.1`
- **numpy:** `2.5.5`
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
   python -m pip install ipykernel pandas scikit-learn matplotlib seaborn
   python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```
   *(Jika menjalankan tanpa GPU NVIDIA/CUDA, gunakan `python -m pip install torch`.)*

4. **Jalankan Notebook:**
   - Buka `Tubes_RNN_IDS.ipynb` di VS Code atau Jupyter Lab.
   - Pilih kernel **`.venv`**.
   - Klik **Run All** untuk menjalankan seluruh tahapan secara berurutan (EDA $\rightarrow$ Preprocessing $\rightarrow$ Replikasi RNN-IDS & ML Klasik $\rightarrow$ Usulan `CNN_BiGRU_IDS` & `ResMLP_IDS` $\rightarrow$ Tabel & Grafik Perbandingan).

---

## Ringkasan Hasil Utama (Official `KDDTest+`)

### 1. Klasifikasi Biner (`Normal` vs `Anomaly`)
| Model | Protokol Uji | AC (%) | DR (%) | FPR (%) | KDDTest-21 AC (%) |
|---|---|---:|---:|---:|---:|
| Yin et al. (2017) — RNN-IDS (Paper) | Official `KDDTest+` | 83.28 | 72.95 | 3.07 | 68.55 |
| RNN-IDS (Replikasi) | Official `KDDTest+` | 77.91 | 66.76 | 7.36 | 57.97 |
| `CNN_BiGRU_IDS` (Usulan 1, 115 fitur) | Official `KDDTest+` | 77.97 | 66.69 | 7.13 | 58.16 |
| **`ResMLP_IDS` (Usulan 2, 115 fitur)** | Official `KDDTest+` | **79.84** | **70.47** | 7.77 | **61.84** |
| Jain et al. (2026) — CNN–LSTM (Tabel 6) | Official `KDDTest+` | 79.36 | 69.43 | — | — |

### 2. Klasifikasi 5-Kelas (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`)
| Model | Protokol Uji | AC (%) | DoS DR (%) | Probe DR (%) | R2L DR (%) | U2R DR (%) |
|---|---|---:|---:|---:|---:|---:|
| Yin et al. (2017) — RNN-IDS (Paper) | Official `KDDTest+` | 81.29 | 83.49 | 83.40 | 24.69 | 11.50 |
| RNN-IDS (Replikasi) | Official `KDDTest+` | 75.26 | 78.97 | 74.56 | 8.84 | 11.94 |
| `CNN_BiGRU_IDS` (Usulan 1, NoWeight) | Official `KDDTest+` | 75.07 | 75.39 | 69.27 | 5.62 | 0.00 |
| **`ResMLP_IDS` (Usulan 2, NoWeight)** | Official `KDDTest+` | **79.81** | **82.61** | **70.47** | **31.23** | 37.31 |
| `ResMLP_IDS` (Usulan 2b, Weighted) | Official `KDDTest+` | 79.20 | 82.73 | 72.41 | 27.35 | **44.78** |
| Jain et al. (2026) — CNN–LSTM (Tabel 9) | Official `KDDTest+` | 77.61 | 79.23 | 58.41 | 26.59 | 44.78 |
| Kumar et al. (2026) — DNN *(in-dist.)* | 80:20 `KDDTrain+` | 99.96 | — | — | — | — |
| Kumar et al. (2026) — RNN *(in-dist.)* | 80:20 `KDDTrain+` | 99.13 | — | — | — | — |

---

## Referensi & Atribusi
- **Paper Acuan:** C. Yin, Y. Zhu, J. Fei, and X. He, *"A Deep Learning Approach for Intrusion Detection Using Recurrent Neural Networks,"* IEEE Access, vol. 5, pp. 21954–21961, 2017. DOI: `10.1109/ACCESS.2017.2762418`.
- **Paper Pembanding 1:** V. Jain et al., *"Optimizing intrusion detection using a hybrid CNN LSTM deep learning framework on the NSL KDD dataset,"* Discover Computing, vol. 29:194, 2026. DOI: `10.1007/s10791-026-10056-6`.
- **Paper Pembanding 2:** L. K. Suresh Kumar et al., *"Anomaly-based intrusion detection on benchmark datasets for network security: a comprehensive evaluation,"* Scientific Reports, 2026. DOI: `10.1038/s41598-026-38317-w`.
- **Atribusi Kode:** Seluruh implementasi preprocessing, model (`RNN_IDS`, `CNN_BiGRU_IDS`, `ResMLP_IDS`), pelatihan, dan evaluasi ditulis menggunakan **PyTorch** dan **Scikit-Learn** berdasarkan spesifikasi algoritma pada paper acuan.
