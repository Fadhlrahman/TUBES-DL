# Alur End-to-End Riset: Replikasi RNN-IDS hingga Model Usulan

Dokumen ini menjelaskan **urutan kerja** riset di notebook [`Tubes_RNN_IDS_FIX.ipynb`](Tubes_RNN_IDS_FIX.ipynb), dari memuat data sampai perbandingan akhir. Untuk ringkasan hasil dan cara instalasi, lihat [`../README.md`](../README.md).

Setiap tahap ditulis dengan pola: **tujuan → apa yang dikerjakan kode → keluaran → temuan**. Nomor sel merujuk ke urutan sel di notebook (mulai dari 0).

---

## Gambaran Besar

```mermaid
flowchart TD
    A[0-1. Data NSL-KDD + EDA] --> B[2. Preprocessing<br/>41 → 122 fitur, fit hanya di KDDTrain+]
    B --> C[3. Replikasi RNN-IDS<br/>Yin et al. 2017]
    C --> D[3.5 Audit kebocoran & overfitting]
    D --> E[4. Model usulan<br/>CNN-BiGRU & ResMLP, 115 fitur]
    E --> F[6. Pengujian ketat<br/>multi-seed, baseline, protokol A/B,<br/>ablasi, bias hyperparameter, McNemar]
    F --> G[7. Tabel & grafik akhir]
```

Ringkasnya ada tiga fase:
1. **Replikasi** (Bagian 0–3): bangun ulang RNN-IDS sedekat mungkin dengan paper, tanpa kebocoran data.
2. **Usulan** (Bagian 4): dua model baru untuk mengatasi kelemahan replikasi.
3. **Validasi** (Bagian 5–7): uji apakah klaim perbaikan benar-benar bertahan.

---

## Fase 1: Replikasi

### Bagian 0. Persiapan lingkungan (sel 3)
- Mengecek versi Python, PyTorch, CUDA, dan GPU.
- Eksperimen asli dijalankan dengan Python 3.14.8, PyTorch 2.11.0+cu128, dan RTX 3070 Laptop GPU.

### Bagian 1. Mengenal data / EDA (sel 6–16)
**Tujuan:** memahami data sebelum memproses apa pun.

| Langkah | Kode | Temuan |
|---|---|---|
| Memuat 3 berkas | sel 6: `KDDTrain+`, `KDDTest+`, `KDDTest-21` dengan 41 fitur, label, dan `difficulty_level` | 125.973 / 22.544 / 11.850 baris, tanpa *missing value* |
| Pemetaan label | sel 6: `ATTACK_MAP` (±40 nama serangan → 5 kelas). Biner: selain Normal = Anomaly | Kelas sangat timpang: U2R hanya 52 sampel latih, R2L 995 |
| Fitur kategorikal | sel 9 | `protocol_type` 3, `service` 70, `flag` 11 kategori; tidak ada kategori yang hanya muncul di data uji |
| Rentang ekstrem | sel 9, 15 | `src_bytes`/`dst_bytes` sampai ±1,3 miliar → perlu log |
| Fitur konstan & korelasi | sel 15 | `num_outbound_cmds` konstan; 10 pasang fitur dengan \|r\| > 0,95 |
| Serangan baru | sel 15 | 17 jenis serangan di `KDDTest+` tidak ada di `KDDTrain+` (3.750 baris, 16,63%) |

Distribusi kelas (pemetaan standar):

| Kelas | KDDTrain+ | KDDTest+ | KDDTest-21 |
|---|---:|---:|---:|
| Normal | 67.343 | 9.711 | 2.152 |
| DoS | 45.927 | 7.460 | 4.344 |
| Probe | 11.656 | 2.421 | 2.402 |
| R2L | 995 | 2.885 | 2.885 |
| U2R | 52 | 67 | 67 |

### Bagian 2. Preprocessing: 41 → 122 fitur (sel 18)
**Tujuan:** mengubah data mentah menjadi vektor angka seperti di paper Yin.

Fungsi `preprocess_nsl_kdd()` menjalankan empat langkah:
1. **Log scaling** `log10(x + 1)` pada `duration`, `src_bytes`, `dst_bytes`.
2. **One-hot encoding** untuk `protocol_type`, `service`, `flag`: 38 numerik + 3 + 70 + 11 = **122 fitur**.
3. **Min–Max** ke rentang [0, 1].
4. **Label encoding**: biner (0/1) dan 5 kelas (0–4).

> **Kunci bebas kebocoran:** `OneHotEncoder` dan `MinMaxScaler` hanya di-`fit` pada `KDDTrain+`, lalu dipakai (`transform`) ke data uji. Statistik data uji tidak pernah ikut dihitung.

### Bagian 3. Replikasi RNN-IDS (sel 21–30)
**Tujuan:** membangun ulang model Yin et al. (2017).

**Model `RNN_IDS` (sel 21)** mengikuti Algorithm 1 paper:
- `h_t = sigmoid(W_hx·x_t + W_hh·h_(t-1) + b)`, lalu `softmax` di setiap langkah.
- 80 neuron tersembunyi, inisialisasi Xavier uniform.

**Detail yang tidak ditulis paper, sehingga kami asumsikan:**
- `make_sequence_chunks()` memotong data menjadi urutan **10 baris berturut-turut** agar `W_hh` benar-benar terpakai. Baris sisa diisi nol, dan labelnya diberi `-100` supaya diabaikan oleh *loss*.
- *Batch size* 16 dan inisialisasi Xavier.

**Pelatihan:** SGD, biner `lr=0,1` dengan 100 epoch, 5 kelas `lr=0,5` dengan 80 epoch. Setelan ini disalin dari paper. Model yang dievaluasi adalah **model epoch terakhir**; akurasi uji per epoch hanya dicetak untuk grafik.

| | Paper | Replikasi |
|---|---:|---:|
| Biner AC (KDDTest+) | 83,28 | 77,91 |
| Biner DR / FPR | 72,95 / 3,07 | 66,76 / 7,36 |
| Biner AC (KDDTest-21) | 68,55 | 57,97 |
| 5 kelas AC (KDDTest+) | 81,29 | 75,26 |
| 5 kelas AC (KDDTest-21) | 64,67 | 53,27 |
| Akurasi latih (biner) | 99,81 | 99,17 |

**Pembanding ML klasik awal (sel 29):** J48, Naive Bayes, Random Forest, MLP, dan Linear SVM, masing-masing 1 seed. MLP di sini belum konvergen (`max_iter=30`), sehingga diperbaiki di Bagian 6.1.

### Bagian 3.5. Audit sebelum membuat model baru (sel 31)
- **Kebocoran:** tidak ada, kecuali setelan hyperparameter yang disalin dari paper, karena paper memilihnya berdasarkan data uji. Dampaknya diukur di Bagian 6.6.
- **Overfitting:** jarak akurasi latih dan uji mencapai 21–24 poin. Pada 5 kelas, akurasi uji turun dari 75,85% ke 75,26% antara epoch 60 dan 80, sementara akurasi latih terus naik. Model juga tidak memakai regularisasi apa pun.

Kesimpulan audit ini menjadi **alasan model usulan**: dibutuhkan regularisasi, validasi internal, dan arsitektur yang lebih cocok untuk data tabular.

---

## Fase 2: Model Usulan (Bagian 4)

### 4.1. Fitur tereduksi dan validasi internal (sel 33)
- Tujuh fitur dibuang, sehingga **122 → 115 fitur**: `num_outbound_cmds` (konstan) serta `num_root`, `srv_serror_rate`, `dst_host_serror_rate`, `dst_host_srv_serror_rate`, `srv_rerror_rate`, dan `dst_host_srv_rerror_rate` (berkorelasi tinggi).
- `StratifiedShuffleSplit` membagi KDDTrain+ menjadi **85% latih / 15% validasi**. *Early stopping* (patience 8) memakai *validation loss*, dan bobot terbaik dikembalikan di akhir pelatihan.

### 4.2–4.3. Usulan 1: `CNN_BiGRU_IDS` (sel 33–40)
- **Arsitektur:** `Conv1d(1→32, k=5)` → GELU → MaxPool(2) → BiGRU(64×2) → *global average pooling* → LayerNorm → Dropout → FC(64) → FC(kelas).
- **Penting:** satu baris diperlakukan sebagai **sinyal 1-D di sepanjang fitur**. Konvolusi dan BiGRU berjalan di antara fitur, bukan di antara baris.
- **Pelatihan:** AdamW (lr 1e-3, *weight decay* 1e-3), batch 256, maksimal 35 epoch.
- **5 kelas:** diuji tanpa dan dengan *smoothed class weights* `w_c ∝ (N/n_c)^0,35`.

Hasil (seed 42):

| Varian | KDDTest+ AC |
|---|---:|
| Biner, 122 fitur | 75,82 |
| Biner, 115 fitur | 77,87 (setara replikasi 77,91) |
| 5 kelas, tanpa bobot | 74,68 (U2R DR 0%) |
| 5 kelas, dengan bobot | 74,30 (U2R DR naik ke 34,33%) |

Kesimpulan: CNN-BiGRU **tidak melampaui replikasi** dan diperlakukan sebagai hasil negatif.

### 4.4. Usulan 2: `ResMLP_IDS` (sel 42–43)
- **Motivasi:** NSL-KDD adalah data tabular, sehingga urutan baris tidak bermakna. Yang dibutuhkan adalah MLP dalam yang stabil dilatih.
- **Arsitektur:** `in_proj` (115→128, BatchNorm, GELU, Dropout) → 2 × `ResBlock` (Linear–BN–GELU–Dropout–Linear dengan *skip connection*) → Linear ke jumlah kelas.
- **Pelatihan:** AdamW (lr 1e-3, wd 1e-3), *label smoothing* 0,03, batch 256, maksimal 35 epoch, *early stopping* pada validasi 15%.
- **Hasil seed 42:** biner 79,84%; 5 kelas 79,81%. Angka satu seed ini kemudian diuji ulang dengan 5 seed di Bagian 6.3.

---

## Fase 3: Validasi Ketat (Bagian 5–7)

### Bagian 5. Paper pembanding 2026 (sel 44)
- **Jain et al. (2026):** CNN–LSTM, melaporkan hasil pada dua protokol.
- **Kumar et al. (2026):** DNN dan RNN, dengan split acak 80:20 dari KDDTrain+.

### Bagian 6. Pengujian ulang

| Sub | Pertanyaan | Cara (kode) | Hasil | Berkas |
|---|---|---|---|---|
| 6.0 | Setup | sel 46: seed `[42, 7, 123, 2024, 777]` | — | — |
| 6.1 | Seberapa kuat baseline klasik? | 7 model scikit-learn (J48, NB, RF, MLP 128-64 Adam, Linear SVM, AdaBoost, GB) × 5 seed | Biner terbaik: MLP 81,31 ± 0,97. 5 kelas terbaik: GB 78,22 ± 0,70 | `6_1_ml_*.csv` |
| 6.2 | Kenapa angka per kelas paper berbeda? | sel 52: `ATTACK_MAP_YIN` (`worm`→R2L, `httptunnel`→U2R) | Jumlah per kelas cocok persis dengan paper (U2R = 200). U2R DR replikasi berubah dari 11,94% menjadi 4,00% | `6_2_cm_rnn_yinmap.csv` |
| 6.3 | Apakah ResMLP stabil? | ResMLP × 5 seed | Biner 80,84 ± 0,62; 5 kelas 78,46 ± 0,81 | `6_3_resmlp_*.csv` |
| 6.4 | Dari mana angka ~99% di literatur? | `run_protocol_A()`: split acak 80:20 dari KDDTrain+ × 5 seed | ResMLP 99,80 (biner); Decision Tree 99,84; GB 99,91 | `6_4_protokolA_*.csv` |
| 6.5A | Apakah urutan baris bermakna? | sel 61: peluang label baris tetangga sama vs peluang acak | 0,503 vs 0,502, praktis acak | — |
| 6.5B | Rekurensi atau cara melatih yang berpengaruh? | sel 64: RNN `seq_len`=1 vs 10 vs MLP(80) ReLU+Adam, 40 epoch, 1 seed | 75,47 → 76,06 (+0,59); MLP 80,48 (+4,42) | `6_5_ablasi_seqlen.csv` |
| 6.6 | Berapa bias memilih setelan di data uji? | sel 67: grid 4 konfigurasi, dipilih via validasi vs via uji | 78,98 vs 79,70 → **+0,72 poin** | `6_6_grid_rnn_bersih.csv` |
| 6.7 | Apakah selisihnya signifikan? | sel 70: McNemar dengan koreksi kontinuitas, biner seed 42 | ResMLP > RNN (1003 vs 567); **MLP > ResMLP** (876 vs 380) | `6_7_mcnemar.csv` |

### Bagian 7. Tabel dan grafik akhir (sel 73–80)
- `7_tabel_akhir_biner.csv` dan `7_tabel_akhir_5kelas.csv` memisahkan baris Protokol A dan Protokol B.
- `7_1b_sebelum_vs_sesudah_*.csv` membandingkan paper, replikasi, dan model usulan.
- `7_grafik_perbandingan.png` adalah grafik tiga panel. Label di panel ke-3 masih bertumpuk dan perlu dibuat ulang.

---

## Catatan Kejujuran (Wajib Dibaca Sebelum Menulis Laporan)

Hal-hal berikut terlihat dari kode dan **harus ditulis apa adanya** di laporan:

1. **ResMLP tidak mengalahkan MLP biasa** pada klasifikasi biner (80,84 vs 81,31; McNemar memihak MLP). Pada 5 kelas, ResMLP hanya setara Gradient Boosting (78,46 vs 78,22, selisihnya masih di dalam std).
2. **CNN-BiGRU hanya dijalankan dengan 1 seed.** Hasil 5 seed hanya ada untuk ResMLP dan baseline.
3. **Ablasi 6.5B tidak sepenuhnya setara:**
   - `seq_len=1` memakai batch 256, sedangkan `seq_len=10` memakai batch 16.
   - Varian MLP-nya adalah `MLPClassifier` scikit-learn dengan *early stopping*.
   - Semuanya 1 seed dan 40 epoch.
4. **Angka +0,72 berasal dari grid kecil** (4 konfigurasi, 40 epoch, 1 seed), sehingga hanya bersifat estimasi.
5. **Protokol A** memakai data yang scaler-nya sudah di-*fit* pada seluruh KDDTrain+ sebelum dibagi 80:20. Ini meniru cara studi pembanding dan tidak dipakai untuk klaim utama.
6. **Selisih replikasi 5–6 poin tidak dipaksa diperkecil.** Setelan paper dipakai apa adanya, dan pemilihan setelan berbasis data uji tidak kami lakukan.

---

## Pemetaan ke Laporan

| Bab laporan | Bagian notebook |
|---|---|
| I. Introduction | Bagian 5 (literatur), ringkasan Bagian 3 dan 6 |
| II-A. Dataset | Bagian 1, 6.2 |
| II-B. Pipeline | Bagian 2, 3 (model), 4 (model), 6.0 (seed), 6.7 (metode McNemar) |
| III. Experiments & Results | Bagian 3 (hasil), 4 (hasil), 6, 7 |
| IV. Conclusion | Bagian 8 |
