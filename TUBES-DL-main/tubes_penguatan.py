"""
TAMBAHAN SEL untuk Tubes_RNN_IDS.ipynb — TAHAP 7: PENGUATAN HASIL
================================================================
Cara pakai di VS Code / Jupyter:
  1. Jalankan dulu seluruh sel 0 — 42 pada Tubes_RNN_IDS.ipynb hingga ResMLP_IDS selesai.
     Variabel yang DIPAKAI dari notebook: X_train, X_test, X_test21, X_train_red,
     X_test_red, X_test21_red, y_train_2, y_test_2, y_test21_2, y_train_5,
     y_test_5, y_test21_5, df_train, df_test, df_test21, FEATURE_NAMES,
     CAT_COLS, NUM_COLS, LOG_COLS, CLASSES_5, DEVICE, ohe, scaler,
     RNN_IDS, CNN_BiGRU_IDS, ResMLP_IDS, make_sequence_chunks, predict_model,
     predict_proposed, train_rnn_ids, train_proposed_model, train_resmlp_model,
     evaluate_predictions, set_seed, metrics_bin_test, metrics_5_test,
     cm_bin_test, cm_5_test, pred_bin_test, pred_5_test,
     prop_bin_red, m_res_bin_te, m_res_5_te, m_res_5cw_te, m_res_bin_te21.
  2. Setiap blok yang dipisah oleh `# %%` adalah SATU sel baru. Buat sel baru di
     notebook (tombol +) lalu tempel isinya, lalu Run All setelah menempel semua.
  3. Semua kolom tabel akhir memakai mean ± std dari N_SEEDS run (kecuali baris
     yang sudah ada 1-run; untuk itu kita bungkus menjadi "mean (1 run)").

Tidak menulis ulang sel lama. Tidak mengubah hasil lama.
Semua tabel tambahan disimpan ke CSV di folder `./outputs/` agar mudah
ditempel ke laporan IEEE nanti.
"""

# %% [markdown]
# ## 7. Tahap 7: Penguatan Hasil (Signifikansi, Protokol Bersih, dan Kejujuran Tabel)
#
# **Yang dilakukan di Tahap 7:**
# 1. **Sel 7.1** - Memperbaiki *baseline* `MLPClassifier` (sebelumnya `max_iter=30` dan belum konvergen)
#    serta menambah `AdaBoost` dan `Gradient Boosting` (sejalan dengan Jain et al., 2026).
# 2. **Sel 7.2** - Pemetaan ulang label gaya Yin et al. (`worm` -> R2L, `httptunnel` -> U2R)
#    agar perbandingan DR/FPR per-kelas benar-benar *apple-to-apple* dengan Tabel 7 & 8 paper.
# 3. **Sel 7.3** - *Multi-seed* (3-5 seeds) untuk `ResMLP_IDS` dan `MLP` dengan `mean ± std`.
# 4. **Sel 7.4** - *Protocol-A* (split 80:20 dari `KDDTrain+`) agar dibandingkan setara
#    dengan Kumar et al. (2026) dan Jain Protocol-A.
# 5. **Sel 7.5** - Ablasi `seq_len` (1 vs 10) + MLP setara untuk menjawab
#    "apakah rekurensi berguna di data tabular NSL-KDD?".
# 6. **Sel 7.6** - Pemilihan hyperparameter via validasi (protokol bersih), bukan via `KDDTest+`.
# 7. **Sel 7.7** - Uji signifikansi McNemar antar pasangan model.
# 8. **Sel 7.8** - Tabel akhir gabungan dengan SEMUA baseline + `CI` + CSV output.


# %%
# ===========================================================================
# Sel 7.0 — Konfigurasi global Tahap 7
# ===========================================================================
from pathlib import Path
import json
import time
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

# Jumlah seed. Model cepat (ResMLP, CNN_BiGRU, MLP) pakai 5. RNN-IDS (lambat) pakai 3.
N_SEEDS_FAST = 5
N_SEEDS_SLOW = 3
SEEDS_FAST = [42, 7, 123, 2024, 777][:N_SEEDS_FAST]
SEEDS_SLOW = [42, 7, 123][:N_SEEDS_SLOW]

print(f"Seeds cepat: {SEEDS_FAST} | Seeds lambat: {SEEDS_SLOW}")
print(f"Device: {DEVICE} | Output folder: {OUT_DIR.resolve()}")


# %% [markdown]
# ### 7.1. Perbaikan `baseline` ML Klasik (MLP, AdaBoost, Gradient Boosting)
# **Apa yang dilakukan:** `MLPClassifier` sebelumnya `max_iter=30` dan memunculkan
# `ConvergenceWarning`. Di sel ini kita latih ulang sampai konvergen (`max_iter=500`,
# `early_stopping=True`) dan menambah `AdaBoost` + `Gradient Boosting` agar
# selaras dengan tabel baseline Jain et al. (2026).
#
# **Fungsinya:** Menjaga kejujuran perbandingan. Pada Tabel 1 README, ResMLP (79.84%)
# dibandingkan dengan MLP `max_iter=30` yang belum konvergen. Setelah MLP dilatih
# penuh, kita bisa laporkan baris mana yang menang dengan jujur.

# %%
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

def build_ml_baselines(seed: int):
    """Daftar baseline ML klasik dengan hyperparameter wajar (sudah diperbaiki)."""
    return {
        "Decision Tree (J48)": DecisionTreeClassifier(random_state=seed),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed),
        # ⬇⬇ perbaikan: convergence + early stopping internal pada 10% validation
        "MLP (fixed)": MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
            batch_size=256, learning_rate_init=1e-3, max_iter=200,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
            random_state=seed,
        ),
        "Linear SVM": LinearSVC(random_state=seed, max_iter=2000),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=seed),
    }


def run_ml_across_seeds(X_tr, y_tr, X_te, y_te, X_te21, y_te21, class_names, task_label, seeds):
    """Latih tiap baseline pada beberapa seed. Kembalikan mean ± std AC/DR/FPR."""
    rows = []
    for name in build_ml_baselines(seeds[0]).keys():
        ac, dr, fpr, ac21 = [], [], [], []
        time_total = 0.0
        for s in seeds:
            # Bangun ulang model dengan seed baru agar deterministik
            models = build_ml_baselines(s)
            clf = models[name]
            t0 = time.time()
            clf.fit(X_tr, y_tr)
            p_te = clf.predict(X_te)
            p_te21 = clf.predict(X_te21)
            time_total += time.time() - t0
            m_te, _ = evaluate_predictions(y_te, p_te, class_names)
            m_te21, _ = evaluate_predictions(y_te21, p_te21, class_names)
            ac.append(m_te["AC"]); dr.append(m_te["DR"]); fpr.append(m_te["FPR"]); ac21.append(m_te21["AC"])
        rows.append({
            "Model": name, "Task": task_label, "n_seed": len(seeds),
            "AC mean": np.mean(ac), "AC std": np.std(ac, ddof=0),
            "DR mean": np.mean(dr), "DR std": np.std(dr, ddof=0),
            "FPR mean": np.mean(fpr), "FPR std": np.std(fpr, ddof=0),
            "AC21 mean": np.mean(ac21), "AC21 std": np.std(ac21, ddof=0),
            "Time avg(s)": time_total / len(seeds),
        })
    return pd.DataFrame(rows)

print("Menjalankan baseline ML klasik (Biner, multi-seed)...")
df_ml_bin_v2 = run_ml_across_seeds(
    X_train, y_train_2, X_test, y_test_2, X_test21, y_test21_2,
    ["Normal", "Anomaly"], "Biner", SEEDS_FAST,
)
print("Menjalankan baseline ML klasik (5-Kelas, multi-seed)...")
df_ml_5_v2 = run_ml_across_seeds(
    X_train, y_train_5, X_test, y_test_5, X_test21, y_test21_5,
    CLASSES_5, "5-Kelas", SEEDS_FAST,
)
display(df_ml_bin_v2.round(2))
display(df_ml_5_v2.round(2))
df_ml_bin_v2.to_csv(OUT_DIR / "7_1_ml_bin.csv", index=False)
df_ml_5_v2.to_csv(OUT_DIR / "7_1_ml_5cls.csv", index=False)


# %% [markdown]
# ### 7.2. Pemetaan Ulang Label Gaya Yin et al. (2017)
# **Yang dilakukan:** Dari jumlah baris Tabel 7 paper (Normal 9377+88+2+6+238=9711,
# **U2R = 200**, **R2L = 2754**, DoS = 7458, Probe = 2421), terbukti Yin memakai pemetaan:
# - `httptunnel` (133 record) -> **U2R** (bukan R2L seperti umumnya)
# - `worm` (2 record) -> **R2L** (bukan DoS seperti umumnya)
#
# **Fungsinya:** Dengan pemetaan Yin, baris dukungan U2R di `KDDTest+` berubah dari
# 67 menjadi 200. Klaim "ResMLP U2R 37% > paper 11.5%" perlu dihitung ulang karena
# sebelumnya `apple-to-orange`. Yang kita ubah hanya LABEL UJI; model yang sudah
# dilatih tidak perlu dilatih ulang, cukup re-map label dan predict relabel.

# %%
# --- Pemetaan baru gaya Yin (bedanya hanya 2 serangan)
ATTACK_MAP_YIN = dict(ATTACK_MAP)  # salin peta lama
ATTACK_MAP_YIN["worm"] = "R2L"         # sebelumnya DoS
ATTACK_MAP_YIN["httptunnel"] = "U2R"   # sebelumnya R2L

def relabel_5cls(df_src, attack_map):
    cat5 = df_src["label"].map(attack_map).values
    label_map = {"Normal": 0, "DoS": 1, "Probe": 2, "R2L": 3, "U2R": 4}
    return np.array([label_map[c] for c in cat5], dtype=np.int64)

y_test_5_yin = relabel_5cls(df_test, ATTACK_MAP_YIN)
y_test21_5_yin = relabel_5cls(df_test21, ATTACK_MAP_YIN)
y_train_5_yin = relabel_5cls(df_train, ATTACK_MAP_YIN)  # untuk re-training opsional

# Ringkasan jumlah per kelas (buktikan cocok dengan Tabel 9 paper)
summary_yin = pd.DataFrame({
    "KDDTrain+ (Yin)": [int((y_train_5_yin == i).sum()) for i in range(5)],
    "KDDTest+ (Yin)": [int((y_test_5_yin == i).sum()) for i in range(5)],
    "KDDTest+ (Paper Tabel 9)": [9711, 7458, 2421, 2754, 200],
}, index=CLASSES_5)
print("=== Verifikasi pemetaan gaya Yin ===")
display(summary_yin)

# Cek: angka harus cocok persis (9711/7458/2421/2754/200)
assert list(summary_yin["KDDTest+ (Yin)"]) == list(summary_yin["KDDTest+ (Paper Tabel 9)"]), \
    "Pemetaan tidak cocok dengan paper. Periksa ulang ATTACK_MAP_YIN."
print("✓ Pemetaan Yin cocok persis dengan Tabel 7-9 paper.")

# --- Hitung ulang metrik 5-kelas DENGAN pemetaan Yin
# Gunakan prediksi yang sudah ada (pred_5_test, pred_5_test21 dari sel 25).
# TAPI karena model dilatih pada label lama, prediksi perlu disamakan juga.
# Yang paling adil: latih ulang sebentar dengan label gaya Yin.

print("\nMelatih ulang RNN-IDS 5-kelas DENGAN pemetaan Yin (1 seed, 80 epoch)...")
rnn_5_yin, hist_5_yin, t_5_yin = train_rnn_ids(
    X_train, y_train_5_yin, X_test, y_test_5_yin, X_test21, y_test21_5_yin,
    num_classes=5, lr=0.5, epochs=80, seq_len=10, batch_size=16, seed=42,
)
pred_5_yin_te = predict_model(rnn_5_yin, X_test, seq_len=10)
pred_5_yin_te21 = predict_model(rnn_5_yin, X_test21, seq_len=10)
m_5_yin_te, cm_5_yin_te = evaluate_predictions(y_test_5_yin, pred_5_yin_te, CLASSES_5)
m_5_yin_te21, _ = evaluate_predictions(y_test21_5_yin, pred_5_yin_te21, CLASSES_5)

print(f"\n=== RNN-IDS 5-kelas (pemetaan Yin) ===")
print(f"KDDTest+   AC: {m_5_yin_te['AC']:.2f}% (Paper: 81.29%) | DR: {m_5_yin_te['DR']:.2f}% | FPR: {m_5_yin_te['FPR']:.2f}%")
print(f"KDDTest-21 AC: {m_5_yin_te21['AC']:.2f}% (Paper: 64.67%)")
print("\nDR & FPR per kelas (pemetaan Yin, bandingkan dengan Tabel 8 paper):")
display(m_5_yin_te["per_class"])

# Simpan confusion matrix untuk dibandingkan apple-to-apple
cm_5_yin_df = pd.DataFrame(cm_5_yin_te, index=CLASSES_5, columns=CLASSES_5)
cm_5_yin_df.to_csv(OUT_DIR / "7_2_cm_rnn_yinmap.csv")
print("\nConfusion matrix disimpan di outputs/7_2_cm_rnn_yinmap.csv")


# %% [markdown]
# ### 7.3. Multi-seed untuk `ResMLP_IDS` + `CNN_BiGRU_IDS` (mean ± std)
# **Yang dilakukan:** Melatih model usulan utama (`ResMLP_IDS` biner & 5-kelas) pada
# beberapa seed, lalu laporkan `mean ± std`. Tanpa ini, selisih 0.3 poin
# (77.97 vs 77.66) tidak bisa disebut "membuktikan apa pun".
#
# **Fungsinya:** Mendukung klaim bahwa usulan robust, bukan lucky seed.

# %%
def multiseed_proposed(trainer_fn, X_tr, y_tr, X_te, y_te, X_te21, y_te21,
                       num_classes, class_names, seeds, **kwargs):
    """Jalankan trainer_fn (train_proposed_model/train_resmlp_model) lintas seed."""
    rows = []
    cms = []  # simpan cm seed 1 untuk ilustrasi
    for s in seeds:
        res = trainer_fn(
            X_tr, y_tr, X_te, y_te, X_te21, y_te21,
            num_classes=num_classes, class_names=class_names,
            seed=s, **kwargs,
        )
        model, hist, m_te, m_te21, cm_te, t_sec = res
        rows.append({
            "seed": s,
            "AC_te": m_te["AC"], "DR_te": m_te["DR"], "FPR_te": m_te["FPR"],
            "AC_te21": m_te21["AC"], "time_s": t_sec,
        })
        if s == seeds[0]:
            cms.append(cm_te)
    df = pd.DataFrame(rows)
    stats = {
        "AC mean": df.AC_te.mean(), "AC std": df.AC_te.std(ddof=0),
        "DR mean": df.DR_te.mean(), "DR std": df.DR_te.std(ddof=0),
        "FPR mean": df.FPR_te.mean(), "FPR std": df.FPR_te.std(ddof=0),
        "AC21 mean": df.AC_te21.mean(), "AC21 std": df.AC_te21.std(ddof=0),
    }
    return df, stats, cms[0] if cms else None

# ResMLP biner 115 fitur (sudah 1 seed di 4C; kita lengkapi menjadi multi-seed)
print("Multi-seed: ResMLP biner 115 fitur...")
df_res_bin_ms, st_res_bin_ms, _ = multiseed_proposed(
    train_resmlp_model, X_train_red, y_train_2, X_test_red, y_test_2,
    X_test21_red, y_test21_2, 2, ["Normal", "Anomaly"], SEEDS_FAST,
)
display(df_res_bin_ms.round(2))

print("\nMulti-seed: ResMLP 5-kelas 115 fitur (NoWeight, pemetaan standar)...")
df_res_5_ms, st_res_5_ms, _ = multiseed_proposed(
    train_resmlp_model, X_train_red, y_train_5, X_test_red, y_test_5,
    X_test21_red, y_test21_5, 5, CLASSES_5, SEEDS_FAST,
)
display(df_res_5_ms.round(2))

# Bonus: ResMLP 5-kelas DENGAN pemetaan Yin
# (butuh X_train_red, tapi label diganti)
print("\nMulti-seed: ResMLP 5-kelas (pemetaan Yin, 115 fitur)...")
df_res_5_yin_ms, st_res_5_yin_ms, _ = multiseed_proposed(
    train_resmlp_model, X_train_red, y_train_5_yin, X_test_red, y_test_5_yin,
    X_test21_red, y_test21_5_yin, 5, CLASSES_5, SEEDS_FAST,
)
display(df_res_5_yin_ms.round(2))

pd.DataFrame([
    {"Setting": "ResMLP biner (115)", **{k: round(v, 2) for k, v in st_res_bin_ms.items()}},
    {"Setting": "ResMLP 5-kelas (115, std map)", **{k: round(v, 2) for k, v in st_res_5_ms.items()}},
    {"Setting": "ResMLP 5-kelas (115, Yin map)", **{k: round(v, 2) for k, v in st_res_5_yin_ms.items()}},
]).to_csv(OUT_DIR / "7_3_resmlp_multiseed.csv", index=False)
print("Disimpan: outputs/7_3_resmlp_multiseed.csv")


# %% [markdown]
# ### 7.4. Protocol-A: Split 80:20 dari `KDDTrain+` (Apple-to-Apple vs Kumar 2026)
# **Yang dilakukan:** Melatih model yang sama pada split 80:20 stratified dari
# `KDDTrain+` (sama persis protokol Kumar et al.). Target: menunjukkan bahwa
# "akurasi 99%" di paper Kumar bukan karena deep learning hebat, tapi karena
# protokol in-distribution yang jauh lebih mudah.
#
# **Fungsinya:** Menjustifikasi analisis "kesenjangan 99% vs 83%" dengan bukti
# dari eksperimen kita sendiri, bukan hanya kutipan.

# %%
def run_protocol_A(X_full, y_full, num_classes, class_names, trainer_fn, seeds, **kwargs):
    """80% train, 20% test dari KDDTrain+ saja (Protocol-A Kumar/Jain)."""
    results = []
    for s in seeds:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=s)
        tr_idx, te_idx = next(sss.split(X_full, y_full))
        X_tr, X_te = X_full[tr_idx], X_full[te_idx]
        y_tr, y_te = y_full[tr_idx], y_full[te_idx]
        # Trainer kita butuh X_te21 juga; kita berikan dummy (akan diabaikan untuk
        # perhitungan Protocol-A; kita hanya pakai metrik X_te).
        X_dummy = X_te[:10].copy()
        y_dummy = y_te[:10].copy()
        res = trainer_fn(
            X_tr, y_tr, X_te, y_te, X_dummy, y_dummy,
            num_classes=num_classes, class_names=class_names,
            seed=s, **kwargs,
        )
        _, _, m_te, _, _, t_sec = res
        results.append({
            "seed": s, "AC": m_te["AC"], "DR": m_te["DR"], "FPR": m_te["FPR"],
            "time_s": t_sec,
        })
    df = pd.DataFrame(results)
    return df, {
        "AC mean": df.AC.mean(), "AC std": df.AC.std(ddof=0),
        "DR mean": df.DR.mean(), "DR std": df.DR.std(ddof=0),
        "FPR mean": df.FPR.mean(), "FPR std": df.FPR.std(ddof=0),
    }

print("Protocol-A: ResMLP biner 122 fitur (split 80:20 KDDTrain+)...")
df_pA_res_bin, st_pA_res_bin = run_protocol_A(
    X_train, y_train_2, 2, ["Normal", "Anomaly"],
    train_resmlp_model, SEEDS_FAST,
)
print("\nProtocol-A: ResMLP 5-kelas 122 fitur...")
df_pA_res_5, st_pA_res_5 = run_protocol_A(
    X_train, y_train_5, 5, CLASSES_5, train_resmlp_model, SEEDS_FAST,
)

# ML klasik juga Protocol-A (cepat)
print("\nProtocol-A: baseline ML klasik (biner)...")
def run_mlbase_protocol_A(X_full, y_full, class_names, seeds):
    rows = []
    for name in build_ml_baselines(seeds[0]).keys():
        ac, dr, fpr = [], [], []
        for s in seeds:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=s)
            tr_idx, te_idx = next(sss.split(X_full, y_full))
            clf = build_ml_baselines(s)[name]
            clf.fit(X_full[tr_idx], y_full[tr_idx])
            p = clf.predict(X_full[te_idx])
            m, _ = evaluate_predictions(y_full[te_idx], p, class_names)
            ac.append(m["AC"]); dr.append(m["DR"]); fpr.append(m["FPR"])
        rows.append({
            "Model": name, "AC mean": np.mean(ac), "AC std": np.std(ac, ddof=0),
            "DR mean": np.mean(dr), "DR std": np.std(dr, ddof=0),
            "FPR mean": np.mean(fpr), "FPR std": np.std(fpr, ddof=0),
        })
    return pd.DataFrame(rows)

df_pA_ml_bin = run_mlbase_protocol_A(X_train, y_train_2, ["Normal", "Anomaly"], SEEDS_FAST)
df_pA_ml_5 = run_mlbase_protocol_A(X_train, y_train_5, CLASSES_5, SEEDS_FAST)

print("\n=== Protocol-A Biner ===")
display(df_pA_ml_bin.round(2))
print(f"ResMLP: AC {st_pA_res_bin['AC mean']:.2f} ± {st_pA_res_bin['AC std']:.2f}%")
print("\n=== Protocol-A 5-Kelas ===")
display(df_pA_ml_5.round(2))
print(f"ResMLP: AC {st_pA_res_5['AC mean']:.2f} ± {st_pA_res_5['AC std']:.2f}%")

df_pA_ml_bin.to_csv(OUT_DIR / "7_4_protocolA_ml_bin.csv", index=False)
df_pA_ml_5.to_csv(OUT_DIR / "7_4_protocolA_ml_5.csv", index=False)
df_pA_res_bin.to_csv(OUT_DIR / "7_4_protocolA_resmlp_bin.csv", index=False)
df_pA_res_5.to_csv(OUT_DIR / "7_4_protocolA_resmlp_5.csv", index=False)


# %% [markdown]
# ### 7.5. Ablasi `seq_len` — Apakah Rekurensi Benar-benar Berguna?
# **Yang dilakukan:** Melatih 3 varian untuk tugas biner:
# 1. `RNN_IDS` dengan `seq_len = 1` (identik MLP 1-hidden karena `W_hh * h_0 = 0`).
# 2. `RNN_IDS` dengan `seq_len = 10` (seperti replikasi utama).
# 3. `MLP` sklearn dengan `hidden_layer_sizes=(80,)` (setara kapasitas).
#
# **Fungsinya:** Membuktikan secara empiris bahwa baris NSL-KDD tidak punya
# struktur temporal yang berguna, sehingga rekurensi tidak memberi gain
# substansial. Ini bahan analisis yang jarang dibuat pada tugas serupa.

# %%
print("Ablasi seq_len: RNN(seq_len=1) vs RNN(seq_len=10) vs MLP setara...")
# 1. seq_len = 1 (satu seed cukup, cepat)
print("\n[1/3] RNN-IDS seq_len=1, 40 epoch...")
rnn_s1, _, t_s1 = train_rnn_ids(
    X_train, y_train_2, X_test, y_test_2, X_test21, y_test21_2,
    num_classes=2, lr=0.1, epochs=40, seq_len=1, batch_size=256, seed=42,
)
p_s1 = predict_model(rnn_s1, X_test, seq_len=1)
m_s1, _ = evaluate_predictions(y_test_2, p_s1, ["Normal", "Anomaly"])

# 2. seq_len = 10, 40 epoch (lebih pendek dari replikasi utama agar fair)
print("\n[2/3] RNN-IDS seq_len=10, 40 epoch...")
rnn_s10, _, t_s10 = train_rnn_ids(
    X_train, y_train_2, X_test, y_test_2, X_test21, y_test21_2,
    num_classes=2, lr=0.1, epochs=40, seq_len=10, batch_size=16, seed=42,
)
p_s10 = predict_model(rnn_s10, X_test, seq_len=10)
m_s10, _ = evaluate_predictions(y_test_2, p_s10, ["Normal", "Anomaly"])

# 3. MLP setara kapasitas
print("\n[3/3] MLP (80,) dgn Adam, cepat...")
mlp_eq = MLPClassifier(hidden_layer_sizes=(80,), activation="relu", solver="adam",
                      max_iter=200, early_stopping=True, random_state=42)
t0 = time.time()
mlp_eq.fit(X_train, y_train_2)
t_mlp = time.time() - t0
p_mlp = mlp_eq.predict(X_test)
m_mlp, _ = evaluate_predictions(y_test_2, p_mlp, ["Normal", "Anomaly"])

ablasi_df = pd.DataFrame([
    {"Varian": "RNN seq_len=1 (=MLP sigmoid)", "AC(%)": round(m_s1["AC"], 2),
     "DR(%)": round(m_s1["DR"], 2), "FPR(%)": round(m_s1["FPR"], 2),
     "Train(s)": round(t_s1, 1)},
    {"Varian": "RNN seq_len=10 (replikasi)", "AC(%)": round(m_s10["AC"], 2),
     "DR(%)": round(m_s10["DR"], 2), "FPR(%)": round(m_s10["FPR"], 2),
     "Train(s)": round(t_s10, 1)},
    {"Varian": "MLP (80,) ReLU Adam", "AC(%)": round(m_mlp["AC"], 2),
     "DR(%)": round(m_mlp["DR"], 2), "FPR(%)": round(m_mlp["FPR"], 2),
     "Train(s)": round(t_mlp, 1)},
])
print("\n=== Ablasi seq_len (Biner, KDDTest+) ===")
display(ablasi_df)
ablasi_df.to_csv(OUT_DIR / "7_5_ablasi_seqlen.csv", index=False)


# %% [markdown]
# ### 7.6. Pemilihan Hyperparameter via Validasi — Protokol Bersih
# **Yang dilakukan:** Paper Yin memilih konfigurasi terbaik (`h=80, lr=0.1`)
# berdasarkan akurasi di `KDDTest+`. Itu *data leakage* pada pemilihan model.
# Di sini kita tiru grid kecil Tabel 4 paper, TAPI pemilihan dilakukan pada
# validation set 15% dari `KDDTrain+`. Lalu bandingkan hasilnya dengan
# konfigurasi yang dipilih paper.
#
# **Fungsinya:** Mengukur bias pemilihan hyperparameter berdasarkan test set.

# %%
GRID_SMALL = [
    {"hidden": 20, "lr": 0.1},
    {"hidden": 80, "lr": 0.1},   # pilihan paper
    {"hidden": 80, "lr": 0.5},
    {"hidden": 240, "lr": 0.5},
]

def train_rnn_with_val(X_tr, y_tr, X_val, y_val, X_te, y_te, num_classes, hidden, lr, seed=42, epochs=40, seq_len=10, batch_size=16):
    """Versi pelatihan RNN-IDS yang mengukur akurasi pada val (bukan test)."""
    set_seed(seed)
    model = RNN_IDS(input_size=X_tr.shape[1], hidden_size=hidden, num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    X_tr_seq, y_tr_seq, _ = make_sequence_chunks(X_tr, y_tr, seq_len=seq_len)
    train_ds = TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits.reshape(-1, num_classes), yb.reshape(-1))
            loss.backward()
            optimizer.step()
    # evaluasi
    val_pred = predict_model(model, X_val, seq_len=seq_len)
    test_pred = predict_model(model, X_te, seq_len=seq_len)
    val_ac = (val_pred == y_val).mean() * 100.0
    test_ac = (test_pred == y_te).mean() * 100.0
    return val_ac, test_ac

print("Grid kecil RNN-IDS biner dengan protokol bersih (val dari KDDTrain+)...")
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
tr_idx, val_idx = next(sss.split(X_train, y_train_2))
X_tr, X_val = X_train[tr_idx], X_train[val_idx]
y_tr, y_val = y_train_2[tr_idx], y_train_2[val_idx]

grid_rows = []
for cfg in GRID_SMALL:
    print(f"  cfg hidden={cfg['hidden']} lr={cfg['lr']}...")
    v, t = train_rnn_with_val(X_tr, y_tr, X_val, y_val, X_test, y_test_2,
                              num_classes=2, hidden=cfg["hidden"], lr=cfg["lr"], epochs=40)
    grid_rows.append({**cfg, "Val AC(%)": round(v, 2), "KDDTest+ AC(%)": round(t, 2)})
grid_df = pd.DataFrame(grid_rows)

# Pilih cfg terbaik berdasarkan Val (protokol bersih) vs berdasarkan Test (gaya paper)
idx_clean = grid_df["Val AC(%)"].idxmax()
idx_dirty = grid_df["KDDTest+ AC(%)"].idxmax()
print("\n=== Grid hyperparameter RNN-IDS (Biner, 40 epoch) ===")
display(grid_df)
print(f"\nPilihan bersih (max Val)  : {grid_df.loc[idx_clean, ['hidden','lr']].to_dict()} -> Test {grid_df.loc[idx_clean, 'KDDTest+ AC(%)']:.2f}%")
print(f"Pilihan gaya paper (max Test): {grid_df.loc[idx_dirty, ['hidden','lr']].to_dict()} -> Test {grid_df.loc[idx_dirty, 'KDDTest+ AC(%)']:.2f}%")
print("Selisih di atas = besar bias dari pemilihan hyperparameter berbasis test set.")
grid_df.to_csv(OUT_DIR / "7_6_grid_rnn_bersih.csv", index=False)


# %% [markdown]
# ### 7.7. Uji Signifikansi McNemar antar Model
# **Yang dilakukan:** Untuk pasangan model utama (RNN-IDS vs ResMLP, ResMLP vs MLP),
# hitung tabel kontingensi 2x2 dari prediksi pada `KDDTest+` biner, lalu uji McNemar.
# Statistik: `(|b - c| - 1)^2 / (b + c)` dgn koreksi kontinuitas, df=1.
#
# **Fungsinya:** Menjawab "apakah selisih AC antar model signifikan secara statistik?"

# %%
from scipy.stats import chi2

def mcnemar(y_true, pred_A, pred_B):
    """Uji McNemar dengan koreksi kontinuitas. Return (stat, pvalue, b, c)."""
    correct_A = (pred_A == y_true)
    correct_B = (pred_B == y_true)
    b = int(((~correct_A) & correct_B).sum())  # A salah, B benar
    c = int((correct_A & (~correct_B)).sum())  # A benar, B salah
    if b + c == 0:
        return 0.0, 1.0, b, c
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p = 1 - chi2.cdf(stat, df=1)
    return stat, p, b, c

# Latih sekali ResMLP biner (seed 42) dan MLP biner untuk mendapatkan prediksinya
print("Mempersiapkan prediksi untuk uji McNemar...")

_ = train_resmlp_model(X_train_red, y_train_2, X_test_red, y_test_2,
                       X_test21_red, y_test21_2, num_classes=2,
                       class_names=["Normal", "Anomaly"], seed=42)
model_res_bin, _, _, _, _, _ = _
pred_res_bin = predict_proposed(model_res_bin, X_test_red)

mlp_mcnemar = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                            max_iter=200, early_stopping=True, random_state=42)
mlp_mcnemar.fit(X_train, y_train_2)
pred_mlp_bin = mlp_mcnemar.predict(X_test)

# pred_bin_test (dari sel 22) adalah prediksi RNN-IDS biner replikasi.
pairs = [
    ("RNN-IDS (Replikasi)", "ResMLP_IDS", pred_bin_test, pred_res_bin),
    ("ResMLP_IDS", "MLP (fixed)", pred_res_bin, pred_mlp_bin),
    ("RNN-IDS (Replikasi)", "MLP (fixed)", pred_bin_test, pred_mlp_bin),
]
mcn_rows = []
for a_name, b_name, pA, pB in pairs:
    stat, p, b, c = mcnemar(y_test_2, pA, pB)
    mcn_rows.append({"Model A": a_name, "Model B": b_name,
                     "b (A salah, B benar)": b, "c (A benar, B salah)": c,
                     "χ²": round(stat, 3), "p-value": f"{p:.4g}",
                     "Signifikan p<0.05": "✓" if p < 0.05 else "✗"})
mcn_df = pd.DataFrame(mcn_rows)
print("\n=== Uji McNemar (Biner, KDDTest+ 22,544 sampel) ===")
display(mcn_df)
mcn_df.to_csv(OUT_DIR / "7_7_mcnemar.csv", index=False)


# %% [markdown]
# ### 7.8. Tabel Akhir Lengkap: Replikasi, Usulan, 2 Paper 2026 (dgn `CI`)
# **Yang dilakukan:** Menggabungkan SEMUA hasil ke dalam 2 tabel akhir (biner + 5-kelas),
# dengan baris baseline ML yang sudah diperbaiki. Format: `mean ± std` untuk hasil kita,
# dan angka tunggal untuk baris paper.
#
# **Fungsinya:** Tabel ini yang dicetak ke laporan IEEE Tahap selanjutnya.

# %%
def fmt_meanstd(mean_val, std_val, prec=2):
    if pd.isna(mean_val):
        return "—"
    if std_val is None or pd.isna(std_val) or std_val == 0:
        return f"{mean_val:.{prec}f}"
    return f"{mean_val:.{prec}f} ± {std_val:.{prec}f}"

# Ambil baris MLP yang sudah diperbaiki dari df_ml_bin_v2
mlp_row_bin = df_ml_bin_v2[df_ml_bin_v2.Model == "MLP (fixed)"].iloc[0]
rf_row_bin = df_ml_bin_v2[df_ml_bin_v2.Model == "Random Forest"].iloc[0]
gb_row_bin = df_ml_bin_v2[df_ml_bin_v2.Model == "Gradient Boosting"].iloc[0]

# Tabel biner akhir
tabel_bin_final = pd.DataFrame([
    {"Protokol": "B: KDDTrain+ -> KDDTest+", "Sumber": "Yin et al. 2017", "Model": "RNN-IDS",
     "AC (%)": "83.28", "DR (%)": "72.95", "FPR (%)": "3.07", "KDDTest-21 AC": "68.55", "n_seed": 1},
    {"Protokol": "B", "Sumber": "Jain et al. 2026", "Model": "CNN-LSTM",
     "AC (%)": "79.36", "DR (%)": "69.43", "FPR (%)": "~7.5 (turunan)", "KDDTest-21 AC": "—", "n_seed": 1},
    {"Protokol": "B", "Sumber": "Replikasi kita", "Model": "RNN-IDS (sigmoid+SGD)",
     "AC (%)": f"{metrics_bin_test['AC']:.2f}", "DR (%)": f"{metrics_bin_test['DR']:.2f}",
     "FPR (%)": f"{metrics_bin_test['FPR']:.2f}", "KDDTest-21 AC": f"{metrics_bin_test21['AC']:.2f}", "n_seed": 1},
    {"Protokol": "B", "Sumber": "Baseline kita", "Model": "MLP (fixed, 128-64, Adam)",
     "AC (%)": fmt_meanstd(mlp_row_bin["AC mean"], mlp_row_bin["AC std"]),
     "DR (%)": fmt_meanstd(mlp_row_bin["DR mean"], mlp_row_bin["DR std"]),
     "FPR (%)": fmt_meanstd(mlp_row_bin["FPR mean"], mlp_row_bin["FPR std"]),
     "KDDTest-21 AC": fmt_meanstd(mlp_row_bin["AC21 mean"], mlp_row_bin["AC21 std"]), "n_seed": len(SEEDS_FAST)},
    {"Protokol": "B", "Sumber": "Baseline kita", "Model": "Random Forest",
     "AC (%)": fmt_meanstd(rf_row_bin["AC mean"], rf_row_bin["AC std"]),
     "DR (%)": fmt_meanstd(rf_row_bin["DR mean"], rf_row_bin["DR std"]),
     "FPR (%)": fmt_meanstd(rf_row_bin["FPR mean"], rf_row_bin["FPR std"]),
     "KDDTest-21 AC": fmt_meanstd(rf_row_bin["AC21 mean"], rf_row_bin["AC21 std"]), "n_seed": len(SEEDS_FAST)},
    {"Protokol": "B", "Sumber": "Baseline kita", "Model": "Gradient Boosting",
     "AC (%)": fmt_meanstd(gb_row_bin["AC mean"], gb_row_bin["AC std"]),
     "DR (%)": fmt_meanstd(gb_row_bin["DR mean"], gb_row_bin["DR std"]),
     "FPR (%)": fmt_meanstd(gb_row_bin["FPR mean"], gb_row_bin["FPR std"]),
     "KDDTest-21 AC": fmt_meanstd(gb_row_bin["AC21 mean"], gb_row_bin["AC21 std"]), "n_seed": len(SEEDS_FAST)},
    {"Protokol": "B", "Sumber": "Usulan kita", "Model": "ResMLP_IDS (115)",
     "AC (%)": fmt_meanstd(st_res_bin_ms["AC mean"], st_res_bin_ms["AC std"]),
     "DR (%)": fmt_meanstd(st_res_bin_ms["DR mean"], st_res_bin_ms["DR std"]),
     "FPR (%)": fmt_meanstd(st_res_bin_ms["FPR mean"], st_res_bin_ms["FPR std"]),
     "KDDTest-21 AC": fmt_meanstd(st_res_bin_ms["AC21 mean"], st_res_bin_ms["AC21 std"]), "n_seed": len(SEEDS_FAST)},
    {"Protokol": "A: split 80:20 KDDTrain+", "Sumber": "Kumar et al. 2026", "Model": "DNN",
     "AC (%)": "99.96", "DR (%)": "99.99", "FPR (%)": "0.38", "KDDTest-21 AC": "—", "n_seed": 1},
    {"Protokol": "A", "Sumber": "Kumar et al. 2026", "Model": "RNN (seq_len=1)",
     "AC (%)": "99.13", "DR (%)": "99.13", "FPR (%)": "0.19", "KDDTest-21 AC": "—", "n_seed": 1},
    {"Protokol": "A", "Sumber": "Jain et al. 2026 (Tabel 5)", "Model": "CNN-LSTM",
     "AC (%)": "99.28", "DR (%)": "98.95", "FPR (%)": "—", "KDDTest-21 AC": "—", "n_seed": 1},
    {"Protokol": "A", "Sumber": "Usulan kita", "Model": "ResMLP_IDS (122)",
     "AC (%)": fmt_meanstd(st_pA_res_bin["AC mean"], st_pA_res_bin["AC std"]),
     "DR (%)": fmt_meanstd(st_pA_res_bin["DR mean"], st_pA_res_bin["DR std"]),
     "FPR (%)": fmt_meanstd(st_pA_res_bin["FPR mean"], st_pA_res_bin["FPR std"]),
     "KDDTest-21 AC": "—", "n_seed": len(SEEDS_FAST)},
])
print("=== TABEL AKHIR BINER ===")
display(tabel_bin_final)
tabel_bin_final.to_csv(OUT_DIR / "7_8_tabel_final_biner.csv", index=False)

# Tabel 5-kelas akhir
tabel_5_final = pd.DataFrame([
    {"Protokol": "B (std map)", "Sumber": "Yin et al. 2017", "Model": "RNN-IDS",
     "AC (%)": "81.29", "KDDTest-21 AC": "64.67",
     "DoS DR": "83.49", "Probe DR": "83.40", "R2L DR": "24.69", "U2R DR": "11.50"},
    {"Protokol": "B (Yin map)", "Sumber": "Replikasi kita", "Model": "RNN-IDS",
     "AC (%)": f"{m_5_yin_te['AC']:.2f}", "KDDTest-21 AC": f"{m_5_yin_te21['AC']:.2f}",
     "DoS DR": f"{m_5_yin_te['per_class'].loc['DoS','DR(%)']:.2f}",
     "Probe DR": f"{m_5_yin_te['per_class'].loc['Probe','DR(%)']:.2f}",
     "R2L DR": f"{m_5_yin_te['per_class'].loc['R2L','DR(%)']:.2f}",
     "U2R DR": f"{m_5_yin_te['per_class'].loc['U2R','DR(%)']:.2f}"},
    {"Protokol": "B (std map)", "Sumber": "Replikasi kita", "Model": "RNN-IDS",
     "AC (%)": f"{metrics_5_test['AC']:.2f}", "KDDTest-21 AC": f"{metrics_5_test21['AC']:.2f}",
     "DoS DR": f"{metrics_5_test['per_class'].loc['DoS','DR(%)']:.2f}",
     "Probe DR": f"{metrics_5_test['per_class'].loc['Probe','DR(%)']:.2f}",
     "R2L DR": f"{metrics_5_test['per_class'].loc['R2L','DR(%)']:.2f}",
     "U2R DR": f"{metrics_5_test['per_class'].loc['U2R','DR(%)']:.2f}"},
    {"Protokol": "B (std map)", "Sumber": "Usulan kita", "Model": "ResMLP_IDS (115)",
     "AC (%)": fmt_meanstd(st_res_5_ms["AC mean"], st_res_5_ms["AC std"]),
     "KDDTest-21 AC": fmt_meanstd(st_res_5_ms["AC21 mean"], st_res_5_ms["AC21 std"]),
     "DoS DR": "—", "Probe DR": "—", "R2L DR": "—", "U2R DR": "—"},
    {"Protokol": "B (Yin map)", "Sumber": "Usulan kita", "Model": "ResMLP_IDS (115)",
     "AC (%)": fmt_meanstd(st_res_5_yin_ms["AC mean"], st_res_5_yin_ms["AC std"]),
     "KDDTest-21 AC": fmt_meanstd(st_res_5_yin_ms["AC21 mean"], st_res_5_yin_ms["AC21 std"]),
     "DoS DR": "—", "Probe DR": "—", "R2L DR": "—", "U2R DR": "—"},
    {"Protokol": "B (std map)", "Sumber": "Jain et al. 2026 (Tabel 9)", "Model": "CNN-LSTM",
     "AC (%)": "77.61", "KDDTest-21 AC": "—",
     "DoS DR": "79.23", "Probe DR": "58.41", "R2L DR": "26.59", "U2R DR": "44.78"},
    {"Protokol": "A (80:20)", "Sumber": "Kumar et al. 2026", "Model": "DNN",
     "AC (%)": "99.96", "KDDTest-21 AC": "—",
     "DoS DR": "100", "Probe DR": "100", "R2L DR": "100", "U2R DR": "100"},
    {"Protokol": "A (80:20)", "Sumber": "Usulan kita", "Model": "ResMLP_IDS",
     "AC (%)": fmt_meanstd(st_pA_res_5["AC mean"], st_pA_res_5["AC std"]),
     "KDDTest-21 AC": "—",
     "DoS DR": "—", "Probe DR": "—", "R2L DR": "—", "U2R DR": "—"},
])
print("\n=== TABEL AKHIR 5-KELAS ===")
display(tabel_5_final)
tabel_5_final.to_csv(OUT_DIR / "7_8_tabel_final_5kelas.csv", index=False)


# %% [markdown]
# ### 7.9. Ringkasan untuk Laporan IEEE
# Semua tabel sudah disimpan di `./outputs/`. Yang akan dipakai di laporan:
# - `7_1_ml_bin.csv`, `7_1_ml_5cls.csv` — tabel baseline yang jujur (MLP sudah konvergen).
# - `7_2_cm_rnn_yinmap.csv` — confusion matrix 5-kelas dengan pemetaan Yin.
# - `7_3_resmlp_multiseed.csv` — ResMLP mean±std.
# - `7_4_protocolA_*.csv` — eksperimen split 80:20.
# - `7_5_ablasi_seqlen.csv` — bukti rekurensi tidak membantu di NSL-KDD.
# - `7_6_grid_rnn_bersih.csv` — bias pemilihan hyperparameter via test set.
# - `7_7_mcnemar.csv` — signifikansi statistik.
# - `7_8_tabel_final_*.csv` — tabel utama untuk laporan.
#
# Setelah semua sel di atas sukses jalan, lanjut ke Tahap 8: tulis laporan IEEE
# 6-8 halaman (Inggris) dari CSV-CSV ini.
print("\n" + "=" * 70)
print("TAHAP 7 SELESAI. Semua CSV tersimpan di:", OUT_DIR.resolve())
print("=" * 70)
for p in sorted(OUT_DIR.glob("*.csv")):
    print(" -", p.name)
