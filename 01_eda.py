"""
Tahap 1: Eksplorasi Dataset NSL-KDD (Exploratory Data Analysis)
Tujuan:
1. Membaca KDDTrain+.txt, KDDTest+.txt, dan KDDTest-21.txt.
2. Memverifikasi jumlah baris, kolom, dan missing values.
3. Memetakan sub-label serangan spesifik menjadi 5 kelas utama
   (Normal, DoS, Probe, R2L, U2R) dan 2 kelas biner (Normal, Anomaly).
4. Membandingkan jumlah sampel hasil pembacaan dengan Tabel 1 di paper Yin et al. (2017).
"""

from pathlib import Path
import pandas as pd

# 1. Daftar 41 nama fitur resmi NSL-KDD (sesuai Tabel 2 di paper) + 2 kolom tambahan di file .txt
FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty_level"
]

# 2. Pemetaan sub-jenis serangan NSL-KDD ke 4 kategori serangan utama + Normal
ATTACK_MAP = {
    "normal": "Normal",
    # DoS (Denial of Service)
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "mailbomb": "DoS", "worm": "DoS",
    # Probe (Probing / Scanning)
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L (Remote to Local)
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    # U2R (User to Root)
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R", "perl": "U2R",
    "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}

DATA_DIR = Path("archive")
FILES = {
    "KDDTrain+": DATA_DIR / "KDDTrain+.txt",
    "KDDTest+": DATA_DIR / "KDDTest+.txt",
    "KDDTest-21": DATA_DIR / "KDDTest-21.txt",
}


def inspect_dataset(name: str, path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=FEATURE_NAMES)
    df["category_5"] = df["label"].map(ATTACK_MAP)
    df["category_2"] = df["category_5"].apply(lambda x: "Normal" if x == "Normal" else "Anomaly")

    unmapped = df[df["category_5"].isna()]["label"].unique()
    print(f"\n=== {name} ({path}) ===")
    print(f"Total baris       : {len(df):,}")
    print(f"Total kolom       : {df.shape[1] - 2} (41 fitur + label + difficulty_level)")
    print(f"Missing values    : {df.isna().sum().sum()}")
    if len(unmapped) > 0:
        print(f"[WARNING] Label belum terpetakan: {unmapped}")

    print("\nDistribusi 5 Kelas:")
    counts_5 = df["category_5"].value_counts()
    for cls in ["Normal", "DoS", "Probe", "R2L", "U2R"]:
        cnt = counts_5.get(cls, 0)
        pct = cnt / len(df) * 100
        print(f"  - {cls:<6}: {cnt:>7,} ({pct:5.2f}%)")

    print("\nDistribusi 2 Kelas (Biner):")
    counts_2 = df["category_2"].value_counts()
    for cls in ["Normal", "Anomaly"]:
        cnt = counts_2.get(cls, 0)
        pct = cnt / len(df) * 100
        print(f"  - {cls:<7}: {cnt:>7,} ({pct:5.2f}%)")

    return df


def main():
    datasets = {}
    for name, path in FILES.items():
        datasets[name] = inspect_dataset(name, path)

    # Cek fitur kategorikal (non-numerik) untuk persiapan Tahap 2 (One-Hot Encoding)
    train_df = datasets["KDDTrain+"]
    test_df = datasets["KDDTest+"]
    print("\n=== Cek Fitur Non-Numerik (untuk One-Hot Encoding di Tahap 2) ===")
    for col in ["protocol_type", "service", "flag"]:
        train_vals = set(train_df[col].unique())
        test_vals = set(test_df[col].unique())
        only_in_test = test_vals - train_vals
        print(f"  - {col:<14}: {len(train_vals)} nilai di Train, {len(test_vals)} di Test | Hanya di Test: {only_in_test or 'Tidak ada'}")

    # Cek rentang 3 fitur ekstrem yang disebut di paper (Sec. III.B.2)
    print("\n=== Rentang Fitur Ekstrem di KDDTrain+ (sebelum log scaling) ===")
    for col in ["duration", "src_bytes", "dst_bytes"]:
        print(f"  - {col:<10}: min={train_df[col].min()}, max={train_df[col].max():,}")


if __name__ == "__main__":
    main()
