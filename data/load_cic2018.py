"""Load CSE-CIC-IDS2018 ("Processed Traffic Data for ML Algorithms" CSVs) into
the same unified format as CICIDS2017, for the cross-dataset test.

CIC-IDS2018 was produced by a newer CICFlowMeter version, so the column names
are abbreviated ("Tot Fwd Pkts" instead of "Total Fwd Packets"); this script
maps them to the 2017 names used everywhere else in the project.

Put the day CSVs in data/raw2018/, then:
    python data/load_cic2018.py --per-class 20000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, FEATURES, SEED  # noqa: E402

RAW_2018 = DATA_DIR / "raw2018"
OUT_2018 = DATA_DIR / "flows_2018.csv"

COLUMN_MAP = {
    "Dst Port": "Destination Port", "Flow Duration": "Flow Duration",
    "Tot Fwd Pkts": "Total Fwd Packets", "Tot Bwd Pkts": "Total Backward Packets",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Flow Byts/s": "Flow Bytes/s", "Flow Pkts/s": "Flow Packets/s",
    "SYN Flag Cnt": "SYN Flag Count", "Pkt Len Std": "Packet Length Std",
    "Init Fwd Win Byts": "Init_Win_bytes_forward", "Active Mean": "Active Mean",
}

LABEL_MAP = {
    "benign": "BENIGN",
    "ddos attack-hoic": "DDoS", "ddos attacks-loic-http": "DDoS",
    "ddos attack-loic-udp": "DDoS", "dos attacks-hulk": "DDoS",
    "dos attacks-goldeneye": "DDoS", "dos attacks-slowloris": "DDoS",
    "dos attacks-slowhttptest": "DDoS",
    "ftp-bruteforce": "BruteForce", "ssh-bruteforce": "BruteForce",
    "brute force -web": "WebAttack", "brute force -xss": "WebAttack",
    "sql injection": "WebAttack",
    "bot": "Botnet",
    "infilteration": "Infiltration", "infiltration": "Infiltration",
}


def load(raw_dir: Path = RAW_2018, per_class: int = 20000) -> pd.DataFrame:
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {raw_dir}")
    parts = []
    for f in files:
        # read in chunks: some day files are > 300 MB
        for chunk in pd.read_csv(f, chunksize=500_000, low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            chunk = chunk.rename(columns=COLUMN_MAP)
            chunk = chunk[chunk["Label"] != "Label"]            # repeated headers
            chunk["Label"] = chunk["Label"].astype(str).str.strip().str.lower().map(LABEL_MAP)
            chunk = chunk.dropna(subset=["Label"])[FEATURES + ["Label"]]
            # sample now to keep memory low; capped again below
            chunk = (chunk.groupby("Label", group_keys=False)
                          .apply(lambda g: g.sample(min(len(g), per_class), random_state=SEED)))
            parts.append(chunk)
        print(f"  loaded {f.name}")
    data = pd.concat(parts, ignore_index=True)
    data[FEATURES] = data[FEATURES].apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data[FEATURES] = data[FEATURES].clip(lower=0)
    data = (data.groupby("Label", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), per_class), random_state=SEED)))
    return data.sample(frac=1, random_state=SEED).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=20000)
    args = ap.parse_args()
    df = load(per_class=args.per_class)
    df.to_csv(OUT_2018, index=False)
    print(f"Wrote {len(df):,} flows to {OUT_2018}")
    print(df["Label"].value_counts().to_string())
