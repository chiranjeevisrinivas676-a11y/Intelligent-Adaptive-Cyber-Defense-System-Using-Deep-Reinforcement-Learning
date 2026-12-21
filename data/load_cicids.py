"""Load CICIDS2017 (MachineLearningCVE CSVs) into the project's unified format.

1. Download "MachineLearningCSV.zip" from the Canadian Institute for
   Cybersecurity (https://www.unb.ca/cic/datasets/ids-2017.html).
2. Unzip the CSV files into data/raw/.
3. Run:  python data/load_cicids.py --per-class 20000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FEATURES, PROCESSED, RAW_DIR, SEED  # noqa: E402

LABEL_MAP = {
    "BENIGN": "BENIGN",
    "DDoS": "DDoS", "DoS Hulk": "DDoS", "DoS GoldenEye": "DDoS",
    "DoS slowloris": "DDoS", "DoS Slowhttptest": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
    "Bot": "Botnet",
    "Infiltration": "Infiltration", "Heartbleed": "Infiltration",
}


def map_label(raw: str) -> str | None:
    raw = str(raw).strip()
    if raw in LABEL_MAP:
        return LABEL_MAP[raw]
    if raw.lower().startswith("web attack"):   # dash encoding varies across files
        return "WebAttack"
    return None


def load(raw_dir: Path = RAW_DIR, per_class: int = 20000) -> pd.DataFrame:
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {raw_dir}")
    parts = []
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.strip()
        df = df[FEATURES + ["Label"]]
        df["Label"] = df["Label"].map(map_label)
        parts.append(df.dropna(subset=["Label"]))
        print(f"  loaded {f.name}: {len(df):,} rows")
    data = pd.concat(parts, ignore_index=True)
    data[FEATURES] = data[FEATURES].apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data[FEATURES] = data[FEATURES].clip(lower=0)
    # cap very large classes so BENIGN / DDoS don't swamp the rest
    data = (data.groupby("Label", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), per_class), random_state=SEED)))
    return data.sample(frac=1, random_state=SEED).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=20000)
    args = ap.parse_args()
    df = load(per_class=args.per_class)
    df.to_csv(PROCESSED, index=False)
    print(f"Wrote {len(df):,} flows to {PROCESSED}")
    print(df["Label"].value_counts().to_string())
