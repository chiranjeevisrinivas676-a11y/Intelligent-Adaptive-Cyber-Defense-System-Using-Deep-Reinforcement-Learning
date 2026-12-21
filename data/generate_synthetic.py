"""Generate a synthetic, CICIDS2017-like flow dataset.

The columns match the CICIDS2017 feature names used in config.FEATURES, so the
rest of the pipeline works the same way on synthetic and real data. Class
distributions deliberately overlap so the detector is good but not perfect,
which gives the RL agent realistic uncertainty to deal with.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, FEATURES, PROCESSED, SEED  # noqa: E402

# per-class (mean, std) on a log scale for each feature, plus a port choice
PROFILES = {
    #               dur  fwd  bwd  fpl  bpl  Bps  pps  syn  pstd win  act
    "BENIGN":      ([11, 2.0, 2.0, 4.0, 5.0, 8.5, 3.0, 0.3, 4.5, 8.5, 9.0],
                    [2.0, 1.0, 1.0, 1.0, 1.2, 2.0, 1.5, 0.4, 1.2, 1.5, 2.5],
                    [80, 443, 53, 22, 8080, 3389]),
    "DDoS":        ([13, 1.2, 0.5, 2.0, 1.0, 11, 7.5, 0.9, 2.0, 5.5, 4.0],
                    [1.2, 0.6, 0.5, 0.8, 0.8, 1.2, 1.0, 0.3, 1.0, 1.5, 2.5],
                    [80, 443]),
    "PortScan":    ([3.5, 0.3, 0.3, 0.5, 0.5, 6.0, 9.0, 1.0, 0.3, 7.0, 0.5],
                    [1.5, 0.4, 0.4, 0.5, 0.5, 2.0, 1.5, 0.1, 0.4, 2.5, 0.7],
                    list(range(1, 1024))),
    "BruteForce":  ([12, 2.5, 2.4, 2.8, 3.5, 6.0, 2.5, 0.5, 2.8, 8.0, 7.0],
                    [1.0, 0.4, 0.4, 0.5, 0.6, 1.2, 1.0, 0.4, 0.6, 1.0, 2.0],
                    [21, 22]),
    "WebAttack":   ([14, 2.6, 2.0, 5.0, 3.8, 6.5, 1.5, 0.4, 5.0, 8.0, 8.5],
                    [1.5, 0.8, 0.8, 1.0, 1.2, 1.5, 1.2, 0.4, 1.0, 1.2, 2.0],
                    [80, 443, 8080]),
    "Botnet":      ([10, 1.5, 1.4, 3.5, 4.2, 7.0, 3.5, 0.3, 3.8, 6.5, 6.5],
                    [2.5, 0.8, 0.8, 1.2, 1.2, 2.0, 1.5, 0.4, 1.2, 2.0, 3.0],
                    [8080, 6667, 443, 80]),
    "Infiltration": ([13.5, 2.3, 2.0, 4.2, 4.8, 8.0, 2.8, 0.3, 4.3, 8.3, 8.5],
                     [2.0, 1.0, 1.0, 1.0, 1.2, 2.0, 1.5, 0.4, 1.2, 1.5, 2.5],
                     [444, 4444, 443, 80, 135]),
}

COUNTS = {"BENIGN": 30000, "DDoS": 6000, "PortScan": 5000, "BruteForce": 3000,
          "WebAttack": 2500, "Botnet": 2500, "Infiltration": 1500}


def generate(seed: int = SEED, shift: float = 0.0) -> pd.DataFrame:
    """shift > 0 simulates a DIFFERENT network (another dataset): every class's
    feature profile moves by `shift` standard deviations in a random direction,
    like traffic captured with other hardware, users and attack tools."""
    rng = np.random.default_rng(seed)
    shift_rng = np.random.default_rng(seed + 1000)
    frames = []
    for label in CLASSES:
        mean, std, ports = PROFILES[label]
        mean, std = np.array(mean, float), np.array(std, float)
        if shift:
            mean = mean + shift * std * shift_rng.normal(0, 1, len(mean))
            std = std * (1 + 0.3 * shift)
        n = COUNTS[label]
        z = rng.normal(mean, std, size=(n, len(mean)))
        df = pd.DataFrame(np.expm1(np.clip(z, 0, None)), columns=FEATURES[1:])
        df["SYN Flag Count"] = (rng.random(n) < np.clip(np.array(mean)[7], 0, 1)).astype(int)
        df.insert(0, "Destination Port", rng.choice(ports, size=n))
        df["Label"] = label
        frames.append(df)
    data = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=seed)
    return data.reset_index(drop=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifted", action="store_true",
                    help="write a distribution-shifted stand-in for CIC-IDS2018 "
                         "to data/flows_2018.csv (cross-dataset test without real data)")
    args = ap.parse_args()
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    if args.shifted:
        out, df = PROCESSED.parent / "flows_2018.csv", generate(seed=SEED + 7, shift=0.5)
    else:
        out, df = PROCESSED, generate()
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic flows to {out}")
    print(df["Label"].value_counts().to_string())
