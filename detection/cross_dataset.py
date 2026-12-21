"""Phase 1: cross-dataset generalisation test.

A detector that scores 99% on the dataset it was trained on can still fail on
traffic from a different network. This script measures that honestly:

  1. In-domain      train CICIDS2017  -> test CICIDS2017 (held-out part)
  2. Cross-domain   train CICIDS2017  -> test CIC-IDS2018
  3. Reverse        train CIC-IDS2018 -> test CICIDS2017
  4. Adaptation     train CICIDS2017 + 5% labelled CIC-IDS2018 -> test the rest
                    of CIC-IDS2018 (how much a little local data recovers)

Only attack classes present in both datasets are scored (CIC-IDS2018 has no
separate PortScan label). Inputs: data/flows.csv and data/flows_2018.csv
(real: data/load_cicids.py + data/load_cic2018.py; synthetic stand-in:
data/generate_synthetic.py --shifted).

Outputs: results/cross_dataset.csv, results/cross_dataset.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, DATA_DIR, FEATURES, PROCESSED, RESULTS_DIR, SEED  # noqa: E402
from detection.anomaly import AnomalyDetector  # noqa: E402
from detection.train_detector import build_model  # noqa: E402


def xy(df, classes):
    df = df[df.Label.isin(classes)]
    return (df[FEATURES].to_numpy(np.float64),
            df.Label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy())


def score(model, X, y, labels):
    p = model.predict(X)
    return dict(macro_f1=f1_score(y, p, labels=labels, average="macro", zero_division=0),
                attack_recall=recall_score(y != 0, p != 0, zero_division=0),
                false_alarm=float(np.mean(p[y == 0] != 0)),
                **{f"recall_{CLASSES[k]}": recall_score(y == k, p == k, zero_division=0)
                   for k in labels})


def main():
    a = pd.read_csv(PROCESSED)
    b = pd.read_csv(DATA_DIR / "flows_2018.csv")
    shared = [c for c in CLASSES if c in set(a.Label) and c in set(b.Label)]
    labels = [CLASSES.index(c) for c in shared]
    print("Classes in both datasets:", shared)

    Xa, ya = xy(a, shared)
    Xb, yb = xy(b, shared)
    Xa_tr, Xa_te, ya_tr, ya_te = train_test_split(Xa, ya, test_size=0.3, stratify=ya,
                                                  random_state=SEED)
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(Xb, yb, test_size=0.3, stratify=yb,
                                                  random_state=SEED)

    rows = []
    m_a = build_model().fit(Xa_tr, ya_tr)
    rows.append(dict(experiment="In-domain (2017 -> 2017)", **score(m_a, Xa_te, ya_te, labels)))
    rows.append(dict(experiment="Cross-domain (2017 -> 2018)", **score(m_a, Xb_te, yb_te, labels)))

    m_b = build_model().fit(Xb_tr, yb_tr)
    rows.append(dict(experiment="Reverse (2018 -> 2017)", **score(m_b, Xa_te, ya_te, labels)))

    # adaptation: 5% of the 2018 training split, labelled, added to 2017
    Xs, _, ys, _ = train_test_split(Xb_tr, yb_tr, train_size=0.05, stratify=yb_tr,
                                    random_state=SEED)
    m_ad = build_model().fit(np.vstack([Xa_tr, Xs]), np.concatenate([ya_tr, ys]))
    rows.append(dict(experiment="Adapted (2017 + 5% of 2018 -> 2018)",
                     **score(m_ad, Xb_te, yb_te, labels)))

    # anomaly detector trained on 2017 normal traffic: how noisy on 2018?
    ae = AnomalyDetector().fit(Xa_tr[ya_tr == 0])
    an_b = ae.score(Xb_te)
    an_a = ae.score(Xa_te)
    anom = dict(benign_flagged_2017=float(np.mean(an_a[ya_te == 0] > 0.5)),
                benign_flagged_2018=float(np.mean(an_b[yb_te == 0] > 0.5)),
                attacks_flagged_2018=float(np.mean(an_b[yb_te != 0] > 0.5)))

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "cross_dataset.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(df.to_string(index=False))
    print("Anomaly detector (trained on 2017 normal traffic):",
          {k: f"{v:.1%}" for k, v in anom.items()})
    pd.Series(anom).to_csv(RESULTS_DIR / "cross_dataset_anomaly.csv")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df.macro_f1, 0.4, label="Macro F1", color="#2a78d6")
    ax.bar(x + 0.2, df.attack_recall, 0.4, label="Attack recall", color="#1d4f91")
    ax.set_xticks(x, df.experiment, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Cross-dataset generalisation of the threat detector")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "cross_dataset.png", dpi=130)


if __name__ == "__main__":
    main()
