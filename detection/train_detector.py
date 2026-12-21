"""Train the threat detection layer: Random Forest classifier + autoencoder
anomaly detector + uncertainty estimate.

The detection layer says WHAT the traffic probably is and HOW SURE it is.
The RL agents decide WHAT TO DO about it.

For every held-out flow the environment gets three signals:
  proba        Random Forest class probabilities (7 classes)
  uncertainty  fraction of the forest's trees that disagree with the vote
               (0 = all trees agree, high = the model is guessing)
  anomaly      autoencoder score (how unlike normal traffic the flow is)

Usage:
  python detection/train_detector.py                       # normal
  python detection/train_detector.py --zero-day WebAttack  # hide one class

The --zero-day run trains the classifier WITHOUT that attack class and writes
data/test_pool_zeroday_<Class>.npz, used to test how the defence copes with an attack
it has never seen.

Outputs:
  models/detector.joblib, models/anomaly.joblib
  data/test_pool.npz (or test_pool_zeroday.npz)
  results/detector_report.txt, results/confusion_matrix.png
"""
import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (CLASSES, DATA_DIR, FEATURES, MODELS_DIR, PROCESSED,  # noqa: E402
                    RESULTS_DIR, SEED)
from detection.anomaly import AnomalyDetector  # noqa: E402

N_CLASSES = len(CLASSES)


def build_model():
    return make_pipeline(
        FunctionTransformer(np.log1p),          # flow features are heavy-tailed
        StandardScaler(),
        RandomForestClassifier(n_estimators=150, max_depth=18, n_jobs=-1,
                               class_weight="balanced_subsample",
                               random_state=SEED),
    )


def full_proba(model, X):
    """predict_proba padded to all 7 classes (a class missing from training,
    e.g. a held-out zero-day, gets probability 0)."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), N_CLASSES), dtype=np.float32)
    out[:, model.classes_] = p
    return out


def tree_disagreement(model, X, batch=20000):
    """Share of trees whose vote differs from the forest's final answer."""
    rf = model[-1]
    Z = model[:-1].transform(X)
    out = np.empty(len(X), dtype=np.float32)
    for i in range(0, len(X), batch):
        z = Z[i:i + batch]
        votes = np.stack([t.predict(z) for t in rf.estimators_])   # trees x n
        final = rf.predict_proba(z).argmax(1)
        out[i:i + batch] = (votes != final).mean(0)
    return out


def split(df):
    X = df[FEATURES].to_numpy(dtype=np.float64)
    y = df["Label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)


def main(zero_day=None, data_path=PROCESSED):
    df = pd.read_csv(data_path)
    X_tr, X_te, y_tr, y_te = split(df)

    keep = np.ones(len(y_tr), bool)
    if zero_day:
        keep = y_tr != CLASSES.index(zero_day)
        print(f"Zero-day mode: training WITHOUT '{zero_day}' "
              f"({(~keep).sum():,} training flows removed)")
    model = build_model().fit(X_tr[keep], y_tr[keep])
    proba = full_proba(model, X_te)
    pred = proba.argmax(1)
    unc = tree_disagreement(model, X_te)

    anomaly_path = MODELS_DIR / "anomaly.joblib"
    if zero_day and anomaly_path.exists():
        ae = joblib.load(anomaly_path)               # trained on BENIGN only
    else:
        ae = AnomalyDetector().fit(X_tr[y_tr == 0])
    anom = ae.score(X_te)

    report = classification_report(y_te, pred, labels=range(N_CLASSES),
                                   target_names=CLASSES, digits=3, zero_division=0)
    lines = [report, "", "Anomaly score (mean) and share above alert threshold per class:"]
    for k, c in enumerate(CLASSES):
        m = y_te == k
        lines.append(f"  {c:13s} mean={anom[m].mean():.2f}  flagged={np.mean(anom[m] > 0.5):.0%}"
                     f"  tree-disagreement={unc[m].mean():.2f}")
    text = "\n".join(lines)
    print(text)

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    tag = f"_zeroday_{zero_day}" if zero_day else ""
    if not zero_day:
        joblib.dump(model, MODELS_DIR / "detector.joblib", compress=3)
        joblib.dump(ae, anomaly_path)
    (RESULTS_DIR / f"detector_report{tag}.txt").write_text(text)
    np.savez_compressed(DATA_DIR / f"test_pool{tag}.npz", X=X_te.astype(np.float32),
                        y=y_te, proba=proba, uncertainty=unc, anomaly=anom)

    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred, labels=range(N_CLASSES), display_labels=CLASSES,
        normalize="true", values_format=".2f", cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Threat classifier - normalized confusion matrix"
                 + (f"\n(zero-day: trained without {zero_day})" if zero_day else ""))
    plt.xticks(rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"confusion_matrix{tag}.png", dpi=130)
    plt.close(fig)
    print(f"Saved detector outputs{' (zero-day)' if zero_day else ''}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zero-day", choices=CLASSES[1:], default=None)
    args = ap.parse_args()
    main(args.zero_day)
