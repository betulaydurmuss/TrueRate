"""Tunes the class shift on validation predictions and reports test scores with and without it.

The models are trained on balanced data, but real reviews are mostly positive, so out of the
box they say "notr" / "negatif" too often. A shift b is added to log-probabilities
(pred = argmax(log p + b)); b is chosen on val to maximise macro F1 and only then applied to test.

    python -m truerate_model.calibrate --val val_predictions.parquet --test test_predictions.parquet \
        --out data/model/calibration_berturk.json

Prediction files need: label, domain, p_negatif, p_notr, p_pozitif.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

LABELS = np.array(["negatif", "notr", "pozitif"])
PROB_COLS = ["p_" + lab for lab in LABELS]
GRID = np.arange(-3.0, 1.01, 0.25)


def predict(df, bias):
    return LABELS[(np.log(df[PROB_COLS].to_numpy().clip(1e-9)) + bias).argmax(1)]


def tune(val):
    best = (-1.0, np.zeros(3))
    for bn in GRID:
        for bt in GRID:
            b = np.array([bn, bt, 0.0])
            f = f1_score(val["label"], predict(val, b), average="macro")
            if f > best[0]:
                best = (f, b)
    return best


def report(df, bias):
    pred = predict(df, bias)
    y = df["label"].to_numpy()
    return {
        "macro_f1": round(f1_score(y, pred, average="macro"), 4),
        "accuracy": round(accuracy_score(y, pred), 4),
        "per_class_f1": dict(zip(LABELS.tolist(), f1_score(y, pred, average=None, labels=LABELS).round(4).tolist())),
        "per_domain_macro_f1": {d: round(f1_score(y[m], pred[m], average="macro"), 4)
                                for d in sorted(df["domain"].unique()) for m in [df["domain"].to_numpy() == d]},
        "confusion_matrix": {"labels": LABELS.tolist(),
                             "rows_true_cols_pred": confusion_matrix(y, pred, labels=LABELS).tolist()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    val = pd.read_parquet(args.val)
    best_f1, bias = tune(val)
    out = {"bias": bias.tolist(), "labels": LABELS.tolist(), "val_macro_f1_raw": report(val, np.zeros(3))["macro_f1"],
           "val_macro_f1_tuned": round(best_f1, 4)}
    if args.test:
        test = pd.read_parquet(args.test)
        out["test_raw"] = report(test, np.zeros(3))
        out["test_tuned"] = report(test, bias)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("test")}, indent=2))
    if args.test:
        for k in ["test_raw", "test_tuned"]:
            print(k, {x: out[k][x] for x in ["macro_f1", "per_class_f1", "per_domain_macro_f1"]})


if __name__ == "__main__":
    main()
