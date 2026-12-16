"""TF-IDF + Logistic Regression baseline for 3-class sentiment (the reference BERTurk has to beat).

    python -m truerate_model.baseline

Reads data/model/{train,val,test}.parquet (see prepare.py), writes
data/model/baseline.joblib and data/model/baseline_metrics.json.
Metric: macro F1 (accuracy is misleading on this imbalanced data), overall and per domain.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline, make_union

from truerate_data.text import clean_for_bow

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "model"
LABELS = ["negatif", "notr", "pozitif"]


def build():
    # word n-grams catch phrases ("hiç beğenmedim"); char n-grams catch Turkish suffixes and typos
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300_000, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=300_000, sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(C=2.0, max_iter=1000))


def evaluate(y_true, y_pred, domains):
    out = {
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "per_class_f1": dict(zip(LABELS, f1_score(y_true, y_pred, average=None, labels=LABELS).round(4).tolist())),
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred":
                             confusion_matrix(y_true, y_pred, labels=LABELS).tolist()},
        "per_domain_macro_f1": {},
    }
    for dom in sorted(set(domains)):
        m = domains == dom
        out["per_domain_macro_f1"][dom] = round(f1_score(y_true[m], y_pred[m], average="macro"), 4)
    return out


def _score_chunk(model, texts):
    return model.predict_proba([clean_for_bow(t) for t in texts])


def predict_texts(out=DATA / "predict" / "probs_baseline.parquet", chunk=50_000, jobs=1):
    """Scores data/model/predict/texts.parquet with the baseline, same output shape as predict.py.

    jobs=1 on purpose: each worker holds its own copy of the model and texts, and 4 workers
    ran a 15 GB laptop out of memory.
    """
    model = joblib.load(DATA / "baseline.joblib")
    assert list(model.classes_) == LABELS, model.classes_
    texts = pd.read_parquet(DATA / "predict" / "texts.parquet")
    parts = [texts["text"].iloc[i:i + chunk].tolist() for i in range(0, len(texts), chunk)]
    probs = np.concatenate(Parallel(n_jobs=jobs, verbose=5)(delayed(_score_chunk)(model, p) for p in parts))
    pd.DataFrame({"tid": texts["tid"].to_numpy(), **{f"p_{lab}": probs[:, i] for i, lab in enumerate(LABELS)}}
                 ).to_parquet(out, index=False)
    print(f"{len(texts)} texts -> {out}")


def main():
    if "--predict" in sys.argv:
        return predict_texts()
    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    test = pd.read_parquet(DATA / "test.parquet")

    t0 = time.time()
    model = build().fit(train["text_clean"], train["label"])
    fit_s = time.time() - t0

    metrics = {"model": "tfidf(word 1-2 + char_wb 3-5) + logistic regression", "train_rows": len(train),
               "fit_seconds": round(fit_s)}
    for name, part in [("val", val), ("test", test)]:
        pred = model.predict(part["text_clean"])
        metrics[name] = evaluate(part["label"].to_numpy(), pred, part["domain"].to_numpy())
        print(f"\n== {name} ==")
        print(classification_report(part["label"], pred, labels=LABELS, digits=3))
        print("domain macro F1:", metrics[name]["per_domain_macro_f1"])

    joblib.dump(model, DATA / "baseline.joblib", compress=3)
    (DATA / "baseline_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nfit {fit_s:.0f}s, saved baseline.joblib + baseline_metrics.json")


if __name__ == "__main__":
    main()
