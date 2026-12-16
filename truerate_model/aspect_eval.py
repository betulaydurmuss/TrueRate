"""Measures aspect-level sentiment against the reviewers' own sub-ratings (Istanbul set, test split).

Reviewers of the 838k Istanbul set often rate food, service and atmosphere separately. Those
sub-ratings are the ground truth for three aspects: lezzet <- food_rating, servis <- service_rating,
ortam <- atmosphere_rating (1-2 negatif, 3 notr, 4-5 pozitif). For every test review that mentions
the aspect and has its sub-rating, two predictions are compared:
    whole review : the review's own sentiment is used for the aspect
    clause       : the sentiment of the clause that mentions the aspect (what aggregate.py uses)
"mixed" = reviews whose sub-ratings disagree with the overall star label, where clauses should help.

    python -m truerate_model.aspect_eval --probs data/model/predict/probs.parquet \
        --calibration data/model/calibration_berturk.json --out data/model/aspect_eval_berturk.json
    python -m truerate_model.aspect_eval --baseline ...   # score the needed texts with TF-IDF first
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from truerate_data.load import load_place_reviews
from truerate_data.text import clean_for_bow, rating_to_label
from truerate_model.aggregate import PRED, PROB_COLS, calibrate

ROOT = Path(__file__).resolve().parents[1]
LABELS = np.array(["negatif", "notr", "pozitif"])
SUBRATING = {"lezzet": "food_rating", "servis": "service_rating", "ortam": "atmosphere_rating"}


ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def ground_truth():
    """(review_id, aspect, true label, star label, split) for Istanbul val/test reviews with a sub-rating."""
    df = load_place_reviews(["review_id", "label", "split"] + list(SUBRATING.values()))
    df = df[df["split"].astype(str).isin(["val", "test"])]
    rows = []
    for aspect, col in SUBRATING.items():
        d = df[df[col].notna()]
        rows.append(pd.DataFrame({"review_id": d["review_id"].astype(str), "aspect": aspect,
                                  "truth": d[col].map(rating_to_label), "star": d["label"].astype(str),
                                  "split": d["split"].astype(str)}))
    return pd.concat(rows, ignore_index=True)


def mentions(truth):
    """Which tid gives the whole-review and the clause prediction for each (review, aspect)."""
    reviews = pd.read_parquet(PRED / "reviews.parquet", columns=["review_id", "aspects", "tid"])
    clauses = pd.read_parquet(PRED / "clauses.parquet", columns=["review_id", "aspects", "tid"])
    ids = set(truth["review_id"])
    reviews = reviews[reviews["review_id"].isin(ids)]
    clauses = clauses[clauses["review_id"].isin(ids)]
    split = set(clauses["review_id"])

    whole = reviews.assign(aspect=reviews["aspects"].fillna("").str.split("|")).explode("aspect")
    clause = clauses.assign(aspect=clauses["aspects"].fillna("").str.split("|")).explode("aspect")
    # the aspect must be mentioned: in a clause when the review was split, else in the review
    mentioned = pd.concat([whole[~whole["review_id"].isin(split)][["review_id", "aspect", "tid"]],
                           clause[["review_id", "aspect", "tid"]]])
    m = truth.merge(mentioned.rename(columns={"tid": "clause_tid"}), on=["review_id", "aspect"])
    return m.merge(reviews[["review_id", "tid"]].rename(columns={"tid": "review_tid"}), on="review_id")


def baseline_probs(tids):
    import joblib
    model = joblib.load(ROOT / "data" / "model" / "baseline.joblib")
    texts = pd.read_parquet(PRED / "texts.parquet")
    texts = texts[texts["tid"].isin(tids)]
    p = model.predict_proba(texts["text"].map(clean_for_bow))
    return pd.DataFrame(p, index=texts["tid"].to_numpy(), columns=PROB_COLS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default=None, help="probs.parquet from predict.py")
    ap.add_argument("--baseline", action="store_true", help="score the needed texts with the TF-IDF baseline")
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = mentions(ground_truth())
    tids = set(m["clause_tid"]) | set(m["review_tid"])
    if args.baseline:
        probs = baseline_probs(tids)
    else:
        probs = pd.read_parquet(args.probs).set_index("tid")[PROB_COLS]
        probs = probs[probs.index.isin(tids)]
    if args.calibration:
        probs = calibrate(probs, args.calibration)
    # a review mentioning the aspect in two clauses: keep one row per review and aspect
    m = m[m["review_tid"].isin(probs.index) & m["clause_tid"].isin(probs.index)]
    m = m.drop_duplicates(["review_id", "aspect"]).reset_index(drop=True)
    p_review = probs.loc[m["review_tid"]].to_numpy()
    p_clause = probs.loc[m["clause_tid"]].to_numpy()

    def blend(alpha):
        """alpha = weight of the clause; 0 = whole review only, 1 = clause only."""
        return LABELS[(alpha * p_clause + (1 - alpha) * p_review).argmax(1)]

    val, test = (m["split"] == "val").to_numpy(), (m["split"] == "test").to_numpy()
    tuning = {a: round(f1_score(m["truth"][val], blend(a)[val], average="macro"), 4) for a in ALPHAS}
    best = max(tuning, key=tuning.get)
    m["by_review"], m["by_clause"], m["blend"] = blend(0.0), blend(1.0), blend(best)

    def scores(d):
        return {"n": len(d),
                "star_label_macro_f1": round(f1_score(d["truth"], d["star"], average="macro"), 4),
                "whole_review_macro_f1": round(f1_score(d["truth"], d["by_review"], average="macro"), 4),
                "clause_macro_f1": round(f1_score(d["truth"], d["by_clause"], average="macro"), 4),
                "blend_macro_f1": round(f1_score(d["truth"], d["blend"], average="macro"), 4)}

    t = m[test]
    mixed = t["truth"] != t["star"]
    out = {"clause_weight": best, "val_tuning": tuning, "test_all": scores(t), "test_mixed_reviews": scores(t[mixed]),
           "test_per_aspect": {a: scores(d) for a, d in t.groupby("aspect")}}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
