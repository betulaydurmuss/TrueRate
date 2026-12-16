"""Turns per-review and per-clause sentiment into one JSON record per place / product.

Each record starts with the data team's catalogue row exactly as it is in
tr_places.csv / places.csv / products.csv (same column names, same values), plus `domain`
with the same values load_sentiment uses (mekan_tr, mekan, urun). The model adds the
fields in MODEL_FIELDS, named in the same snake_case style; label values are the data's own
(pozitif / notr / negatif) and aspect names are those of the `aspects` column.

Inputs come from data/model/predict/ (see predict_input.py): reviews.parquet, clauses.parquet,
texts.parquet, and for model runs probs.parquet (from predict.py on Kaggle).

    # stand-in from the star-derived label (before the model exists)
    python -m truerate_model.aggregate --source yildiz --sample 120 --out data/model/ornek_cikti.json
    # model predictions; calibration.json holds the class shift tuned on val (optional)
    python -m truerate_model.aggregate --source data/model/predict/probs.parquet --sample 120

Overall scores use whole reviews. Aspect and dish scores use the clause that mentions them
when the review has several clauses ("yemek harika ama garson kaba": lezzet +, servis -),
otherwise the whole review.
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from truerate_data.load import load_places, load_products, load_tr_places

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data" / "model" / "predict"
LABELS = ["negatif", "notr", "pozitif"]
PROB_COLS = ["p_" + lab for lab in LABELS]
MODEL_FIELDS = ["n_analyzed", "sentiment_score", "sentiment_ratio", "aspect_scores",
                "positive_aspects", "negative_aspects", "dish_scores", "positive_dishes", "negative_dishes",
                "example_reviews", "summary"]
CATALOGUES = [  # domain, loader, id column
    ("mekan_tr", load_tr_places, "place_id"),
    ("mekan", load_places, "place_id"),
    ("urun", load_products, "product_id"),
]

PRIOR_WEIGHT = 10        # Bayesian shrinkage for the overall score, in "reviews"
ASPECT_PRIOR_WEIGHT = 5  # same for each aspect / dish score
MIN_ASPECT_REVIEWS = 3   # an aspect needs this many reviews to be called a strength / weakness
MIN_DISH_REVIEWS = 3     # a dish needs this many reviews to be listed
# Thresholds for positive_* / negative_* (aspects and dishes). Chosen against the Istanbul
# reviewers' own food stars: lezzet score 0.79 ~ 4 stars, 0.63 ~ 3 stars (corr. 0.80, 1649 places).
GOOD, BAD = 0.79, 0.63
BELOW_ITEM = 0.15        # ... or this far below the item's own score (products are ~96% positive)
CLAUSE_WEIGHT = 0.5      # aspect / dish sentiment = this * clause + rest * whole review (tuned on val, aspect_eval.py)
EXAMPLES = 2             # example reviews per aspect and label
EXAMPLE_WORDS = (4, 60)  # keep example reviews readable
LEADING_CONTRAST = r"^(?:ama|fakat|ancak|lakin|ne var ki|buna rağmen|oysa)\b[\s,]*"


def load_inputs(source, calibration=None):
    """Reviews and clauses with probabilities attached (clauses inherit the star label in 'yildiz' mode)."""
    reviews = pd.read_parquet(PRED / "reviews.parquet")
    clauses = pd.read_parquet(PRED / "clauses.parquet")
    for df in (reviews, clauses):
        for col in ["aspects", "dishes"]:
            df[col] = df[col].fillna("").astype(str)
    reviews["weight"] = sampling_weights(reviews)

    if source == "yildiz":
        onehot = pd.DataFrame({p: (reviews["label"] == lab).astype("float32") for p, lab in zip(PROB_COLS, LABELS)})
        reviews = pd.concat([reviews, onehot], axis=1)
        clauses = clauses.merge(reviews[["review_id"] + PROB_COLS], on="review_id", how="left")
    else:
        probs = pd.read_parquet(source).set_index("tid")[PROB_COLS]
        if calibration:
            probs = calibrate(probs, calibration)
        reviews = reviews.join(probs, on="tid", how="inner")
        clauses = clauses.join(probs, on="tid", how="inner")

    meta = reviews[["review_id", "item_id", "domain", "weight"]]
    clauses = clauses.merge(meta, on="review_id", how="inner")
    return reviews, clauses


def calibrate(probs, path):
    """Class shift tuned on val (the model was trained on balanced data, real data is mostly positive)."""
    bias = np.array(json.loads(Path(path).read_text())["bias"], dtype="float64")
    logp = np.log(probs.to_numpy(dtype="float64").clip(1e-9)) + bias
    p = np.exp(logp - logp.max(1, keepdims=True))
    return pd.DataFrame(p / p.sum(1, keepdims=True), index=probs.index, columns=PROB_COLS)


def sampling_weights(df):
    """The Turkey-wide subset over-samples negatives and neutrals per place.

    Each review is weighted by (reviews with that star label in the full data) / (in the subset),
    so averages describe the place's real review mix, not the balanced sample.
    """
    places = load_tr_places()[["place_id", "n_reviews", "positive_ratio", "negative_ratio"]]
    full = pd.DataFrame({
        "item_id": places["place_id"],
        "negatif": places["n_reviews"] * places["negative_ratio"],
        "pozitif": places["n_reviews"] * places["positive_ratio"],
    })
    full["notr"] = (places["n_reviews"] - full["negatif"] - full["pozitif"]).clip(lower=0)
    full = full.melt("item_id", var_name="label", value_name="n_full")
    tr = (df["domain"] == "mekan_tr").to_numpy()
    sub = df[tr].groupby(["item_id", "label"]).size().rename("n_sub").reset_index()
    w = sub.merge(full, on=["item_id", "label"], how="left")
    w["w"] = (w["n_full"] / w["n_sub"]).clip(lower=1.0).fillna(1.0)
    key = df[["item_id", "label"]].merge(w[["item_id", "label", "w"]], on=["item_id", "label"], how="left")
    return np.where(tr, key["w"].fillna(1.0).to_numpy(), 1.0)


def score(df):
    """0-1 sentiment score: 1 fully positive, 0.5 neutral, 0 fully negative."""
    return df["p_pozitif"] + 0.5 * df["p_notr"]


def mentions(reviews, clauses, col, clause_weight=CLAUSE_WEIGHT):
    """One row per (review, aspect or dish).

    When the review was split, the sentiment is a blend of the clause that mentions it and the
    whole review (clauses alone lose context; the review alone misses "good food, bad service").
    Otherwise the whole review.
    """
    cols = ["review_id", "item_id", "domain", "weight", "tid", "n_words", col] + PROB_COLS
    split = set(clauses["review_id"])
    whole = reviews[(reviews[col] != "") & ~reviews["review_id"].isin(split)][cols]
    parts = clauses[clauses[col] != ""][cols].merge(
        reviews[["review_id"] + PROB_COLS], on="review_id", suffixes=("", "_review"))
    for p in PROB_COLS:
        parts[p] = clause_weight * parts[p] + (1 - clause_weight) * parts[p + "_review"]
    parts = parts[cols]
    m = pd.concat([whole, parts], ignore_index=True)
    m = m.assign(name=m[col].str.split("|")).explode("name").drop(columns=col)
    # a review counts once per aspect: if two clauses mention it, average them
    agg = {"item_id": "first", "domain": "first", "weight": "first", "tid": "first", "n_words": "first",
           **{p: "mean" for p in PROB_COLS}}
    return m.groupby(["review_id", "name"], sort=False).agg(agg).reset_index()


def shrunk(df, keys, prior, weight):
    df = df.assign(s=score(df))
    df["ws"] = df["weight"] * df["s"]
    g = df.groupby(keys).agg(n=("weight", "size"), w=("weight", "sum"), ws=("ws", "sum")).reset_index()
    g["prior"] = g["item_id"].map(prior)
    g["skor"] = (g["ws"] + weight * g["prior"]) / (g["w"] + weight)
    return g


def aggregate(reviews, clauses, texts=None, prior=None):
    """Returns (overall per item, aspect scores, dish scores, example rows).

    texts: tid -> text lookup for the examples (default: data/model/predict/texts.parquet).
    prior: {domain: score} the overall score is shrunk towards (default: mean of this data).
    """
    r = reviews.assign(s=score(reviews))
    r["ws"] = r["weight"] * r["s"]
    for p in PROB_COLS:
        r["w_" + p] = r["weight"] * r[p]
    g = r.groupby("item_id")
    overall = g.agg(w=("weight", "sum"), ws=("ws", "sum"), n=("weight", "size"), domain=("domain", "first"),
                    **{p: ("w_" + p, "sum") for p in PROB_COLS})
    if prior is None:
        prior = {d: x["ws"].sum() / x["weight"].sum() for d, x in r.groupby("domain")}
    overall["skor"] = (overall["ws"] + PRIOR_WEIGHT * overall["domain"].map(prior)) / (overall["w"] + PRIOR_WEIGHT)
    for p in PROB_COLS:
        overall[p] = overall[p] / overall["w"]

    asp_m = mentions(reviews, clauses, "aspects")
    dish_m = mentions(reviews, clauses, "dishes")
    aspects = shrunk(asp_m, ["item_id", "name"], overall["skor"], ASPECT_PRIOR_WEIGHT)
    dishes = shrunk(dish_m, ["item_id", "name"], overall["skor"], ASPECT_PRIOR_WEIGHT)
    dishes = dishes[dishes["n"] >= MIN_DISH_REVIEWS]

    # product reviews written for another product (retag.py) are not shown as examples
    off = set(reviews.loc[reviews["off_topic"], "review_id"]) if "off_topic" in reviews else set()
    candidates = pd.concat([asp_m, reviews.assign(name="genel")], ignore_index=True)
    examples = pick_examples(candidates[~candidates["review_id"].isin(off)], texts)
    return overall, aspects, dishes, examples


def pick_examples(df, texts=None):
    """Most confident readable texts per item, aspect and label."""
    lo, hi = EXAMPLE_WORDS
    df = df[df["n_words"].between(lo, hi)]
    pos = df[df["p_pozitif"] >= 0.5].assign(lab="pozitif", conf=lambda d: d["p_pozitif"])
    neg = df[df["p_negatif"] >= 0.5].assign(lab="negatif", conf=lambda d: d["p_negatif"])
    both = pd.concat([pos, neg], ignore_index=True)
    both["len_gap"] = (both["n_words"] - 20).abs()
    # Aspects are filled one after another (genel last); within an item a review already shown
    # for another aspect goes to the back of the queue, so the summary sees different reviews
    # when there are any. Then confident first, then mid-length texts (they read best as evidence).
    order = sorted(n for n in both["name"].unique() if n != "genel") + ["genel"]
    used = pd.DataFrame(columns=["item_id", "review_id"])
    parts = []
    for name in order:
        cand = both[both["name"] == name]
        cand = cand.merge(used.assign(seen=True), on=["item_id", "review_id"], how="left")
        cand["seen"] = cand["seen"].fillna(False).astype(bool)
        cand = cand.sort_values(["seen", "conf", "len_gap"], ascending=[True, False, True])
        top = cand.groupby(["item_id", "lab"]).head(EXAMPLES)
        parts.append(top)
        used = pd.concat([used, top[["item_id", "review_id"]]]).drop_duplicates()
    picked = pd.concat(parts)[["item_id", "name", "lab", "review_id", "tid"]]
    if texts is None:
        texts = pd.read_parquet(PRED / "texts.parquet").set_index("tid")["text"]
    picked["text"] = picked["tid"].map(texts).str.replace(LEADING_CONTRAST, "", regex=True, case=False)
    picked["text"] = picked["text"].str[:1].str.upper() + picked["text"].str[1:]
    return picked


def build_records(overall, aspects, dishes, examples, catalogue, source):
    ex = {}
    for r in examples.itertuples():
        slot = ex.setdefault(r.item_id, {}).setdefault(r.name, {"pozitif": [], "negatif": []})
        slot[r.lab].append({"review_id": r.review_id, "text": r.text})
    asp_by_item = {item: d.sort_values("n", ascending=False) for item, d in aspects.groupby("item_id")}
    dish_by_item = {item: d.sort_values("n", ascending=False) for item, d in dishes.groupby("item_id")}
    empty = aspects.iloc[:0]

    def split_good_bad(df, item_score):
        """(positive names, negative names): at or below BAD, or clearly below the item's own
        score, is negative; at or above GOOD and not negative is positive."""
        weak = (df["skor"] <= BAD) | (df["skor"] <= item_score - BELOW_ITEM)
        good = df.loc[(df["skor"] >= GOOD) & ~weak].sort_values("skor", ascending=False)["name"].tolist()
        return good, df.loc[weak].sort_values("skor")["name"].tolist()

    records = []
    for item, row in overall.iterrows():
        a = asp_by_item.get(item, empty)
        d = dish_by_item.get(item, empty)
        good_asp, bad_asp = split_good_bad(a[a["n"] >= MIN_ASPECT_REVIEWS], row["skor"])
        good_dish, bad_dish = split_good_bad(d, row["skor"])
        rec = dict(catalogue.get(item, {"domain": row["domain"]}))
        rec.update({
            "n_analyzed": int(row["n"]),
            "sentiment_score": round(float(row["skor"]), 3),
            "sentiment_ratio": {lab: round(float(row[p]), 3) for lab, p in zip(LABELS, PROB_COLS)},
            "aspect_scores": {r.name: {"score": round(float(r.skor), 3), "n_reviews": int(r.n)}
                              for r in a.itertuples()},
            "positive_aspects": good_asp,
            "negative_aspects": bad_asp,
            "dish_scores": {r.name: {"score": round(float(r.skor), 3), "n_reviews": int(r.n)}
                            for r in d.itertuples()},
            "positive_dishes": good_dish,
            "negative_dishes": bad_dish,
            "example_reviews": ex.get(item, {}),
            "summary": None,
        })
        records.append(rec)
    yildiz = source == "yildiz"
    return {
        "version": "v0-yildiz" if yildiz else "v1-model",
        "created": date.today().isoformat(),
        "description": ("Katalog alanları veri ekibinin CSV'lerinden olduğu gibi alındı. Model alanları "
                        "(sentiment_*, aspect_*, *_aspects, dish_scores, example_reviews) şimdilik yıldız puanından "
                        "türetilen label'dan. Model hazır olunca aynı formatta yenisi gelecek." if yildiz else
                        "Katalog alanları veri ekibinin CSV'lerinden olduğu gibi alındı. Model alanları duygu "
                        "modelinin yorum ve yorum parçası tahminlerinden."),
        "n_records": len(records),
        "records": records,
    }


def clean(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def item_catalogue():
    """{item id: {"domain": ..., <catalogue row exactly as in the CSV>}}"""
    out = {}
    for domain, loader, key in CATALOGUES:
        for row in loader().to_dict("records"):
            out[str(row[key])] = {"domain": domain, **{k: clean(v) for k, v in row.items()}}
    return out


def sample_items(reviews, catalogue, n, seed=42):
    """A spread of busy items: every Turkey-wide group, some Istanbul places, some products."""
    counts = reviews.groupby("item_id").size()
    busy = [i for i in counts[counts >= 15].index if i in catalogue]
    rng = np.random.default_rng(seed)
    picks = []
    tr = pd.DataFrame([(i, catalogue[i]["category_group"]) for i in busy if catalogue[i]["domain"] == "mekan_tr"],
                      columns=["id", "group"])
    per_group = max(1, n // 2 // max(1, tr["group"].nunique()))
    for _, d in tr.groupby("group"):
        picks += list(rng.choice(d["id"], min(per_group, len(d)), replace=False))
    for domain in ["mekan", "urun"]:
        ids = [i for i in busy if catalogue[i]["domain"] == domain]
        picks += list(rng.choice(ids, min(n // 4, len(ids)), replace=False))
    return set(picks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="yildiz", help="'yildiz' or probs.parquet from predict.py")
    ap.add_argument("--calibration", default=None, help="calibration.json with the class shift tuned on val")
    ap.add_argument("--sample", type=int, default=0, help="only this many items (0 = all)")
    ap.add_argument("--out", default="data/model/ornek_cikti.json")
    args = ap.parse_args()

    reviews, clauses = load_inputs(args.source, args.calibration)
    catalogue = item_catalogue()
    if args.sample:
        keep = sample_items(reviews, catalogue, args.sample)
        reviews = reviews[reviews["item_id"].isin(keep)]
        clauses = clauses[clauses["item_id"].isin(keep)]
    overall, aspects, dishes, examples = aggregate(reviews, clauses)
    out = build_records(overall, aspects, dishes, examples, catalogue, args.source)

    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{out['n_records']} kayıt -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
