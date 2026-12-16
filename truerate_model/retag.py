"""Re-tags aspects with the corrected tagger and flags product reviews written for another product.

    python -m truerate_model.retag      # after predict_input.py; texts / tids are left untouched

Updates data/model/predict/reviews.parquet and clauses.parquet in place:
- aspects      re-computed with truerate_model.aspect_tags (false matches and off-category
               aspects removed); the previous value is kept in aspects_raw
- off_topic    (reviews) product review that uses at least 2 words typical of another product
               category, e.g. "38 beden aldım, kumaşı güzel" under a bracelet. The source data has
               a few of these (~0.1%); they are only kept out of example_reviews, scores are unchanged.
Only the aspects / off_topic columns change, so probs.parquet from Kaggle stays valid.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from truerate_data.load import (
    load_place_reviews, load_places, load_product_reviews, load_products, load_tr_place_reviews, load_tr_places,
)
from truerate_data.text import clean_for_bow
from truerate_model.aspect_tags import tag
from truerate_model.predict_input import OUT as PRED

TYPICAL_SHARE = 0.9   # a word is typical of a category if >= 90% of the reviews using it are there
TYPICAL_MIN = 50      # ... and it is used in at least 50 reviews
FOREIGN_WORDS = 2     # words of another category needed to flag a review


def categories():
    """item_id -> category_group (places) or category (products)."""
    out = {}
    for table, key, col in [(load_tr_places(), "place_id", "category_group"),
                            (load_places(), "place_id", "category_group"),
                            (load_products(), "product_id", "category")]:
        out.update(zip(table[key].astype(str), table[col]))
    return out


SOURCES = [("mekan_tr", load_tr_place_reviews, "place_id"), ("mekan", load_place_reviews, "place_id"),
           ("urun", load_product_reviews, "product_id")]


def source_text_clean(loader, key):
    """review_id, item_id, text_clean of one source (one at a time keeps memory low)."""
    df = loader(["review_id", key, "text_clean"])
    df["review_id"] = df["review_id"].astype(str)
    df[key] = df[key].astype(str)
    df["text_clean"] = df["text_clean"].str.removesuffix("devamını oku").str.rstrip()
    return df


def off_topic(texts, cats):
    """Boolean per product review: uses FOREIGN_WORDS+ words typical of another product category."""
    cv = CountVectorizer(min_df=30, binary=True, dtype=np.int32)
    X = cv.fit_transform(texts)
    names = sorted(set(cats))
    code = np.array([names.index(c) for c in cats])
    counts = np.vstack([np.asarray(X[code == i].sum(0)).ravel() for i in range(len(names))]).astype(float)
    typical = (counts / counts.sum(0) >= TYPICAL_SHARE) & (counts.sum(0) >= TYPICAL_MIN)
    hits = np.asarray((X @ sp.csr_matrix(typical.T.astype(np.float32))).todense())
    hits[np.arange(len(code)), code] = 0
    return (hits >= FOREIGN_WORDS).any(1)


def main():
    reviews = pd.read_parquet(PRED / "reviews.parquet")
    clauses = pd.read_parquet(PRED / "clauses.parquet")
    cat = categories()

    if "aspects_raw" not in reviews:
        reviews["aspects_raw"] = reviews["aspects"]
    new_aspects, flagged = {}, set()
    for domain, loader, key in SOURCES:
        src = source_text_clean(loader, key)
        tags = [tag(t, domain, cat.get(i)) for t, i in zip(src["text_clean"], src[key])]
        new_aspects.update(zip(src["review_id"], tags))
        if domain == "urun":
            flags = off_topic(src["text_clean"].tolist(), [cat.get(i) for i in src[key]])
            flagged = set(src["review_id"][flags])
        del src, tags
        print(f"{domain} re-tagged", flush=True)
    reviews["aspects"] = reviews["review_id"].map(new_aspects).fillna("")
    reviews["off_topic"] = reviews["review_id"].isin(flagged)
    del new_aspects

    if "aspects_raw" not in clauses:
        clauses["aspects_raw"] = clauses["aspects"]
    meta = reviews.set_index("review_id")[["domain", "item_id"]].reindex(clauses["review_id"])
    wanted = set(clauses["tid"])
    texts = pd.read_parquet(PRED / "texts.parquet")
    texts = texts[texts["tid"].isin(wanted)].set_index("tid")["text"]
    clauses["aspects"] = [tag(clean_for_bow(texts[t]), d, cat.get(i))
                          for t, d, i in zip(clauses["tid"], meta["domain"], meta["item_id"])]
    del texts, meta
    print("clauses re-tagged", flush=True)

    reviews.to_parquet(PRED / "reviews.parquet", index=False, compression="zstd")
    clauses.to_parquet(PRED / "clauses.parquet", index=False, compression="zstd")

    def changed(df):
        return int((df["aspects"] != df["aspects_raw"]).sum())
    print(f"reviews: {changed(reviews)} of {len(reviews)} changed aspects, {int(reviews['off_topic'].sum())} off-topic")
    print(f"clauses: {changed(clauses)} of {len(clauses)} changed aspects")


if __name__ == "__main__":
    main()
