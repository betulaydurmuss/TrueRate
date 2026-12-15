"""Builds the cleaned TrueRate tables from the raw files in data/raw."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from truerate_data import places as pl  # noqa: E402
from truerate_data import products as pr  # noqa: E402
from truerate_data.aspects import PLACE_ASPECTS, PRODUCT_ASPECTS, tag_aspects  # noqa: E402
from truerate_data.load import combine_sentiment  # noqa: E402
from truerate_data.split import assign_split  # noqa: E402
from truerate_data.text import (  # noqa: E402
    clean_for_bow, has_letters, looks_turkish, normalize, rating_to_label,
)

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
SAMPLE = ROOT / "data" / "sample"
MIN_CHARS = 3
CATEGORICAL = {"label", "split", "aspects", "service_type", "meal_type", "spend_per_person",
               "review_date_raw", "review_month", "review_date"}


def clean_reviews(df, text_col, log):
    n0 = len(df)
    df = df.assign(text=df[text_col].map(normalize))
    df = df[df["text"].map(has_letters)]
    log["drop_empty"] = n0 - len(df)

    df = df.assign(text_clean=df["text"].map(clean_for_bow))
    n1 = len(df)
    df = df[df["text_clean"].str.len() >= MIN_CHARS]
    log["drop_too_short"] = n1 - len(df)

    n2 = len(df)
    df = df[df["text"].map(looks_turkish)]
    log["drop_non_turkish"] = n2 - len(df)
    return df


def finish_reviews(df, item_col, prefix, aspects, log):
    n = len(df)
    df = df.drop_duplicates([item_col, "text_clean"])
    log["drop_duplicates"] = n - len(df)
    df = df.reset_index(drop=True)
    df["review_id"] = [prefix + str(i + 1).zfill(7) for i in range(len(df))]
    df["label"] = df["rating"].map(rating_to_label)
    df["n_words"] = df["text_clean"].str.split().str.len().astype("int32")
    df["aspects"] = df["text_clean"].map(lambda t: tag_aspects(t, aspects))
    log["rows_out"] = len(df)
    return df


def build_places(log):
    raw = pd.read_csv(RAW / "gmaps_reviews.csv", low_memory=False)
    log["rows_in"] = len(raw)
    places = pl.build_place_table(raw)
    raw = pl.attach_place_ids(raw, places)
    raw = raw.rename(columns={"review_rating": "rating"})
    raw = clean_reviews(raw, "review_text", log)

    visit = pd.DataFrame(raw["visit_details"].map(pl.parse_visit).tolist(), index=raw.index)
    raw = pd.concat([raw, visit], axis=1)
    raw["review_month"] = raw["review_date"].map(pl.approx_month)
    raw["edited"] = raw["review_date"].astype(str).str.contains("düzenlendi")

    df = finish_reviews(raw, "place_id", "PR", PLACE_ASPECTS, log)
    cols = ["review_id", "place_id", "text", "text_clean", "rating", "label", "food_rating",
            "service_rating", "atmosphere_rating", "service_type", "meal_type", "spend_per_person",
            "review_date", "review_month", "edited", "n_words", "aspects"]
    df = df[cols].rename(columns={"review_date": "review_date_raw"})
    summary = pl.summarize_places(places, df)
    return summary, df


def build_products(log):
    raw = pd.read_csv(RAW / "trendyol_reviews.csv", encoding="utf-8-sig")
    log["rows_in"] = len(raw)
    products = pr.build_product_table(raw)
    raw = raw.merge(products[["product_url", "product_id"]], on="product_url", how="inner")
    raw = raw.rename(columns={"point": "rating"})
    raw = clean_reviews(raw, "comment", log)
    raw["review_date"] = raw["date"].map(pr.parse_tr_date)

    df = finish_reviews(raw, "product_id", "UR", PRODUCT_ASPECTS, log)
    cols = ["review_id", "product_id", "text", "text_clean", "rating", "label", "image_count",
            "review_date", "n_words", "aspects"]
    df = df[cols]
    summary = pr.summarize_products(products, df)
    return summary, df


def add_splits(place_reviews, product_reviews):
    both = pd.concat([
        place_reviews[["text_clean", "label"]],
        product_reviews[["text_clean", "label"]],
    ])
    # identical texts always land in the same split, so no sentence leaks into test
    unique = (
        both.groupby(["text_clean", "label"]).size().rename("n").reset_index()
        .sort_values("n", ascending=False).drop_duplicates("text_clean")
    )
    unique["split"] = assign_split(unique, "label")
    lookup = dict(zip(unique["text_clean"], unique["split"]))
    place_reviews["split"] = place_reviews["text_clean"].map(lookup)
    product_reviews["split"] = product_reviews["text_clean"].map(lookup)


def write_parquet(df, path):
    # categorical columns + high zstd level keep every file under GitHub's 100 MB limit
    df = df.copy()
    for col in df.columns:
        if col.endswith("_id") and col != "review_id" or col in CATEGORICAL:
            df[col] = df[col].astype("category")
    df.to_parquet(path, index=False, compression="zstd", compression_level=19)


def describe(df):
    return {
        "rows": int(len(df)),
        "labels": {k: int(v) for k, v in df["label"].value_counts().items()},
        "splits": {k: int(v) for k, v in df["split"].value_counts().items()},
        "median_words": float(df["n_words"].median()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SAMPLE.mkdir(parents=True, exist_ok=True)
    log = {"places": {}, "products": {}}

    print("places ...")
    places, place_reviews = build_places(log["places"])
    print("products ...")
    products, product_reviews = build_products(log["products"])
    add_splits(place_reviews, product_reviews)
    sentiment = combine_sentiment(place_reviews, product_reviews)

    places.to_csv(OUT / "places.csv", index=False)
    products.to_csv(OUT / "products.csv", index=False)
    write_parquet(place_reviews, OUT / "place_reviews.parquet")
    write_parquet(product_reviews, OUT / "product_reviews.parquet")

    place_reviews.sample(500, random_state=42).to_csv(SAMPLE / "place_reviews_sample.csv", index=False)
    product_reviews.sample(500, random_state=42).to_csv(SAMPLE / "product_reviews_sample.csv", index=False)

    stats = {
        "cleaning": log,
        "places": {"items": int(len(places)), "category_groups": places["category_group"].value_counts().to_dict(),
                   "with_district": int(places["district"].notna().sum())},
        "products": {"items": int(len(products)), "categories": products["category"].value_counts().to_dict()},
        "place_reviews": describe(place_reviews),
        "product_reviews": describe(product_reviews),
        "sentiment": {"rows": int(len(sentiment)),
                      "labels": {k: int(v) for k, v in sentiment["label"].value_counts().items()}},
    }
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
