"""Helpers for reading the processed TrueRate tables."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
SENTIMENT_COLS = ["review_id", "domain", "item_id", "text", "text_clean", "rating", "label", "split"]


def load_places():
    return pd.read_csv(DATA_DIR / "places.csv")


def load_products():
    return pd.read_csv(DATA_DIR / "products.csv")


def load_place_reviews(columns=None):
    return pd.read_parquet(DATA_DIR / "place_reviews.parquet", columns=columns)


def load_product_reviews(columns=None):
    return pd.read_parquet(DATA_DIR / "product_reviews.parquet", columns=columns)


def combine_sentiment(place_reviews, product_reviews):
    a = place_reviews.assign(domain="mekan").rename(columns={"place_id": "item_id"})
    b = product_reviews.assign(domain="urun").rename(columns={"product_id": "item_id"})
    return pd.concat([a[SENTIMENT_COLS], b[SENTIMENT_COLS]], ignore_index=True)


def load_sentiment(split=None, domain=None):
    """Both domains in one frame: review_id, domain, item_id, text, text_clean, rating, label, split."""
    cols = ["review_id", "text", "text_clean", "rating", "label", "split"]
    df = combine_sentiment(
        load_place_reviews(cols + ["place_id"]),
        load_product_reviews(cols + ["product_id"]),
    )
    if domain is not None:
        df = df[df["domain"] == domain]
    if split is not None:
        df = df[df["split"] == split]
    return df.reset_index(drop=True)
