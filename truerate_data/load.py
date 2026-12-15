"""Helpers for reading the processed TrueRate tables."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
FULL_DIR = ROOT / "data" / "full"
SENTIMENT_COLS = ["review_id", "domain", "item_id", "text", "text_clean", "rating", "label", "split"]
REVIEW_COLS = ["review_id", "text", "text_clean", "rating", "label", "split"]
DEFAULT_SOURCES = ("mekan_tr", "urun")


def load_places():
    """Istanbul places from the 838k set, with food / service / atmosphere averages."""
    return pd.read_csv(DATA_DIR / "places.csv")


def load_tr_places():
    """Turkey-wide place catalogue (81 provinces) with coordinates."""
    return pd.read_csv(DATA_DIR / "tr_places.csv")


def load_products():
    return pd.read_csv(DATA_DIR / "products.csv")


def load_place_reviews(columns=None):
    return pd.read_parquet(DATA_DIR / "place_reviews.parquet", columns=columns)


def load_product_reviews(columns=None):
    return pd.read_parquet(DATA_DIR / "product_reviews.parquet", columns=columns)


def load_tr_place_reviews(columns=None, full=False):
    """Balanced subset kept in the repo; full=True reads the local full build in data/full."""
    folder = FULL_DIR / "tr_place_reviews" if full else DATA_DIR / "tr_place_reviews"
    parts = sorted(folder.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no parquet files in {folder}")
    return pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True)


def _as_sentiment(df, domain, item_col):
    df = df.assign(domain=domain).rename(columns={item_col: "item_id"})
    for col in ["item_id", "label", "split"]:
        df[col] = df[col].astype(str)
    return df[SENTIMENT_COLS]


def combine_sentiment(place_reviews, product_reviews):
    return pd.concat([
        _as_sentiment(place_reviews, "mekan", "place_id"),
        _as_sentiment(product_reviews, "urun", "product_id"),
    ], ignore_index=True)


def load_sentiment(split=None, sources=DEFAULT_SOURCES, dedupe=True):
    """Reviews from the chosen sources in one frame.

    sources: any of "mekan_tr" (Turkey-wide places), "mekan" (Istanbul 838k set), "urun" (products).
    Overlapping sources share texts; dedupe drops repeated text_clean values (splits already agree).
    """
    frames = []
    if "mekan_tr" in sources:
        frames.append(_as_sentiment(load_tr_place_reviews(REVIEW_COLS + ["place_id"]), "mekan_tr", "place_id"))
    if "mekan" in sources:
        frames.append(_as_sentiment(load_place_reviews(REVIEW_COLS + ["place_id"]), "mekan", "place_id"))
    if "urun" in sources:
        frames.append(_as_sentiment(load_product_reviews(REVIEW_COLS + ["product_id"]), "urun", "product_id"))
    df = pd.concat(frames, ignore_index=True)
    if split is not None:
        df = df[df["split"] == split]
    if dedupe:
        df = df.drop_duplicates("text_clean")
    return df.reset_index(drop=True)
