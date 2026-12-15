"""Chunk level cleaning for the 15M Google Maps review file."""
import json

import pandas as pd

from truerate_data.aspects import PLACE_ASPECTS, tag_aspects
from truerate_data.places import VISIT_KEYS
from truerate_data.text import clean_for_bow, has_letters, looks_turkish, normalize, rating_to_label

USECOLS = ["place_id", "place_name", "category", "review_id", "rating", "exact_date",
           "review_text", "reviewer_info", "reviewer_total_reviews", "visit_details"]
SUBRATINGS = {"Yiyecek": "food_rating", "Hizmet": "service_rating", "Atmosfer": "atmosphere_rating"}
MIN_CHARS = 3


def parse_visit(raw):
    out = dict.fromkeys(list(VISIT_KEYS.values()) + list(SUBRATINGS.values()))
    if not isinstance(raw, str) or len(raw) < 3:
        return out
    try:
        data = json.loads(raw)
    except ValueError:
        return out
    if not isinstance(data, dict):
        return out
    for key, col in VISIT_KEYS.items():
        if key in data:
            out[col] = str(data[key])
    for key, col in SUBRATINGS.items():
        value = data.get(key)
        if isinstance(value, (int, float)) and 1 <= value <= 5:
            out[col] = float(value)
    return out


def clean_chunk(chunk):
    log = {"rows_in": len(chunk)}
    df = chunk.dropna(subset=["review_text", "place_id"])
    df = df[pd.to_numeric(df["rating"], errors="coerce").between(1, 5)]
    df = df.assign(rating=df["rating"].astype("int8"), text=df["review_text"].map(normalize))
    df = df[df["text"].map(has_letters)]
    log["drop_empty"] = log["rows_in"] - len(df)

    df = df.assign(text_clean=df["text"].map(clean_for_bow))
    n = len(df)
    df = df[df["text_clean"].str.len() >= MIN_CHARS]
    log["drop_too_short"] = n - len(df)

    n = len(df)
    df = df[df["text"].map(looks_turkish)]
    log["drop_non_turkish"] = n - len(df)

    visit = pd.DataFrame(df["visit_details"].map(parse_visit).tolist(), index=df.index)
    info = df["reviewer_info"].fillna("")
    out = pd.DataFrame({
        "source_place_id": df["place_id"],
        "place_name": df["place_name"],
        "category": df["category"],
        "source_review_id": df["review_id"],
        "text": df["text"],
        "text_clean": df["text_clean"],
        "rating": df["rating"],
        "label": df["rating"].map(rating_to_label),
        "review_date": pd.to_datetime(df["exact_date"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d"),
        "local_guide": info.str.contains("Yerel Rehber"),
        "reviewer_review_count": pd.to_numeric(df["reviewer_total_reviews"], errors="coerce").astype("Int32"),
    })
    out = pd.concat([out, visit], axis=1)
    out["n_words"] = out["text_clean"].str.split().str.len().astype("int32")
    out["aspects"] = out["text_clean"].map(lambda t: tag_aspects(t, PLACE_ASPECTS))
    log["rows_out"] = len(out)
    return out.reset_index(drop=True), log
