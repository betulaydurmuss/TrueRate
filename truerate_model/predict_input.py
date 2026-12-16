"""Prepares the texts the trained model has to score, and the maps that tie scores back to reviews.

    python -m truerate_model.predict_input

Writes to data/model/predict/:
    texts.parquet    tid, text            every unique review text and clause text (upload to Kaggle)
    reviews.parquet  review_id, domain, item_id, label, n_words, aspects, dishes, tid
    clauses.parquet  review_id, clause_no, aspects, dishes, n_words, tid

Clauses are only kept for reviews with more than one clause and only when the clause mentions
an aspect or a dish; a one-clause review is its own clause. Aspect names come from the data
team's keyword lists (truerate_data.aspects); dishes only for restaurant / cafe items.
"""
import json
from pathlib import Path

import pandas as pd

from truerate_data.aspects import PLACE_ASPECTS, PRODUCT_ASPECTS, tag_aspects
from truerate_data.load import (
    load_place_reviews, load_places, load_product_reviews, load_tr_place_reviews, load_tr_places,
)
from truerate_data.text import clean_for_bow
from truerate_model.clauses import split_clauses
from truerate_model.dishes import find_dishes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "model" / "predict"
FOOD_GROUPS = {"Restoran", "Kafe & Tatlı"}
READ_MORE = "Devamını Oku"


def load_reviews():
    cols = ["review_id", "text", "text_clean", "label", "n_words", "aspects"]
    frames = []
    for domain, loader, key in [("mekan_tr", load_tr_place_reviews, "place_id"),
                                ("mekan", load_place_reviews, "place_id"),
                                ("urun", load_product_reviews, "product_id")]:
        frames.append(loader(cols + [key]).rename(columns={key: "item_id"}).assign(domain=domain))
    df = pd.concat(frames, ignore_index=True)
    for col in ["review_id", "item_id", "label", "aspects"]:
        df[col] = df[col].astype(str).replace("nan", "")
    cut = df["text"].str.endswith(READ_MORE)
    df.loc[cut, "text"] = df.loc[cut, "text"].str.slice(0, -len(READ_MORE)).str.rstrip() + "…"
    df.loc[cut, "text_clean"] = df.loc[cut, "text_clean"].str.removesuffix("devamını oku").str.rstrip()
    return df


def food_items():
    tr, ist = load_tr_places(), load_places()
    return set(tr.loc[tr["category_group"].isin(FOOD_GROUPS), "place_id"]) | \
        set(ist.loc[ist["category_group"].isin(FOOD_GROUPS), "place_id"])


def build_clauses(df, food):
    rows = []
    for review_id, domain, item_id, text in zip(df["review_id"], df["domain"], df["item_id"], df["text"]):
        parts = split_clauses(text)
        if len(parts) < 2:
            continue
        aspects = PRODUCT_ASPECTS if domain == "urun" else PLACE_ASPECTS
        is_food = item_id in food
        for i, part in enumerate(parts):
            clean = clean_for_bow(part)
            asp = tag_aspects(clean, aspects)
            dish = find_dishes(clean) if is_food else ""
            if asp or dish:
                rows.append((review_id, i, part, asp, dish, len(clean.split())))
    return pd.DataFrame(rows, columns=["review_id", "clause_no", "text", "aspects", "dishes", "n_words"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_reviews()
    food = food_items()
    is_food = df["item_id"].isin(food)
    df["dishes"] = ""
    df.loc[is_food, "dishes"] = df.loc[is_food, "text_clean"].map(find_dishes)
    print(f"{len(df)} reviews, {int(is_food.sum())} at restaurants / cafes", flush=True)

    clauses = build_clauses(df, food)
    print(f"{len(clauses)} clauses with an aspect or a dish", flush=True)

    texts = pd.Index(pd.concat([df["text"], clauses["text"]]).unique())
    df["tid"] = texts.get_indexer(df["text"])
    clauses["tid"] = texts.get_indexer(clauses["text"])
    pd.DataFrame({"tid": range(len(texts)), "text": texts}).to_parquet(
        OUT / "texts.parquet", index=False, compression="zstd")
    df[["review_id", "domain", "item_id", "label", "n_words", "aspects", "dishes", "tid"]].to_parquet(
        OUT / "reviews.parquet", index=False, compression="zstd")
    clauses.drop(columns="text").to_parquet(OUT / "clauses.parquet", index=False, compression="zstd")

    stats = {"reviews": len(df), "clauses": len(clauses), "unique_texts": len(texts),
             "clauses_by_domain": clauses.merge(df[["review_id", "domain"]], on="review_id")["domain"]
             .value_counts().to_dict()}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
