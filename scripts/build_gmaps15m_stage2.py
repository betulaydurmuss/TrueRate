"""Stage 2: deduplicates the cleaned parts, assigns ids, splits and locations, and builds the place table."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from truerate_data.geo import Locator, place_id_to_latlng  # noqa: E402
from truerate_data.places import category_group  # noqa: E402

INTERIM = ROOT / "data" / "interim" / "gmaps15m"
PROCESSED = ROOT / "data" / "processed"
FULL = ROOT / "data" / "full" / "tr_place_reviews"

REVIEW_COLS = ["review_id", "place_id", "text", "text_clean", "rating", "label", "food_rating",
               "service_rating", "atmosphere_rating", "service_type", "meal_type", "spend_per_person",
               "review_date", "local_guide", "reviewer_review_count", "n_words", "aspects", "split"]


def hash_split(texts):
    """Deterministic 80/10/10 split from a text hash, so the same text always gets the same split."""
    bucket = pd.util.hash_pandas_object(texts, index=False).to_numpy() % 100
    return np.where(bucket < 80, "train", np.where(bucket < 90, "val", "test"))


def existing_splits():
    lookup = {}
    for name in ["place_reviews.parquet", "product_reviews.parquet"]:
        df = pd.read_parquet(PROCESSED / name, columns=["text_clean", "split"])
        lookup.update(zip(df["text_clean"], df["split"].astype(str)))
    return lookup


def build_places(parts):
    frames = [pd.read_parquet(p, columns=["source_place_id", "place_name", "category"]) for p in parts]
    raw = pd.concat(frames, ignore_index=True)
    places = raw.groupby("source_place_id", sort=True).agg(
        name=("place_name", "first"), category=("category", "first"))
    places = places.reset_index()
    places["place_id"] = ["GP" + str(i + 1).zfill(6) for i in range(len(places))]
    places["category_group"] = places["category"].map(category_group)

    coords = places["source_place_id"].map(place_id_to_latlng)
    places["lat"] = [c[0] for c in coords]
    places["lng"] = [c[1] for c in coords]
    provs, dists = Locator().locate(places["lat"].astype(float), places["lng"].astype(float))
    places["city"] = provs
    places["district"] = dists
    return places


def main():
    parts = sorted(INTERIM.glob("part-*.parquet"))
    FULL.mkdir(parents=True, exist_ok=True)
    print(f"{len(parts)} parts")

    places = build_places(parts)
    id_map = dict(zip(places["source_place_id"], places["place_id"]))
    print(f"{len(places)} places")

    lookup = existing_splits()
    seen = set()
    next_id = 1
    log = {"rows_in": 0, "drop_duplicates": 0, "rows_out": 0, "split_from_existing": 0}
    for i, path in enumerate(parts):
        df = pd.read_parquet(path)
        log["rows_in"] += len(df)
        key = pd.util.hash_pandas_object(df[["source_place_id", "text_clean"]], index=False).to_numpy()
        keep = np.zeros(len(df), dtype=bool)
        for j, k in enumerate(key):
            if k not in seen:
                seen.add(k)
                keep[j] = True
        log["drop_duplicates"] += int((~keep).sum())
        df = df[keep].reset_index(drop=True)

        df["place_id"] = df["source_place_id"].map(id_map)
        split = pd.Series(hash_split(df["text_clean"]), index=df.index)
        known = df["text_clean"].map(lookup)
        log["split_from_existing"] += int(known.notna().sum())
        df["split"] = known.fillna(split)
        df["review_id"] = ["GR" + str(next_id + j).zfill(8) for j in range(len(df))]
        next_id += len(df)
        log["rows_out"] += len(df)
        df[REVIEW_COLS].to_parquet(FULL / f"part-{i:04d}.parquet", index=False, compression="zstd")
        print(f"part {i}: {len(df)} rows", flush=True)

    stats = summarize(places)
    (FULL / "build_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))
    # places whose coordinates fall outside Turkey are left out of the catalogue
    stats = stats[stats["city"].notna()]
    stats.to_csv(PROCESSED / "tr_places.csv", index=False)
    print(f"tr_places.csv: {len(stats)} places with reviews")


def summarize(places):
    """Aggregates per place part by part so the 15M rows never sit in memory at once."""
    partials = []
    for path in sorted(FULL.glob("part-*.parquet")):
        df = pd.read_parquet(path, columns=["place_id", "rating", "label", "food_rating", "service_rating",
                                             "atmosphere_rating", "review_date"])
        df["pos"] = df["label"] == "pozitif"
        df["neg"] = df["label"] == "negatif"
        g = df.groupby("place_id")
        part = g.agg(n_reviews=("rating", "size"), rating_sum=("rating", "sum"), pos=("pos", "sum"),
                     neg=("neg", "sum"), first_review=("review_date", "min"), last_review=("review_date", "max"))
        for col in ["food_rating", "service_rating", "atmosphere_rating"]:
            part[col + "_sum"] = g[col].sum()
            part[col + "_n"] = g[col].count()
        partials.append(part)
    tot = pd.concat(partials).groupby(level=0)
    agg = tot.sum(numeric_only=True)
    agg["first_review"] = tot["first_review"].min()
    agg["last_review"] = tot["last_review"].max()
    agg["avg_rating"] = agg["rating_sum"] / agg["n_reviews"]
    agg["positive_ratio"] = agg["pos"] / agg["n_reviews"]
    agg["negative_ratio"] = agg["neg"] / agg["n_reviews"]
    for col, name in [("food_rating", "avg_food"), ("service_rating", "avg_service"),
                      ("atmosphere_rating", "avg_atmosphere")]:
        agg[name] = agg[col + "_sum"] / agg[col + "_n"].replace(0, np.nan)

    out = places.merge(agg.reset_index(), on="place_id", how="inner")
    for col in ["avg_rating", "positive_ratio", "negative_ratio", "avg_food", "avg_service", "avg_atmosphere"]:
        out[col] = out[col].round(3)
    out["n_reviews"] = out["n_reviews"].astype(int)
    cols = ["place_id", "name", "category", "category_group", "city", "district", "lat", "lng",
            "n_reviews", "avg_rating", "positive_ratio", "negative_ratio", "avg_food", "avg_service",
            "avg_atmosphere", "first_review", "last_review", "source_place_id"]
    return out[cols]

if __name__ == "__main__":
    main()
