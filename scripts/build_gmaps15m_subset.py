"""Stage 3: picks a balanced subset of the full Turkey-wide place reviews for the repository."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data" / "full" / "tr_place_reviews"
PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "tr_place_reviews"
SAMPLE = ROOT / "data" / "sample"

PER_PLACE = 20
LABEL_CAPS = {"negatif": 8, "notr": 4}
ROWS_PER_FILE = 600_000
SEED = 42
CATEGORICAL = ["place_id", "label", "split", "aspects", "service_type", "meal_type", "spend_per_person",
               "review_date"]


def pick(place, label, rng):
    """Boolean mask: up to PER_PLACE reviews per place, negatives and neutrals first.

    place and label are integer codes (label: 0 negatif, 1 notr, 2 pozitif).
    """
    order = np.lexsort((rng.random(len(place)), label, place))
    p, lab = place[order], label[order]
    new_group = np.ones(len(p), dtype=bool)
    new_group[1:] = (p[1:] != p[:-1]) | (lab[1:] != lab[:-1])
    starts = np.flatnonzero(new_group)
    rank = np.arange(len(p)) - np.repeat(starts, np.diff(np.append(starts, len(p))))

    caps = np.array([LABEL_CAPS["negatif"], LABEL_CAPS["notr"], PER_PLACE])
    keep = rank < caps[lab]
    minority = np.bincount(p[keep & (lab < 2)], minlength=place.max() + 1)
    keep &= (lab < 2) | (rank < PER_PLACE - minority[p])

    mask = np.zeros(len(place), dtype=bool)
    mask[order[keep]] = True
    return mask


def main():
    places = pd.read_csv(PROCESSED / "tr_places.csv", usecols=["place_id", "city"])
    in_turkey = set(places.loc[places["city"].notna(), "place_id"])
    rng = np.random.default_rng(SEED)

    parts = sorted(FULL.glob("part-*.parquet"))
    labels = {"negatif": 0, "notr": 1, "pozitif": 2}
    place_codes = {pid: i for i, pid in enumerate(sorted(in_turkey))}

    # first pass: only integer codes, a few bytes per review
    place_parts, label_parts, sizes = [], [], []
    for path in parts:
        df = pd.read_parquet(path, columns=["place_id", "label"])
        place_parts.append(df["place_id"].map(place_codes).fillna(-1).to_numpy("int32"))
        label_parts.append(df["label"].map(labels).to_numpy("int8"))
        sizes.append(len(df))
    place = np.concatenate(place_parts)
    label = np.concatenate(label_parts)
    del place_parts, label_parts
    inside = place >= 0
    mask = np.zeros(len(place), dtype=bool)
    mask[np.flatnonzero(inside)] = pick(place[inside], label[inside], rng)

    # second pass: pull the chosen rows part by part
    frames = []
    offset = 0
    for path, n in zip(parts, sizes):
        rows = mask[offset:offset + n]
        offset += n
        if rows.any():
            frames.append(pd.read_parquet(path)[rows])
    sub = pd.concat(frames, ignore_index=True)
    del frames
    for col in CATEGORICAL:
        sub[col] = sub[col].astype("category")

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("part-*.parquet"):
        old.unlink()
    for i, start in enumerate(range(0, len(sub), ROWS_PER_FILE)):
        sub.iloc[start:start + ROWS_PER_FILE].to_parquet(
            OUT / f"part-{i:02d}.parquet", index=False, compression="zstd", compression_level=19)
    sub.sample(500, random_state=SEED).to_csv(SAMPLE / "tr_place_reviews_sample.csv", index=False)

    stats = {
        "rows": int(len(sub)),
        "places": int(sub["place_id"].nunique()),
        "labels": {k: int(v) for k, v in sub["label"].value_counts().items()},
        "splits": {k: int(v) for k, v in sub["split"].value_counts().items()},
        "median_words": float(sub["n_words"].median()),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
