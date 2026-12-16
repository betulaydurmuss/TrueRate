"""Builds the sentiment training / validation / test files from the data team's processed reviews.

    python -m truerate_model.prepare

Writes data/model/{train,val,test}.parquet with columns
review_id, domain, item_id, text, text_clean, label, split.

Preprocessing on top of the data team's cleaning:
- the "Devamını Oku" button text glued to ~5% of Trendyol reviews is removed;
- texts that occur with different labels get their majority label (ties are dropped);
- each text appears once (splits already agree across sources).

train: balanced, PER_LABEL reviews per label; products get up to PRODUCT_SHARE of each label
       so the model also learns the short Trendyol style.
val:   natural label mix, VAL_PER_DOMAIN reviews per domain, for model selection.
test:  every unique test text, for the final numbers (reported per domain).
"""
import json
from pathlib import Path

import pandas as pd

from truerate_data.load import load_sentiment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "model"
SEED = 42
LABELS = ["negatif", "notr", "pozitif"]
PER_LABEL = 100_000
PRODUCT_SHARE = 0.3
VAL_PER_DOMAIN = {"mekan_tr": 20_000, "mekan": 10_000, "urun": 10_000}
READ_MORE = "Devamını Oku"


def load_all():
    df = load_sentiment(sources=("mekan_tr", "mekan", "urun"), dedupe=False)
    cut = df["text"].str.endswith(READ_MORE)
    df.loc[cut, "text"] = df.loc[cut, "text"].str.slice(0, -len(READ_MORE)).str.rstrip()
    df.loc[cut, "text_clean"] = df.loc[cut, "text_clean"].str.removesuffix("devamını oku").str.rstrip()
    df = df[df["text_clean"].str.len() >= 3]
    return df, int(cut.sum())


def majority_labels(df):
    """One label per text_clean: the most frequent one; texts with a tie are dropped."""
    counts = df.groupby(["text_clean", "label"]).size().rename("n").reset_index()
    counts = counts.sort_values(["text_clean", "n"], ascending=[True, False])
    top = counts.groupby("text_clean").head(2)
    tie = top.groupby("text_clean")["n"].transform(lambda s: len(s) == 2 and s.iloc[0] == s.iloc[1])
    winners = top[~tie.astype(bool)].drop_duplicates("text_clean")
    n_conflict = int(counts.groupby("text_clean").size().gt(1).sum())
    return dict(zip(winners["text_clean"], winners["label"])), n_conflict


def balanced_train(train):
    parts = []
    for label in LABELS:
        pool = train[train["label"] == label]
        prod = pool[pool["domain"] == "urun"]
        prod = prod.sample(min(len(prod), int(PER_LABEL * PRODUCT_SHARE)), random_state=SEED)
        places = pool[pool["domain"] != "urun"]
        places = places.sample(min(len(places), PER_LABEL - len(prod)), random_state=SEED)
        parts += [prod, places]
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def main():
    df, n_cut = load_all()
    n_rows = len(df)
    lookup, n_conflict = majority_labels(df)
    df["label"] = df["text_clean"].map(lookup)
    df = df.dropna(subset=["label"]).drop_duplicates("text_clean")

    train = balanced_train(df[df["split"] == "train"])
    val = pd.concat([
        d.sample(min(len(d), VAL_PER_DOMAIN[dom]), random_state=SEED)
        for dom, d in df[df["split"] == "val"].groupby("domain")
    ]).reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)

    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"rows_in": n_rows, "read_more_removed": n_cut, "conflicting_texts": n_conflict,
             "unique_texts": len(df)}
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_parquet(OUT / f"{name}.parquet", index=False, compression="zstd")
        stats[name] = {"rows": len(part),
                       "by_domain_label": part.groupby(["domain", "label"]).size().unstack(fill_value=0)
                       .to_dict(orient="index")}
    (OUT / "prepare_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
