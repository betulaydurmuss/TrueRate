import re

import pandas as pd

TR_MONTHS = {
    "Ocak": 1, "Şubat": 2, "Mart": 3, "Nisan": 4, "Mayıs": 5, "Haziran": 6,
    "Temmuz": 7, "Ağustos": 8, "Eylül": 9, "Ekim": 10, "Kasım": 11, "Aralık": 12,
}
URL_RE = re.compile(r"trendyol\.com/([^/]+)/(.+)-p-(\d+)")


def parse_tr_date(value):
    parts = str(value).split()
    if len(parts) != 3 or parts[1] not in TR_MONTHS:
        return None
    try:
        return pd.Timestamp(int(parts[2]), TR_MONTHS[parts[1]], int(parts[0])).strftime("%Y-%m-%d")
    except ValueError:
        return None


def parse_url(url):
    m = URL_RE.search(str(url))
    if not m:
        return None, None, None
    brand = m.group(1).replace("-", " ").title()
    name = m.group(2).replace("-", " ").strip()
    return "TY" + m.group(3), brand, name


def build_product_table(raw):
    products = raw[["product_url", "category", "seller", "seller_rate"]].drop_duplicates("product_url")
    parsed = products["product_url"].map(parse_url)
    products = products.assign(
        product_id=[p[0] for p in parsed],
        brand=[p[1] for p in parsed],
        name=[p[2] for p in parsed],
    )
    return products.dropna(subset=["product_id"]).reset_index(drop=True)


def summarize_products(products, reviews):
    agg = reviews.groupby("product_id").agg(
        n_reviews=("review_id", "size"),
        avg_rating=("rating", "mean"),
        positive_ratio=("label", lambda s: (s == "pozitif").mean()),
        negative_ratio=("label", lambda s: (s == "negatif").mean()),
        first_review=("review_date", "min"),
        last_review=("review_date", "max"),
    )
    out = products.merge(agg, on="product_id", how="inner")
    for col in ["avg_rating", "positive_ratio", "negative_ratio"]:
        out[col] = out[col].round(3)
    out = out.rename(columns={"product_url": "url"})
    cols = ["product_id", "name", "brand", "category", "seller", "seller_rate", "url", "n_reviews",
            "avg_rating", "positive_ratio", "negative_ratio", "first_review", "last_review"]
    return out[cols].sort_values("product_id").reset_index(drop=True)
