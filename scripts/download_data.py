"""Downloads the raw review files into data/raw."""
from pathlib import Path
from urllib.request import urlretrieve

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
SOURCES = {
    "gmaps_reviews.csv": "https://huggingface.co/datasets/opdullah/turkish-google-maps-reviews/resolve/main/train.csv",
    "trendyol_reviews.csv": "https://huggingface.co/datasets/Doukan/trendyol-turkish-product-reviews/resolve/main/trendyol_reviews_20251212_000835.csv",
}


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = RAW_DIR / name
        if target.exists():
            print(f"{name} already exists, skipping")
            continue
        print(f"downloading {name} ...")
        urlretrieve(url, target)
        print(f"  {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
