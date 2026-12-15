"""Downloads the raw review files into data/raw.

    python scripts/download_data.py            # 838k places + Trendyol products (~430 MB)
    python scripts/download_data.py --tr       # also the 15M Turkey-wide place file (~7.3 GB)
"""
import argparse
from pathlib import Path
from urllib.request import urlretrieve

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
HF = "https://huggingface.co/datasets"
SOURCES = {
    "gmaps_reviews.csv": f"{HF}/opdullah/turkish-google-maps-reviews/resolve/main/train.csv",
    "trendyol_reviews.csv": f"{HF}/Doukan/trendyol-turkish-product-reviews/resolve/main/trendyol_reviews_20251212_000835.csv",
}
TR_SOURCE = {
    "gmaps15m_reviews.csv": f"{HF}/opdullah/turkish-google-maps-15M/resolve/main/reviews.csv",
}


def fetch(name, url):
    target = RAW_DIR / name
    if target.exists():
        print(f"{name} already exists, skipping")
        return
    print(f"downloading {name} ...")
    urlretrieve(url, target)
    print(f"  {target.stat().st_size / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tr", action="store_true", help="also download the 15M Turkey-wide file")
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    sources = {**SOURCES, **(TR_SOURCE if args.tr else {})}
    for name, url in sources.items():
        fetch(name, url)


if __name__ == "__main__":
    main()
