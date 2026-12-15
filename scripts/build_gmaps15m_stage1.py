"""Stage 1: cleans the 15M Google Maps file chunk by chunk into data/interim/gmaps15m."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from truerate_data.gmaps15m import USECOLS, clean_chunk  # noqa: E402

RAW = ROOT / "data" / "raw" / "gmaps15m_reviews.csv"
INTERIM = ROOT / "data" / "interim" / "gmaps15m"
CHUNK = 250_000
WORKERS = 4


def work(args):
    i, chunk = args
    out, log = clean_chunk(chunk)
    out.to_parquet(INTERIM / f"part-{i:04d}.parquet", index=False, compression="zstd")
    (INTERIM / f"part-{i:04d}.json").write_text(json.dumps(log), encoding="utf-8")
    return i


def chunks():
    reader = pd.read_csv(RAW, usecols=USECOLS, chunksize=CHUNK, dtype=str,
                         on_bad_lines="skip", encoding="utf-8", encoding_errors="replace")
    for i, chunk in enumerate(reader):
        if (INTERIM / f"part-{i:04d}.parquet").exists():
            continue
        yield i, chunk


def main():
    INTERIM.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        pending = []
        for item in chunks():
            pending.append(pool.submit(work, item))
            if len(pending) >= WORKERS * 2:
                print(f"part {pending.pop(0).result()} done, {time.time() - start:.0f}s", flush=True)
        for fut in pending:
            print(f"part {fut.result()} done, {time.time() - start:.0f}s", flush=True)

    total = {}
    for path in sorted(INTERIM.glob("part-*.json")):
        for k, v in json.loads(path.read_text(encoding="utf-8")).items():
            total[k] = total.get(k, 0) + v
    (INTERIM / "stage1_log.json").write_text(json.dumps(total, indent=2), encoding="utf-8")
    print(json.dumps(total, indent=2))

if __name__ == "__main__":
    main()
