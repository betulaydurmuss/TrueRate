"""Scores every review and clause text with the fine-tuned BERTurk. Self-contained: runs on Kaggle.

Kaggle inputs: the training notebook's output (the folder with config.json + model.safetensors)
and a dataset with texts.parquet (from predict_input.py), this file and val.parquet. Paths are
found automatically under /kaggle/input:

    !python $(find /kaggle/input -name predict.py | head -1)

Outputs in --out (default /kaggle/working):
    probs.parquet            tid, p_negatif, p_notr, p_pozitif   (one row per texts.parquet row)
    val_predictions.parquet  review_id, domain, label, p_*       (to tune the class thresholds)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["negatif", "notr", "pozitif"]
SEARCH = Path("/kaggle/input")


def find(name, root=SEARCH):
    hits = sorted(root.rglob(name))
    return hits[0] if hits else None


def find_model(root=SEARCH):
    """Folder holding the fine-tuned model (not a training checkpoint)."""
    for cfg in sorted(root.rglob("config.json")):
        if (cfg.parent / "model.safetensors").exists() and "checkpoint" not in str(cfg.parent):
            return cfg.parent
    return None


@torch.no_grad()
def score(texts, tok, model, batch, max_len, chunk=200_000, label=""):
    """Probabilities for a list of texts, same order. Sorted by length internally for speed."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    order = np.argsort([len(t) for t in texts], kind="stable")
    probs = np.empty((len(texts), len(LABELS)), dtype=np.float32)
    t0, done = time.time(), 0
    for start in range(0, len(order), chunk):
        idx = order[start:start + chunk]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=max_len)
        out = []
        for b in range(0, len(idx), batch):
            feats = tok.pad({k: v[b:b + batch] for k, v in enc.items()}, return_tensors="pt")
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**{k: v.to(device) for k, v in feats.items()}).logits
            out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        probs[idx] = np.concatenate(out)
        done += len(idx)
        rate = done / (time.time() - t0)
        print(f"{label} {done}/{len(texts)}  {rate:.0f} texts/s  ~{(len(texts) - done) / rate / 60:.1f} min left",
              flush=True)
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", default=None, help="texts.parquet (default: found under /kaggle/input)")
    ap.add_argument("--model", default=None, help="fine-tuned model folder (default: found under /kaggle/input)")
    ap.add_argument("--val", default=None, help="val.parquet (default: found under /kaggle/input)")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="only the first N texts (quick check)")
    args = ap.parse_args()

    texts_path = Path(args.texts) if args.texts else find("texts.parquet")
    model_dir = Path(args.model) if args.model else find_model()
    val_path = Path(args.val) if args.val else find("val.parquet")
    print(f"texts: {texts_path}\nmodel: {model_dir}\nval:   {val_path}", flush=True)
    if texts_path is None or model_dir is None:
        raise SystemExit("texts.parquet or the model folder was not found: check the notebook inputs")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    assert [model.config.id2label[i] for i in range(len(LABELS))] == LABELS, model.config.id2label
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    print(f"gpus {torch.cuda.device_count()}", flush=True)

    if val_path is not None:
        val = pd.read_parquet(val_path)
        if args.limit:
            val = val.head(args.limit)
        p = score(val["text"].tolist(), tok, model, args.batch, args.max_len, label="val")
        pd.DataFrame({"review_id": val["review_id"], "domain": val["domain"], "label": val["label"],
                      **{f"p_{lab}": p[:, i] for i, lab in enumerate(LABELS)}}
                     ).to_parquet(out / "val_predictions.parquet", index=False)

    texts = pd.read_parquet(texts_path)
    if args.limit:
        texts = texts.head(args.limit)
    p = score(texts["text"].tolist(), tok, model, args.batch, args.max_len, label="texts")
    pd.DataFrame({"tid": texts["tid"].to_numpy(), **{f"p_{lab}": p[:, i] for i, lab in enumerate(LABELS)}}
                 ).to_parquet(out / "probs.parquet", index=False)
    print(f"done -> {out}", flush=True)


if __name__ == "__main__":
    main()
