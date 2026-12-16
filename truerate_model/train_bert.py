"""Fine-tunes BERTurk for 3-class sentiment. Self-contained: meant to run on a Kaggle GPU notebook.

Kaggle setup: upload data/model/{train,val,test}.parquet and this file as one Kaggle dataset,
turn on GPU (T4 x2) and Internet, then in a notebook cell:

    !python /kaggle/input/<dataset>/train_bert.py --data /kaggle/input/<dataset> --limit 20000   # ~5 min check
    !python /kaggle/input/<dataset>/train_bert.py --data /kaggle/input/<dataset>                 # full run

Outputs in --out (default /kaggle/working/berturk-sentiment):
    model/                 fine-tuned model + tokenizer (load with AutoModelForSequenceClassification)
    metrics.json           val + test macro F1, per class, per domain, confusion matrix
    test_predictions.parquet  review_id, domain, label, p_negatif, p_notr, p_pozitif
"""
import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments,
)

LABELS = ["negatif", "notr", "pozitif"]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.enc = tokenizer(df["text"].tolist(), truncation=True, max_length=max_len)
        self.labels = df["label"].map(LABEL2ID).to_numpy()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i])
        return item


def evaluate(y_true, y_pred, domains):
    out = {
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "per_class_f1": dict(zip(LABELS, f1_score(y_true, y_pred, average=None, labels=LABELS).round(4).tolist())),
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred":
                             confusion_matrix(y_true, y_pred, labels=LABELS).tolist()},
        "per_domain_macro_f1": {},
    }
    for dom in sorted(set(domains)):
        m = domains == dom
        out["per_domain_macro_f1"][dom] = round(f1_score(y_true[m], y_pred[m], average="macro"), 4)
    return out


def training_kwargs(**kw):
    """Option names differ between transformers 4.x and 5.x; pick the ones this install knows."""
    sig = inspect.signature(TrainingArguments.__init__).parameters
    kw["eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"] = "steps"
    if "warmup_ratio" in sig:
        kw["warmup_ratio"] = 0.06
    else:
        kw["warmup_steps"] = 0.06      # 5.x: a float < 1 is a ratio
    # batches of similar length: much less padding, much faster
    if "train_sampling_strategy" in sig:
        kw["train_sampling_strategy"] = "group_by_length"
    elif "group_by_length" in sig:
        kw["group_by_length"] = True
    return kw


def compute_metrics(p):
    pred = p.predictions.argmax(-1)
    return {"macro_f1": f1_score(p.label_ids, pred, average="macro")}


@torch.no_grad()
def predict(model, ds, tok, batch):
    """Probabilities in the same row order as ds.

    Not trainer.predict(): with length grouping on (transformers 5.x) it returns rows in a
    different order than the input, which silently mismatches predictions and review ids.
    Rows are sorted by length here for speed and put back in place at the end.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    order = np.argsort([len(x) for x in ds.enc["input_ids"]], kind="stable")
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, order), batch_size=batch, shuffle=False,
                                         collate_fn=DataCollatorWithPadding(tok))
    chunks = []
    for b in loader:
        b.pop("labels", None)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**{k: v.to(device) for k, v in b.items()}).logits
        chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    probs = np.empty((len(order), len(LABELS)), dtype=np.float32)
    probs[order] = np.concatenate(chunks)
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with train/val/test.parquet")
    ap.add_argument("--out", default="/kaggle/working/berturk-sentiment")
    ap.add_argument("--model", default="dbmdz/bert-base-turkish-cased")
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=32, help="per GPU")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--limit", type=int, default=0, help="use only this many train rows (quick check)")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(data / "train.parquet")
    val = pd.read_parquet(data / "val.parquet")
    test = pd.read_parquet(data / "test.parquet")
    if args.limit:
        train = train.sample(args.limit, random_state=42)
        val = val.sample(min(len(val), args.limit // 5), random_state=42)
        test = test.sample(min(len(test), args.limit), random_state=42)
    print(f"train {len(train)}  val {len(val)}  test {len(test)}  gpus {torch.cuda.device_count()}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    t0 = time.time()
    ds = {name: TextDataset(df, tok, args.max_len) for name, df in [("train", train), ("val", val), ("test", test)]}
    print(f"tokenized in {time.time() - t0:.0f}s", flush=True)

    targs = TrainingArguments(**training_kwargs(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 4,
        learning_rate=args.lr,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        eval_steps=0.1,                # evaluate on val every 10% of training
        save_strategy="steps",
        save_steps=0.1,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=100,
        report_to="none",
        dataloader_num_workers=2,
        seed=42,
    ))
    tok_kw = "processing_class" if "processing_class" in inspect.signature(Trainer.__init__).parameters else "tokenizer"
    trainer = Trainer(model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["val"],
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics, **{tok_kw: tok})
    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0

    metrics = {"model": args.model, "args": vars(args), "train_rows": len(train), "train_seconds": round(train_s)}
    for name, df in [("val", val), ("test", test)]:
        probs = predict(trainer.model, ds[name], tok, args.batch * 4)
        pred = np.array(LABELS)[probs.argmax(1)]
        metrics[name] = evaluate(df["label"].to_numpy(), pred, df["domain"].to_numpy())
        print(name, json.dumps({k: metrics[name][k] for k in ["macro_f1", "per_class_f1", "per_domain_macro_f1"]},
                               ensure_ascii=False), flush=True)
        if name == "test":
            pd.DataFrame({"review_id": df["review_id"].to_numpy(), "domain": df["domain"].to_numpy(),
                          "label": df["label"].to_numpy(),
                          **{f"p_{lab}": probs[:, i] for i, lab in enumerate(LABELS)}}
                         ).to_parquet(out / "test_predictions.parquet", index=False)

    trainer.save_model(str(out / "model"))
    tok.save_pretrained(str(out / "model"))
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done in {train_s / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
