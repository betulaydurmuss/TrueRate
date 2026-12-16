"""Live analysis of one place: give all its review texts, get scores, dish scores and examples back.

    from truerate_model.analyze import Analyzer
    analyzer = Analyzer("path/to/model")          # load once (folder with config.json, model.safetensors, tokenizer)
    result = analyzer.analyze(["Yemekler harikaydı ama garson kabaydı.", "Pidesi çok güzel", ...])

    # optional: category = the place's category_group ("Restoran", "Sağlık", ...) turns on the
    # category rules (no "doktor" at a restaurant, dish scores only at restaurants / cafes)
    result = analyzer.analyze(texts, category="Restoran")

    python -m truerate_model.analyze path/to/model yorumlar.txt      # one review per line

No ids go in or come out. The result has the same model fields as the JSON file
(sentiment_score, sentiment_ratio, aspect_scores, positive/negative_aspects, dish_scores,
positive/negative_dishes, example_reviews, summary=None) and is computed exactly like it:
same cleaning, clause split, aspect / dish rules, class shift, thresholds and blending.
Only the sampling weights are left out: here every review of the place is given.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import truerate_model.aggregate as ag
from truerate_data.text import clean_for_bow, has_letters, looks_turkish, normalize
from truerate_model.aspect_tags import tag
from truerate_model.clauses import split_clauses
from truerate_model.dishes import find_dishes

LABELS = ["negatif", "notr", "pozitif"]
# class shift tuned on val (calibrate.py -> data/model/calibration_berturk.json)
BIAS = np.array([-1.25, -1.5, 0.0])
# typical place score (all Turkey-wide places, real review mix); few-review places are pulled towards it
PLACE_PRIOR = 0.788
FOOD_GROUPS = {"Restoran", "Kafe & Tatlı"}
READ_MORE = "Devamını Oku"
MIN_CHARS = 3


class Analyzer:
    def __init__(self, model_dir, device=None, batch=32, max_len=128):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        assert [self.model.config.id2label[i] for i in range(3)] == LABELS, self.model.config.id2label
        self.batch, self.max_len = batch, max_len

    @torch.no_grad()
    def probs(self, texts):
        """Calibrated (negatif, notr, pozitif) probabilities, one row per text."""
        if not texts:
            return np.zeros((0, 3))
        order = np.argsort([len(t) for t in texts])
        out = np.empty((len(texts), 3))
        for i in range(0, len(order), self.batch):
            idx = order[i:i + self.batch]
            enc = self.tok([texts[j] for j in idx], truncation=True, max_length=self.max_len,
                           padding=True, return_tensors="pt").to(self.device)
            logp = torch.log_softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy() + BIAS
            p = np.exp(logp - logp.max(1, keepdims=True))
            out[idx] = p / p.sum(1, keepdims=True)
        return out

    def analyze(self, reviews, category=None):
        reviews = clean_reviews(reviews)
        if not reviews:
            return empty_result()
        is_food = category is None or category in FOOD_GROUPS

        # reviews and the clauses that mention an aspect or a dish (as in predict_input.py)
        rows, clause_rows = [], []
        for i, text in enumerate(reviews):
            clean = clean_for_bow(text)
            rows.append((str(i), text, len(clean.split()), tag(clean, "mekan", category),
                         find_dishes(clean) if is_food else ""))
            parts = split_clauses(text)
            if len(parts) < 2:
                continue
            for part in parts:
                c = clean_for_bow(part)
                asp, dish = tag(c, "mekan", category), find_dishes(c) if is_food else ""
                if asp or dish:
                    clause_rows.append((str(i), part, len(c.split()), asp, dish))
        cols = ["review_id", "text", "n_words", "aspects", "dishes"]
        rev, cl = pd.DataFrame(rows, columns=cols), pd.DataFrame(clause_rows, columns=cols)

        texts = pd.Index(pd.concat([rev["text"], cl["text"]]).unique())
        p = pd.DataFrame(self.probs(list(texts)), columns=ag.PROB_COLS)
        for df in (rev, cl):
            df["tid"] = texts.get_indexer(df["text"])
            df[ag.PROB_COLS] = p.iloc[df["tid"]].to_numpy()
            df["item_id"], df["domain"], df["weight"] = "x", "mekan", 1.0

        overall, aspects, dishes, examples = ag.aggregate(
            rev, cl, texts=pd.Series(texts, index=range(len(texts))), prior={"mekan": PLACE_PRIOR})
        rec = ag.build_records(overall, aspects, dishes, examples, {}, "model")["records"][0]
        rec.pop("domain", None)
        for slots in rec["example_reviews"].values():      # no ids out: text only
            for lab in slots:
                slots[lab] = [{"text": e["text"]} for e in slots[lab]]
        return rec


def clean_reviews(reviews):
    """Same cleaning as the training data: normalise, drop the read-more tail, empty / too short /
    non-Turkish texts, exact duplicates."""
    out, seen = [], set()
    for r in reviews:
        t = normalize(r if isinstance(r, str) else "")
        if t.endswith(READ_MORE):
            t = t[: -len(READ_MORE)].rstrip() + "…"
        c = clean_for_bow(t)
        if not has_letters(t) or len(c) < MIN_CHARS or not looks_turkish(t) or c in seen:
            continue
        seen.add(c)
        out.append(t)
    return out


def empty_result():
    return {"n_analyzed": 0, "sentiment_score": None, "sentiment_ratio": None, "aspect_scores": {},
            "positive_aspects": [], "negative_aspects": [], "dish_scores": {}, "positive_dishes": [],
            "negative_dishes": [], "example_reviews": {}, "summary": None}


if __name__ == "__main__":
    model_dir, path = sys.argv[1], sys.argv[2]
    texts = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(json.dumps(Analyzer(model_dir).analyze(texts), ensure_ascii=False, indent=2))
