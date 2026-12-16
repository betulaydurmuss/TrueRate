"""Splits a review into clauses so each aspect / dish gets the sentiment of its own clause.

"Yemekler harikaydı ama garson çok kabaydı." -> ["Yemekler harikaydı", "ama garson çok kabaydı."]

Splits at sentence ends (. ! ? … ; and newlines) and before contrast words (ama, fakat, ancak,
lakin, ne var ki, buna rağmen, oysa). The contrast word stays with the second clause, since it
belongs to it ("ama ... kabaydı" is the negative part). Numbers like 4.5 or 1.000 are not split.
"""
import re

# "geldi.Satıcı" (no space after the period) also ends a sentence; "4.5" does not
SENTENCE_END = re.compile(r"(?<=[.!?…;])\s+|\n+|(?<=[!?])(?=\S)|(?<=[a-zçğıöşü]\.)(?=[A-ZÇĞİÖŞÜ])")
CONTRAST = re.compile(r"\s*,?\s+(?=(?:ama|fakat|ancak|lakin|ne var ki|buna rağmen|oysa)\b)", re.IGNORECASE)
LETTER = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]")
MAX_CLAUSES = 12


def split_clauses(text):
    """Clauses of a review in order; pieces without letters are dropped."""
    parts = []
    for sent in SENTENCE_END.split(text):
        parts += CONTRAST.split(sent)
    parts = [p.strip(" ,") for p in parts if p and LETTER.search(p)]
    if len(parts) > MAX_CLAUSES:  # very long reviews: keep the rest as one last clause
        parts = parts[:MAX_CLAUSES - 1] + [" ".join(parts[MAX_CLAUSES - 1:])]
    return parts
