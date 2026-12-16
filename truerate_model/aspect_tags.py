"""Aspect tagging on top of the data team's keyword lists, with the false matches we found removed.

The keyword lists in truerate_data.aspects match by word prefix, so some words in another sense
are caught too (found by counting the word forms each keyword matches):
    bekleme  "bekle" -> beklediğimden güzel (expectation),  "sıra" -> sıradan, sırasında
    temizlik "pis"   -> pisti / pisman / pismis (pişti, pişman, pişmiş written without ş)
    servis   "kaba"  -> kabak, kabarık;  "ilgi" -> ilginç
    kullanim "rahat" -> gönül rahatlığıyla;  "cilt" in books -> ciltli (hardcover)
    fiyat    "değer" -> değerlendirme
Words starting with a BLOCKED prefix are ignored for that aspect. On top of that an aspect is
only kept in the category groups where it makes sense (ALLOWED), e.g. no "doktor" at a
restaurant ("hesap doktor reçetesi gibi") and no "lezzet" at a dentist ("yemek yerken dolgu düştü").
The data team's files are not changed.
"""
from truerate_data.aspects import PLACE_ASPECTS, PRODUCT_ASPECTS

BLOCKED = {
    "bekleme": ["beklediğim", "beklediğimiz", "beklediğiniz", "beklenti", "beklendiği", "beklenen",
                "beklemiyordum", "beklemiyorduk", "beklemediğim", "beklemediğimiz", "beklediğinden",
                "sıradan", "sırasında", "sırayla"],
    "temizlik": ["pisti", "pisman", "pismis", "pismem", "pisir", "pist", "pisi"],
    "servis": ["kabak", "kabar", "kabadayı", "kaban", "kabare", "ilginç", "ilginc"],
    "kullanim": ["rahatlığıyla", "rahatligiyla"],
    "fiyat": ["değerlendir"],
}
# category group (places) or category (products) -> extra blocked prefixes per aspect
CATEGORY_BLOCKED = {"Kitap": {"kullanim": ["cilt"]}}
# aspect -> the only category groups / product categories where it is kept
ALLOWED = {
    # Market & Alışveriş has butchers, greengrocers, delis: "etler taze ve lezzetli" is meaningful there
    "lezzet": {"Restoran", "Kafe & Tatlı", "Konaklama", "Market & Alışveriş"},
    "doktor": {"Sağlık", "Veteriner & Evcil Hayvan"},
    "beden": {"Giyim"},
}


def tag(text_clean, domain, category):
    """'|'-separated aspects of a text_clean string, same format as the data team's column.

    category None = unknown: the ALLOWED category rule is skipped, the word rules still apply.
    """
    lists = PRODUCT_ASPECTS if domain == "urun" else PLACE_ASPECTS
    tokens = text_clean.split()
    extra = CATEGORY_BLOCKED.get(category, {})
    found = []
    for aspect, keys in lists.items():
        if category is not None and aspect in ALLOWED and category not in ALLOWED[aspect]:
            continue
        blocked = tuple(BLOCKED.get(aspect, []) + extra.get(aspect, []))
        words = [t for t in tokens if not t.startswith(blocked)] if blocked else tokens
        padded = " " + " ".join(words) + " "
        if any(" " + k in padded for k in keys):
            found.append(aspect)
    return "|".join(found)
