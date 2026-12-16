"""Dish names found in restaurant / cafe reviews, for dish level scores ("pidesi iyi, lahmacunu kötü").

Matching is done on text_clean tokens by prefix, so Turkish suffixes are covered
(pide -> pidesi, pideler, pideyi). Ambiguous words are left out on purpose: "et" (also the
verb "etmek"), "tatlı" (also "sweet / nice"), "adana" and "urfa" alone (also cities).
"""
import re

DISHES = {
    "pide": ["pide"],
    "lahmacun": ["lahmacun"],
    "çorba": ["çorba"],
    "kebap": ["kebap", "kebab"],
    "adana": ["adana kebap", "adana dürüm", "adana porsiyon"],
    "urfa": ["urfa kebap", "urfa dürüm"],
    "iskender": ["iskender"],
    "beyti": ["beyti"],
    "döner": ["döner"],
    "dürüm": ["dürüm"],
    "köfte": ["köfte"],
    "çiğ köfte": ["çiğ köfte", "çiğköfte"],
    "mantı": ["mantı"],
    "pizza": ["pizza"],
    "hamburger": ["hamburger", "burger"],
    "balık": ["balık"],
    "tavuk": ["tavuk"],
    "kokoreç": ["kokoreç"],
    "tantuni": ["tantuni"],
    "kumpir": ["kumpir"],
    "makarna": ["makarna"],
    "pilav": ["pilav"],
    "salata": ["salata"],
    "patates": ["patates"],
    "börek": ["börek"],
    "tost": ["tost"],
    "simit": ["simit"],
    "kahvaltı": ["kahvaltı", "serpme"],
    "kahve": ["kahve"],
    "çay": ["çay"],
    "baklava": ["baklava"],
    "künefe": ["künefe"],
    "sütlaç": ["sütlaç"],
    "dondurma": ["dondurma"],
    "pasta": ["pasta"],
    "waffle": ["waffle"],
    "sushi": ["sushi"],
    "ayran": ["ayran"],
}
# prefixes that would match a dish key but mean something else
BLOCK = ["pastane", "pastan", "çaycı", "kahveci", "kahvehane", "tostçu", "simitçi", "dönerci", "balıkçı",
         "kebapçı", "köfteci", "pideci", "börekçi", "çorbacı", "dondurmacı", "baklavacı", "tavukçu"]

_KEYS = sorted(((k, dish) for dish, keys in DISHES.items() for k in keys), key=lambda x: -len(x[0]))
_RE = re.compile(r"(?<![0-9a-zçğıöşüâîû])(" + "|".join(re.escape(k) for k, _ in _KEYS) + r")[0-9a-zçğıöşüâîû]*")
_DISH_OF = {k: d for k, d in _KEYS}


def find_dishes(text_clean):
    """Dish names in a text_clean string, '|' separated like the aspects column."""
    found = []
    for m in _RE.finditer(text_clean):
        if m.group(0).startswith(tuple(BLOCK)):
            continue
        dish = _DISH_OF[m.group(1)]
        if dish not in found:
            found.append(dish)
    return "|".join(found)
