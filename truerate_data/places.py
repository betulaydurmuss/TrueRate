import json
import re

import pandas as pd

COLLECTED_AT = pd.Timestamp("2025-07-24")

ISTANBUL_DISTRICTS = [
    "Adalar", "Arnavutköy", "Ataşehir", "Avcılar", "Bağcılar", "Bahçelievler", "Bakırköy",
    "Başakşehir", "Bayrampaşa", "Beşiktaş", "Beykoz", "Beylikdüzü", "Beyoğlu", "Büyükçekmece",
    "Çatalca", "Çekmeköy", "Esenler", "Esenyurt", "Eyüpsultan", "Fatih", "Gaziosmanpaşa",
    "Güngören", "Kadıköy", "Kağıthane", "Kartal", "Küçükçekmece", "Maltepe", "Pendik",
    "Sancaktepe", "Sarıyer", "Silivri", "Sultanbeyli", "Sultangazi", "Şile", "Şişli",
    "Tuzla", "Ümraniye", "Üsküdar", "Zeytinburnu",
]
NEIGHBOURHOODS = {
    "Bostancı": "Kadıköy", "Suadiye": "Kadıköy", "Fenerbahçe": "Kadıköy", "Moda": "Kadıköy",
    "Göztepe": "Kadıköy", "Erenköy": "Kadıköy", "Caddebostan": "Kadıköy", "Bağdat Caddesi": "Kadıköy",
    "Kozyatağı": "Kadıköy", "Acıbadem": "Kadıköy", "Nişantaşı": "Şişli", "Bomonti": "Şişli",
    "Mecidiyeköy": "Şişli", "Cevizli": "Maltepe", "Dragos": "Maltepe", "İdealtepe": "Maltepe",
    "Küçükyalı": "Maltepe", "Büyükada": "Adalar", "Heybeliada": "Adalar", "Çamlıca": "Üsküdar",
    "Altunizade": "Üsküdar", "Beylerbeyi": "Üsküdar", "Kuzguncuk": "Üsküdar", "Bebek": "Beşiktaş",
    "Ortaköy": "Beşiktaş", "Etiler": "Beşiktaş", "Levent": "Beşiktaş", "Taksim": "Beyoğlu",
    "Karaköy": "Beyoğlu", "Cihangir": "Beyoğlu", "Galata": "Beyoğlu", "Sultanahmet": "Fatih",
    "Eminönü": "Fatih", "Aksaray": "Fatih", "Kurtköy": "Pendik", "Yakacık": "Kartal",
    "Soğanlık": "Kartal", "Kozyatagi": "Kadıköy", "Yenisahra": "Ataşehir", "İçerenköy": "Ataşehir",
    "Kavacık": "Beykoz", "Florya": "Bakırköy", "Yeşilköy": "Bakırköy", "Ataköy": "Bakırköy",
}
DISTRICT_KEYS = {**{d: d for d in ISTANBUL_DISTRICTS}, **NEIGHBOURHOODS}
DISTRICT_RE = re.compile(
    r"(?<![\wçğıöşü])(" + "|".join(sorted(map(re.escape, DISTRICT_KEYS), key=len, reverse=True)) + r")(?![\wçğıöşü])",
    re.IGNORECASE,
)

GROUP_RULES = [
    ("Veteriner & Evcil Hayvan", ["veteriner", "veterinerlik", "evcil", "petshop", "pet shop", "barınak", "barınağı"]),
    ("Eczane", ["eczane"]),
    ("Sağlık", ["hastane", "hastanesi", "tıp", "klinik", "kliniği", "doktor", "doktoru", "poliklinik",
                "sağlık", "diş", "dişçi", "laboratuvar", "uzmanı", "cerrah", "cerrahı", "dermatolog",
                "psikolog", "psikoterapist", "ortodontist", "fizik", "hemşire", "aile hekimi", "acil servis",
                "psikiyatr", "kardiyolog", "gastroenterolog", "görüntüleme", "rehabilitasyon", "nöroloji"]),
    ("Güzellik & Bakım", ["kuaför", "kuaförü", "berber", "güzellik", "=spa", "manikür", "masaj", "epilasyon",
                          "dövme", "solaryum"]),
    ("Otomotiv & Ulaşım", ["benzin", "araba", "araç", "oto", "otopark", "park yeri", "taksi", "otobüs",
                           "metro", "tren", "terminal", "ulaşım", "motosiklet", "lastik", "otomotiv",
                           "motorlu", "akaryakıt", "iskele", "havaalanı", "havalimanı", "vapur"]),
    ("Konaklama", ["otel", "pansiyon", "hostel", "apart otel", "konaklama", "tatil köyü", "butik otel"]),
    ("Kafe & Tatlı", ["kafe", "kahve", "pastane", "tatlı", "tatlıcı", "fırın", "fırını", "çay", "çaycı",
                      "dondurma", "dondurmacı", "kahvaltı", "baklava", "börekçi", "simit", "nargile"]),
    ("Restoran", ["restoran", "restoranı", "kebap", "kebapçı", "dönerci", "döner", "köfteci", "mangal",
                  "pideci", "lokanta", "lokantası", "meyhane", "balık", "hamburger", "pizza", "pizzacı",
                  "büfe", "ocakbaşı", "=bar", "=barı", "=pub", "yemek", "mantı", "lahmacun", "çiğ köfte", "kokoreç",
                  "dürüm", "steak", "sushi", "fast food", "tantuni", "çorbacı", "et lokantası", "bistro",
                  "yiyecek", "tostçu", "yeme içme"]),
    ("Market & Alışveriş", ["market", "süpermarket", "hipermarket", "manav", "şarküteri", "bakkal", "kasap",
                            "mağaza", "mağazası", "alışveriş", "avm", "kitapçı", "ayakkabıcı", "kuyumcu",
                            "optik", "butik", "pazar", "pazarı", "giyim", "mobilya", "elektronik", "oyuncak",
                            "çiçekçi", "tekel", "içki", "outlet", "kırtasiye", "hırdavat", "nalbur", "dükkanı", "sahaf", "meyve sebze"]),
    ("Eğitim", ["okul", "okulu", "anaokulu", "kreş", "eğitim", "üniversite", "üniversitesi", "kütüphane",
                "kütüphanesi", "kurs", "dershane", "özel ders", "lise", "ilkokul", "ortaokul", "kolej",
                "okul öncesi", "etüt", "yurt", "yurdu", "sınav", "akademik"]),
    ("Kültür & Eğlence", ["müze", "müzesi", "park", "parkı", "sanat", "etkinlik", "spor", "sinema",
                          "tiyatro", "konser", "plaj", "bahçe", "bahçesi", "spor salonu", "fitness",
                          "havuz", "oyun", "eğlence", "cami", "camii", "kilise", "türbe", "tarihi",
                          "turistik", "galeri", "hayvanat", "akvaryum", "mesire", "manzara", "kale", "kültür",
                          "pilates", "yoga"]),
    ("Kamu & Hizmet", ["devlet", "belediye", "belediyesi", "noter", "noterliği", "postane", "vergi",
                       "resmi", "adalet", "adliye", "itfaiye", "askeri", "karakol", "emniyet", "polis",
                       "banka", "bankası", "=atm", "sigorta", "avukat", "hukuk", "muhasebe", "muhasebeci",
                       "mali", "emlak", "emlakçı", "gayrimenkul", "terzi", "tamir", "tamircisi", "servis",
                       "servisi", "elektrikçi", "tesisatçı", "kargo", "kurye", "dernek", "vakıf", "ofis",
                       "ofisi", "şirketi", "danışman", "danışmanı", "çevirmen", "nüfus", "muhtarlık",
                       "temizlik", "kuru temizleme", "fotoğrafçı", "matbaa", "nakliyat"]),
]

VISIT_KEYS = {
    "Yemeğinizi işletmede mi yediniz, paket olarak mı aldınız yoksa evinize mi söylediniz": "service_type",
    "Ne yediniz": "meal_type",
    "Kişi başı ne kadar harcadınız": "spend_per_person",
}
REL_DATE_RE = re.compile(r"(bir|\d+)\s+(dakika|saat|gün|hafta|ay|yıl)\s+önce")
UNIT_DAYS = {"dakika": 0, "saat": 0, "gün": 1, "hafta": 7, "ay": 30.44, "yıl": 365.25}


def category_group(category):
    if not isinstance(category, str) or not category.strip():
        return "Diğer"
    first = category.split(",")[0].strip()
    low = first.replace("I", "ı").replace("İ", "i").lower()
    tokens = low.split()
    for group, keys in GROUP_RULES:
        for key in keys:
            if key.startswith("="):
                hit = key[1:] in tokens
            elif " " in key:
                hit = key in low
            else:
                hit = any(t.startswith(key) for t in tokens)
            if hit:
                return group
    return "Diğer"


def find_district(name):
    m = DISTRICT_RE.search(name)
    if not m:
        return None
    hit = m.group(1)
    for key, district in DISTRICT_KEYS.items():
        if key.lower() == hit.lower():
            return district
    return None


def parse_visit(raw):
    out = {"service_type": None, "meal_type": None, "spend_per_person": None}
    if not isinstance(raw, str) or not raw.startswith("{"):
        return out
    try:
        data = json.loads(raw)
    except ValueError:
        return out
    for key, col in VISIT_KEYS.items():
        if key in data:
            out[col] = str(data[key])
    return out


def approx_month(rel):
    if not isinstance(rel, str):
        return None
    m = REL_DATE_RE.search(rel)
    if not m:
        return None
    n = 1 if m.group(1) == "bir" else int(m.group(1))
    days = n * UNIT_DAYS[m.group(2)]
    return (COLLECTED_AT - pd.Timedelta(days=days)).strftime("%Y-%m")


def build_place_table(raw):
    keys = ["place_name", "place_category", "place_overall_rating", "place_total_reviews"]
    places = raw[keys + ["place_category_types"]].drop_duplicates(keys).reset_index(drop=True)
    places = places.sort_values(keys).reset_index(drop=True)
    places["place_id"] = ["PL" + str(i + 1).zfill(5) for i in range(len(places))]
    places["category_group"] = places["place_category"].map(category_group)
    places["district"] = places["place_name"].map(find_district)
    places["city"] = "İstanbul"
    places.loc[places["district"].isna(), "city"] = None
    return places


def spend_mode(values):
    values = values.dropna()
    if values.empty:
        return None
    return values.mode().iloc[0]


def summarize_places(places, reviews):
    agg = reviews.groupby("place_id").agg(
        n_reviews=("review_id", "size"),
        avg_rating=("rating", "mean"),
        positive_ratio=("label", lambda s: (s == "pozitif").mean()),
        negative_ratio=("label", lambda s: (s == "negatif").mean()),
        avg_food=("food_rating", "mean"),
        avg_service=("service_rating", "mean"),
        avg_atmosphere=("atmosphere_rating", "mean"),
        typical_spend=("spend_per_person", spend_mode),
    )
    out = places.merge(agg, on="place_id", how="inner")
    for col in ["avg_rating", "positive_ratio", "negative_ratio", "avg_food", "avg_service", "avg_atmosphere"]:
        out[col] = out[col].round(3)
    out = out.rename(columns={
        "place_name": "name", "place_category": "category", "place_category_types": "category_types",
        "place_overall_rating": "google_rating", "place_total_reviews": "google_review_count",
    })
    cols = ["place_id", "name", "category", "category_group", "category_types", "district", "city",
            "google_rating", "google_review_count", "n_reviews", "avg_rating", "positive_ratio",
            "negative_ratio", "avg_food", "avg_service", "avg_atmosphere", "typical_spend"]
    return out[cols]


def attach_place_ids(raw, places):
    keys = ["place_name", "place_category", "place_overall_rating", "place_total_reviews"]
    return raw.merge(places[keys + ["place_id"]], on=keys, how="left")

