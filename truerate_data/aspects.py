"""Keyword based aspect tags. Matching is done on the lowercased text by word prefix."""

PLACE_ASPECTS = {
    "lezzet": ["lezzet", "lezzetli", "yemek", "tadı", "tat ", "porsiyon", "taze", "bayat", "pişmiş", "kahvaltı"],
    "servis": ["servis", "garson", "personel", "çalışan", "ilgi", "güleryüz", "güler yüz", "kaba", "saygısız"],
    "fiyat": ["fiyat", "pahalı", "ucuz", "hesap", "uygun", "fahiş", "ücret"],
    "ortam": ["ortam", "atmosfer", "manzara", "dekor", "müzik", "sessiz", "gürültü", "kalabalık", "ferah"],
    "temizlik": ["temiz", "hijyen", "kirli", "pis", "tuvalet"],
    "bekleme": ["bekle", "sıra", "randevu", "geç geldi", "hızlı", "yavaş"],
    "doktor": ["doktor", "hekim", "hemşire", "muayene", "tedavi", "ameliyat"],
}

PRODUCT_ASPECTS = {
    "kargo": ["kargo", "teslim", "paket", "hızlı geldi", "geç geldi", "ulaştı"],
    "kalite": ["kalite", "kaliteli", "kalitesiz", "malzeme", "kumaş", "sağlam", "dayanıklı", "dikiş"],
    "fiyat": ["fiyat", "pahalı", "ucuz", "performans", "indirim", "değer"],
    "beden": ["beden", "kalıp", "dar ", "bol ", "küçük geldi", "büyük geldi", "tam oldu"],
    "gorunum": ["renk", "görünüm", "şık", "tasarım", "fotoğraf", "görsel", "duruş"],
    "satici": ["satıcı", "mağaza", "iade", "değişim", "iletişim"],
    "kullanim": ["kullanış", "rahat", "pratik", "şarj", "ses", "koku", "cilt"],
}


def tag_aspects(text_clean, aspects):
    padded = " " + text_clean + " "
    found = [name for name, keys in aspects.items() if any(" " + k in padded for k in keys)]
    return "|".join(found)
