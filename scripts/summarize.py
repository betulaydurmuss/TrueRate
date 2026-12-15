"""Generate Trendyol-style structured Turkish summaries for TrueRate analysis JSON files."""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_MODELS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"

SYSTEM_INSTRUCTION = (
    "Sen TrueRate platformu için Türkçe mekan ve ürün yorumlarını özetleyen bir yapay zeka asistanısın. "
    "Görevin, verilen sayısal analiz skorları, ton rehberi ve örnek kullanıcı yorumlarına dayanarak "
    "ziyaretçiler/alıcılar için kısa, objektif, akıcı ve Trendyol tarzı bir özet üretmektir.\n\n"
    "ZORUNLU KURALLAR:\n"
    "1. UYDURMA YASAK: Yalnızca verilen yorumlarda ve konu/yemek skorlarında AÇIKÇA geçen bilgileri yaz. "
    "Yorumlarda geçmeyen hiçbir özelliği (ör. 'merkezi konum', 'uygun fiyat', 'hızlı kargo') boşluk doldurmak için kesinlikle uydurma. "
    "Yeterli olumlu yön yoksa `highlights` 0, 1 veya 2 madde olabilir.\n"
    "2. BAŞLANGIÇ VE AD KURALI: Arayüz kartında mekan/ürün adı zaten başlık olarak göründüğü için `text` cümlesine "
    "mekanın veya ürünün tam adını (özellikle Trendyol'daki Türkçe karaktersiz/ASCII ürün adını) kopyalayarak BAŞLAMA! "
    "Bunun yerine doğal bir Türkçe özneyle başla (ör. 'Bu bileklik...', 'Bu kulaklık...', 'Bu restoran...', 'İşletme...', 'Klinik...'). "
    "Türkçe karaktersiz ('kup detayli', 'dortlu', 'kulaklik', 'kadin', 'dugmeli' gibi) kelimeleri asla kullanma.\n"
    "3. METİNDE SAYI YASAK: `text`, `highlights` ve `warnings` içinde KESİNLİKLE yüzde oranı, puan veya sayısal skor yazma "
    "(ör. '%82', 'yüzde 59', '4.6 ortalama', '5 üzerinden', '10/10' KULLANMA). Sayısal verileri sadece genel tonu belirlemek için kullan.\n"
    "4. KLİŞE İFADE YASAK: `tam not`, `tam puan`, `kusursuz`, `mükemmelin ötesi` gibi klişe ve abartılı ifadeler KULLANMA.\n"
    "5. TON DENGESİ: Verilen 'Ton Rehberi' satırına harfiyen uy.\n"
    "   - Pozitif oran %65+ iken sadece negatif yazılı örnekler varsa 'Değerlendirmelerin çoğu olumlu olsa da yazılı yorumlarda ... eleştirileri öne çıkıyor' gibi bir denge kur.\n"
    "   - Pozitif oran %65+ iken kesinlikle 'bazı ziyaretçilerden olumlu' veya 'bir kısmı memnun' diyerek olumlu çoğunluğu küçültme.\n"
    "   - Negatif oran %25+ iken 'genel olarak olumlu' veya 'yüksek memnuniyet' deme; başlıca şikayetleri `text` içinde mutlaka açıkça belirt.\n"
    "6. KİŞİ ADI YASAK (KVKK): Yorum metinlerinde geçen çalışan, doktor, öğretmen, müşteri veya sosyal medya fenomeni adlarını "
    "(ör. 'Gülçin hoca', 'Mehmet bey', '@kullanici') özet metnine veya maddelere KESİNLİKLE yazma; "
    "bunun yerine 'eğitmenler', 'personel', 'doktor', 'eczacı', 'işletme sahibi' gibi genel ifadeler kullan.\n"
    "7. KATEGORİ UYUMU VE GÜRÜLTÜ FİLTRESİ: Kaydın kategorisiyle açıkça alakasız yorumları (başka ürüne ait yorumlar, Türkçe dışı metinler) görmezden gel.\n"
    "8. YEMEK SKORLARI: Varsa dish_scores içindeki öne çıkan yemek/içecek skorlarını doğal biçimde özete yansıt.\n"
    "9. MADDE ÜSLUBU (ÇOK ÖNEMLİ): `highlights` ve `warnings` içindeki HER madde YALNIZCA **2–6 kelimelik kısa bir isim tamlaması** olmalıdır (en fazla 7 kelime). "
    "ASLA fiil/yüklem içeren tam cümle yazma! ('...bulunuyor', '...ediliyor', '...sağlıyor', '...kazandırır', '...olabilir', '...gerekiyor' YASAK.)\n"
    "   - Doğru örnekler: 'Güler yüzlü ve ilgili personel', 'Lezzetli köfte ve çorbalar', 'Uzun bekleme süreleri', 'Yüksek fiyat algısı'\n"
    "   - Yanlış örnekler: 'Fiyatlar yüksek bulunuyor', 'Kısa sürede teslim ediliyor', 'Çocukların gelişimine katkı sağlıyor'\n"
    "10. TÜRKÇE YAZIM: Türkçe yazım ve ek kurallarına eksiksiz uy; harf düşmesi veya tekrarlı harf hatası yapma.\n"
    "11. `text` uzunluğu: 2–3 cümlelik akıcı ve objektif bir Türkçe özet olsun."
)

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "text": {"type": "STRING"},
        "highlights": {"type": "ARRAY", "items": {"type": "STRING"}},
        "warnings": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["text", "highlights", "warnings"],
}

CLICHE_RE = re.compile(r"\b(tam not|tam puan|10/10|kusursuz)\b", re.I)
NUMBER_SCORE_RE = re.compile(
    r"(%\s*\d+|\byüzde\s*\d+|\b\d+[.,]\d+\b|\b5\s*üzerinden\b)",
    re.I,
)
OVERLY_POSITIVE_RE = re.compile(
    r"(yüksek\s+(?:bir\s+)?memnuniyet|genel\s+olarak\s+olumlu|büyük\s+oranda\s+beğen|genellikle\s+yüksek\s+memnuniyet|olumlu\s+geri\s+dönüşler\s+alan)",
    re.I,
)
MINIMIZING_POSITIVE_RE = re.compile(
    r"(bir\s+kısmı\s+(?:memnun|beğen|sunulan)|bazı\s+(?:ziyaretçilerden|müşterilerden|kullanıcılardan)\s+olumlu|kısmen\s+olumlu)",
    re.I,
)
CONTRAST_OR_NEG_RE = re.compile(
    r"(eleştir|şikayet|olumsuz|ancak|fakat|bununla birlikte|öte yandan|rağmen|sorun|yavaş|pahalı|eksik|memnun\s+kalma|düşük\s+puan|karışık)",
    re.I,
)
PERSON_TITLE_RE = re.compile(
    r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,}\s+(?:hoca(?:nın|ya|yı|sı|m)?|bey(?:in|e|i|'in|'e|'i)?|hanım(?:ın|a|ı|'ın|'a|'ı)?|usta(?:nın|ya|yı)?)\b"
)
ASCII_TURKISH_RE = re.compile(
    r"\b(?:detayli|dortlu|kulaklik|kadin|gunes|gozlugu|dugmeli|takim|corap|masasi|duzlestirici|beyazlatici|buyuk|kucuk|sirt|cantasi|cirtli|kitabi|yukselen|cok|gozlu|gecirmez|kumas|aydinlatici)\b"
)
BULLET_VERB_RE = re.compile(
    r"\b\w*(?:bulunuyor|ediliyor|sağlıyor|sunuyor|kazanıyor|gerekiyor|öneriliyor|görülüyor|yaşanabiliyor|yaşanıyor|belirtiliyor|oluşturuyor|alabiliyor|verebiliyor|yapabiliyor|olabiliyor|kalabiliyor|çekiyor|kazandırır|yaşanabilir|yapabilir|görülebilir|olabilir)\b$",
    re.I,
)


def _extract_review_text(item) -> str:
    """Extract review text whether item is a dict ({'text': ...}) or a plain string."""
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        return str(item.get("text") or "").strip()
    return ""


def _extract_review_key(item, text: str) -> str:
    """Build a stable deduplication key without requiring review_id."""
    if isinstance(item, dict) and item.get("review_id"):
        return str(item["review_id"])
    return " ".join(text.split())


def _has_review_sentiment(record: dict, target_sentiment: str) -> bool:
    for buckets in (record.get("example_reviews") or {}).values():
        if any(_extract_review_text(item) for item in ((buckets or {}).get(target_sentiment) or [])):
            return True
    return False


def find_policy_violations(summary: dict, record: dict) -> list[str]:
    """Return human-readable rule violations for retry/audit."""
    violations = []
    text = summary.get("text", "")
    highlights = summary.get("highlights", [])
    warnings = summary.get("warnings", [])
    full_blob = " ".join([text] + highlights + warnings)

    if CLICHE_RE.search(full_blob):
        violations.append("klişe ifade ('tam not' / 'tam puan' / 'kusursuz' vb.) kullanma")
    if NUMBER_SCORE_RE.search(full_blob):
        violations.append("metinde veya maddelerde yüzde oranı ya da puan sayısı yazma")
    if PERSON_TITLE_RE.search(full_blob):
        violations.append("yorumlarda geçen kişi/çalışan/doktor/hoca adını yazma; genel unvan kullan")

    # Reject ASCII-ized product names or starting text with exact raw record name
    raw_name = (record.get("name") or "").strip()
    lowered_blob = full_blob.replace("İ", "i").replace("I", "ı").lower()
    if raw_name and text.lower().startswith(raw_name.lower()) and len(raw_name.split()) >= 2:
        violations.append("özet cümlesine mekanın/ürünün tam adını kopyalayarak başlama; 'Bu ürün...', 'Bu restoran...' gibi doğal özne kullan")
    elif record.get("domain") == "urun" and ASCII_TURKISH_RE.search(lowered_blob):
        violations.append("Türkçe karaktersiz (ASCII) ürün adı kelimelerini kullanma; düzgün Türkçe karşılıklarını yaz")

    # Check bullet style: max 7 words and no finite-verb sentence endings
    for item in highlights + warnings:
        words = item.strip().rstrip(".").split()
        if len(words) > 7:
            violations.append(
                f"madde çok uzun ({len(words)} kelime: '{item}'); tüm highlights/warnings maddelerini en fazla 6-7 kelimelik kısa isim tamlaması yap"
            )
            break
        if BULLET_VERB_RE.search(item.strip().rstrip(".")):
            violations.append(
                f"madde tam cümle gibi fiille bitiyor ('{item}'); fiilsiz kısa isim tamlaması olarak yaz"
            )
            break

    reviews_blob = " ".join(
        _extract_review_text(item)
        for buckets in (record.get("example_reviews") or {}).values()
        for items in (buckets or {}).values()
        for item in (items or [])
    ).lower()
    if re.search(r"merkezi\s+(?:konum|lokasyon)", full_blob, re.I) and not re.search(
        r"(merkez|konum|lokasyon|ulaşım)", reviews_blob
    ):
        violations.append("yorumlarda geçmeyen 'merkezi konum/lokasyon' bilgisini uydurma")

    ratio = record.get("sentiment_ratio") or {}
    pos_ratio = ratio.get("pozitif") or 0
    neg_ratio = ratio.get("negatif") or 0

    if pos_ratio >= 0.60 and MINIMIZING_POSITIVE_RE.search(text):
        violations.append(
            "pozitif oran %60+ olduğu için 'bir kısmı memnun' veya 'bazı ziyaretçilerden olumlu' diyerek çoğunluğu küçültme"
        )
    if pos_ratio >= 0.60 and not _has_review_sentiment(record, "pozitif"):
        if not re.search(r"(olumlu|beğen|memnun|yüksek puan|çoğunlu)", text, re.I):
            violations.append(
                "yazılı örnekler sadece negatif olsa da değerlendirmelerin çoğunluğu olumlu; bunu metnin başında belirt"
            )
    if neg_ratio >= 0.25:
        if OVERLY_POSITIVE_RE.search(text):
            violations.append(
                "negatif oranı %25'in üzerinde olduğu için 'genel olarak olumlu / yüksek memnuniyet' deme; olumsuz yönleri metinde açıkça belirt"
            )
        elif not CONTRAST_OR_NEG_RE.search(text):
            violations.append(
                "negatif oranı %25'in üzerinde olduğu için 'text' içine başlıca şikayet/olumsuz yönleri de mutlaka ekle"
            )
    return violations


def collect_unique_reviews(example_reviews: dict, max_reviews: int = 14) -> list[dict]:
    """Deduplicate example_reviews by text (or review_id if present) with sentiment/aspect context."""
    if not isinstance(example_reviews, dict):
        return []

    seen: dict[str, dict] = {}
    aspects_ordered = ["genel"] + [k for k in example_reviews.keys() if k != "genel"]

    for aspect in aspects_ordered:
        buckets = example_reviews.get(aspect) or {}
        if not isinstance(buckets, dict):
            continue
        for sentiment in ("pozitif", "negatif", "notr"):
            for item in buckets.get(sentiment) or []:
                text = _extract_review_text(item)
                if not text:
                    continue
                key = _extract_review_key(item, text)
                if key not in seen:
                    seen[key] = {
                        "sentiment": sentiment,
                        "aspects": [aspect],
                        "text": text,
                    }
                elif aspect not in seen[key]["aspects"]:
                    seen[key]["aspects"].append(aspect)

    reviews = list(seen.values())
    if len(reviews) <= max_reviews:
        return reviews

    pos = [r for r in reviews if r["sentiment"] == "pozitif"]
    neg = [r for r in reviews if r["sentiment"] == "negatif"]
    half = max_reviews // 2
    selected = pos[:half] + neg[: max_reviews - min(len(pos), half)]
    if len(selected) < max_reviews:
        remaining = [r for r in reviews if r not in selected]
        selected.extend(remaining[: max_reviews - len(selected)])
    return selected[:max_reviews]


def get_tone_guidance(record: dict) -> str:
    """Compute explicit tone instruction from sentiment_ratio and available review polarity."""
    ratio = record.get("sentiment_ratio") or {}
    neg = ratio.get("negatif") or 0
    pos = ratio.get("pozitif") or 0
    has_pos = _has_review_sentiment(record, "pozitif")

    if pos >= 0.60 and not has_pos:
        return (
            "ORANLAR ÇOĞUNLUKLA OLUMLU AMA YAZILI ÖRNEKLER SADECE NEGATİF: "
            "Değerlendirmelerin çoğu olumlu olmasına rağmen yazılı örnek yorumlarda eleştiriler öne çıkıyor. "
            "Metne mutlaka 'Değerlendirmelerin çoğunluğu olumlu olsa da yazılı yorumlarda ... eleştirileri öne çıkıyor' gibi başla."
        )
    if neg >= 0.50:
        return "AĞIRLIKLI OLUMSUZ (şikayetler baskın; olumsuz deneyimler özetin ana odağı olmalı, varsa sınırlı olumlu noktalar kısaca anılmalı)"
    if neg >= 0.25 and pos >= 0.60:
        return (
            "ÇOĞUNLUK OLUMLU AMA BELİRGİN ELEŞTİRİLİ: Olumlu değerlendirmeler çoğunlukta; "
            "'bir kısmı memnun' veya 'bazı ziyaretçilerden olumlu' DEME! 'Ziyaretçilerin çoğu ... memnun kalırken, "
            "... konularda belirgin eleştiriler de bulunuyor' şeklinde dengeli yaz."
        )
    if neg >= 0.25:
        return "KARIŞIK / BELİRGİN ELEŞTİRİLİ (hem olumlu yönler hem de şikayetler 'text' içinde dengeli biçimde vurgulanmalı; 'genel olarak olumlu' DEME)"
    if neg >= 0.10 or pos < 0.80:
        return "AĞIRLIKLI OLUMLU AMA DİKKAT NOKTALI (çoğunluk memnun, 'bir kısmı memnun' DEME; büyük bölümünün memnun olduğunu vurgulayıp öne çıkan eleştirilere kısaca değin)"
    return "ÇOK OLUMLU (büyük çoğunluk memnun; küçük istisnaları abartma)"


def build_record_prompt(record: dict) -> str:
    """Format a single place or product record into a structured prompt for summarization."""
    domain = record.get("domain", "")
    is_product = domain == "urun"
    entity_type = "Ürün" if is_product else "Mekan"

    lines = [
        f"Tür: {entity_type} (domain: {domain})",
        f"Referans Ad (özete kopyalamadan sadece bağlam için kullan): {record.get('name', 'Bilinmiyor')}",
        f"Kategori: {record.get('category_group') or record.get('category') or 'Belirtilmemiş'}"
        + (f" ({record.get('category')})" if record.get("category_group") and record.get("category") else ""),
    ]

    if is_product:
        if record.get("brand"):
            lines.append(f"Marka: {record['brand']}")
    else:
        loc_parts = [p for p in (record.get("district"), record.get("city")) if p]
        if loc_parts:
            lines.append(f"Konum: {', '.join(loc_parts)}")
        if record.get("typical_spend"):
            lines.append(f"Ortalama Harcama: {record['typical_spend']}")

    ratio = record.get("sentiment_ratio") or {}
    lines.append(f"Ton Rehberi: {get_tone_guidance(record)}")
    lines.append(
        f"İstatistikler (sayıları metne yazma, sadece önem derecesi için kullan): "
        f"Toplam {record.get('n_reviews', 0)} yorum (analiz edilen: {record.get('n_analyzed', 0)}), "
        f"ortalama puan: {record.get('avg_rating')}, "
        f"duygu skoru: {record.get('sentiment_score')}, "
        f"dağılım -> pozitif: %{round((ratio.get('pozitif') or 0) * 100, 1)}, "
        f"nötr: %{round((ratio.get('notr') or 0) * 100, 1)}, "
        f"negatif: %{round((ratio.get('negatif') or 0) * 100, 1)}"
    )

    aspect_scores = record.get("aspect_scores") or {}
    if aspect_scores:
        sorted_aspects = sorted(
            aspect_scores.items(),
            key=lambda kv: (kv[1] or {}).get("n_reviews", 0),
            reverse=True,
        )
        aspect_str = ", ".join(
            f"{k}: {(v or {}).get('score')} ({(v or {}).get('n_reviews')} yorum)" for k, v in sorted_aspects
        )
        lines.append(f"Konu Skorları: {aspect_str}")

    if record.get("positive_aspects"):
        lines.append(f"Güçlü Konular: {', '.join(record['positive_aspects'])}")
    if record.get("negative_aspects"):
        lines.append(f"Zayıf Konular: {', '.join(record['negative_aspects'])}")

    dish_scores = record.get("dish_scores") or {}
    if dish_scores:
        sorted_dishes = sorted(
            dish_scores.items(),
            key=lambda kv: (kv[1] or {}).get("n_reviews", 0),
            reverse=True,
        )[:8]
        dish_str = ", ".join(
            f"{k}: {(v or {}).get('score')} ({(v or {}).get('n_reviews')} yorum)" for k, v in sorted_dishes
        )
        lines.append(f"Yemek/Ürün Alt Skorları (dish_scores): {dish_str}")

    positive_dishes = [str(d).strip() for d in (record.get("positive_dishes") or []) if str(d).strip()]
    if positive_dishes:
        lines.append(f"Öne Çıkan Olumlu Ürün/Yemekler (positive_dishes): {', '.join(positive_dishes)}")

    negative_dishes = [str(d).strip() for d in (record.get("negative_dishes") or []) if str(d).strip()]
    if negative_dishes:
        lines.append(f"Öne Çıkan Olumsuz Ürün/Yemekler (negative_dishes): {', '.join(negative_dishes)}")

    reviews = collect_unique_reviews(record.get("example_reviews") or {})
    if reviews:
        lines.append("\nÖrnek Yorumlar:")
        for idx, rev in enumerate(reviews, 1):
            aspects = ", ".join(rev["aspects"])
            lines.append(f"{idx}. [{rev['sentiment']} | {aspects}] {rev['text']}")

    return "\n".join(lines)


def list_available_models(api_key: str) -> list[str]:
    """Return Gemini model IDs supporting generateContent for the current API key."""
    req = urllib.request.Request(
        GEMINI_MODELS_ENDPOINT,
        headers={"x-goog-api-key": api_key},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    models = []
    for item in body.get("models", []):
        if "generateContent" in item.get("supportedGenerationMethods", []):
            name = item.get("name", "").removeprefix("models/")
            if "gemini" in name:
                models.append(name)
    return models


def _request_gemini(prompt: str, api_key: str, model: str, max_retries: int = 8) -> dict:
    """Execute one Gemini REST call with exponential backoff on transient errors."""
    url = GEMINI_ENDPOINT.format(model=model)
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            return {
                "text": str(parsed.get("text", "")).strip(),
                "highlights": [str(x).strip() for x in parsed.get("highlights", []) if str(x).strip()],
                "warnings": [str(x).strip() for x in parsed.get("warnings", []) if str(x).strip()],
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            is_daily_quota = exc.code == 429 and ("GenerateRequestsPerDay" in err_body or "PerDay" in err_body)
            if exc.code in (429, 500, 502, 503, 504) and not is_daily_quota and attempt < max_retries - 1:
                wait = min(60.0, 2.0 ** (attempt + 1) + 1.0)
                print(f"  [HTTP {exc.code}] {wait:.0f}s bekleniyor...", file=sys.stderr)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Gemini API hatası (HTTP {exc.code}): {err_body}") from exc
        except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
            if attempt < max_retries - 1:
                wait = 2.0 ** (attempt + 1)
                print(f"  [Hata: {exc}] {wait:.0f}s sonra tekrar deneniyor...", file=sys.stderr)
                time.sleep(wait)
                continue
            raise RuntimeError(f"İstek başarısız: {exc}") from exc

    raise RuntimeError("Maksimum deneme sayısı aşıldı.")


def call_gemini(prompt: str, record: dict, api_key: str, model: str) -> dict:
    """Generate a summary and retry up to 2 times if policy checks detect any violation."""
    summary = _request_gemini(prompt, api_key=api_key, model=model)
    for _ in range(2):
        violations = find_policy_violations(summary, record)
        if not violations:
            break
        correction = (
            "\n\nDÜZELTME UYARISI: Bir önceki çıktıda şu kurallar ihlal edildi, bunları düzelterek yeniden üret:\n- "
            + "\n- ".join(violations)
        )
        time.sleep(1.0)
        summary = _request_gemini(prompt + correction, api_key=api_key, model=model)
    return summary


def summarize(sonuc: dict, api_key: Optional[str] = None, model: Optional[str] = None) -> dict:
    """Generate a structured summary dict for a single TrueRate analyze() result.

    Args:
        sonuc: Single record dict produced by analyze() (same schema as JSON records).
        api_key: Optional Gemini API key. Defaults to GEMINI_API_KEY env var.
        model: Optional Gemini model name. Defaults to GEMINI_MODEL env var or DEFAULT_MODEL.

    Returns:
        {"text": str, "highlights": list[str], "warnings": list[str]}
    """
    if not isinstance(sonuc, dict):
        raise TypeError("sonuc bir dict olmalıdır.")

    resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "GEMINI_API_KEY ortam değişkeni tanımlı değil ve api_key parametresi verilmedi."
        )

    resolved_model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    prompt = build_record_prompt(sonuc)
    return call_gemini(prompt, record=sonuc, api_key=resolved_key, model=resolved_model)


def save_json(path: Path, data: dict) -> None:
    """Atomically write JSON output with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def audit_records(records: list[dict]) -> None:
    """Print a quick quality audit over generated summaries."""
    buckets = {
        "klişe": [],
        "sayı/oran": [],
        "kişi_adı": [],
        "ad_kopya/ascii": [],
        "madde_üslup": [],
        "uydurma_konum": [],
        "ton": [],
    }
    for r in records:
        rid = r.get("place_id") or r.get("product_id")
        s = r.get("summary")
        if not isinstance(s, dict):
            continue
        for msg in find_policy_violations(s, r):
            if "klişe" in msg:
                buckets["klişe"].append(rid)
            elif "yüzde" in msg:
                buckets["sayı/oran"].append(rid)
            elif "kişi" in msg:
                buckets["kişi_adı"].append(rid)
            elif "tam adını" in msg or "ASCII" in msg:
                buckets["ad_kopya/ascii"].append(rid)
            elif "madde" in msg:
                buckets["madde_üslup"].append(rid)
            elif "uydurma" in msg:
                buckets["uydurma_konum"].append(rid)
            else:
                buckets["ton"].append(rid)
    summary_str = ", ".join(f"{k}: {len(v)}" for k, v in buckets.items())
    print(f"Denetim -> {summary_str}")
    for k, v in buckets.items():
        if v:
            print(f"  {k}: {v}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TrueRate JSON kayıtları için özet üretir.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/interim/ornek_cikti.json"),
        help="Girdi JSON dosyası (varsayılan: data/interim/ornek_cikti.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Çıktı JSON dosyası (varsayılan: <input>_ozetli.json)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model adı (varsayılan: {DEFAULT_MODEL})")
    parser.add_argument("--api-key", default=None, help="Gemini API anahtarı (yoksa GEMINI_API_KEY env okunur)")
    parser.add_argument("--delay", type=float, default=1.5, help="İstekler arası bekleme süresi sn (varsayılan: 1.5)")
    parser.add_argument("--limit", type=int, default=None, help="En fazla N kayıt işle (test için)")
    parser.add_argument("--ids", nargs="+", default=None, help="Sadece belirtilen place_id/product_id kayıtlarını işle")
    parser.add_argument("--overwrite", action="store_true", help="Mevcut dolu summary alanlarını da yeniden üret")
    parser.add_argument("--dry-run", action="store_true", help="API çağırmadan ilk örnek promptu yazdır")
    parser.add_argument("--audit", action="store_true", help="Mevcut çıktı dosyasını kural ihlallerine karşı denetle")
    parser.add_argument("--list-models", action="store_true", help="API anahtarının erişebildiği Gemini modellerini listele")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.list_models:
        api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("Hata: GEMINI_API_KEY ortam değişkeni tanımlı değil.", file=sys.stderr)
            print('PowerShell: $env:GEMINI_API_KEY = "AIza..."', file=sys.stderr)
            return 1
        for name in list_available_models(api_key):
            print(name)
        return 0

    if not args.input.exists():
        print(f"Girdi dosyası bulunamadı: {args.input}", file=sys.stderr)
        return 1

    output_path = args.output or args.input.with_name(f"{args.input.stem}_ozetli{args.input.suffix}")
    target_ids = set(args.ids) if args.ids else None

    if args.audit:
        audit_target = output_path if output_path.exists() else args.input
        audit_data = json.loads(audit_target.read_text(encoding="utf-8"))
        audit_records(audit_data.get("records", []))
        return 0

    source_path = output_path if (output_path.exists() and (not args.overwrite or target_ids) and not args.dry_run) else args.input
    data = json.loads(source_path.read_text(encoding="utf-8"))
    records = data.get("records", [])

    if args.dry_run:
        sample_count = min(args.limit or 2, len(records))
        shown = 0
        for i, rec in enumerate(records):
            rid = rec.get("place_id") or rec.get("product_id")
            if target_ids and rid not in target_ids:
                continue
            print(f"=== Kayıt {i + 1}/{len(records)} ({rid}) ===")
            print(build_record_prompt(rec))
            print()
            shown += 1
            if shown >= sample_count:
                break
        return 0

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Hata: GEMINI_API_KEY ortam değişkeni tanımlı değil.", file=sys.stderr)
        print('PowerShell: $env:GEMINI_API_KEY = "AIza..."', file=sys.stderr)
        return 1

    processed = 0
    total = len(records)
    try:
        for idx, record in enumerate(records, 1):
            rec_id = record.get("place_id") or record.get("product_id") or f"idx-{idx}"
            if target_ids and rec_id not in target_ids:
                continue
            if record.get("summary") is not None and not args.overwrite:
                continue
            if args.limit is not None and processed >= args.limit:
                break

            name = record.get("name", "")
            print(f"[{idx}/{total}] {rec_id} - {name[:50]}", flush=True)

            record["summary"] = summarize(record, api_key=api_key, model=args.model)
            processed += 1

            if processed % 5 == 0:
                save_json(output_path, data)

            if args.delay > 0:
                time.sleep(args.delay)
    finally:
        if processed > 0:
            save_json(output_path, data)

    print(f"Tamamlandı: {processed} kayıt özetlendi -> {output_path}")
    audit_records(records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
