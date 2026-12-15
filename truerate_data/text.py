import re
import unicodedata

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?<!\d)(\+?90[\s-]?)?0?\(?5\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)")
SPACE_RE = re.compile(r"\s+")
REPEAT_RE = re.compile(r"(.)\1{3,}")
NON_WORD_RE = re.compile(r"[^0-9a-zçğıöşüâîû\s]")
LETTER_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]")

TR_STOPWORDS = {
    "ve", "bir", "bu", "çok", "da", "de", "için", "ile", "ama", "gibi", "daha",
    "en", "ne", "var", "yok", "olarak", "olan", "her", "ben", "biz", "siz",
    "güzel", "iyi", "ürün", "teşekkür", "ederim", "tavsiye", "değil", "kadar",
    "mi", "mı", "şu", "o", "ki", "hiç", "gayet", "harika", "kötü", "geldi",
}
EN_STOPWORDS = {
    "the", "and", "is", "was", "to", "of", "it", "for", "very", "with", "this",
    "that", "you", "are", "were", "but", "not", "they", "we", "my", "have",
    "good", "great", "place", "food", "service", "nice", "in", "on", "at",
}
TR_CHARS = set("çğıöşüÇĞİÖŞÜ")


def normalize(text):
    """Light cleaning that keeps casing, punctuation and emojis (for transformer models)."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = URL_RE.sub("<URL>", text)
    text = EMAIL_RE.sub("<EMAIL>", text)
    text = PHONE_RE.sub("<TEL>", text)
    text = REPEAT_RE.sub(r"\1\1", text)
    return SPACE_RE.sub(" ", text).strip()


def turkish_lower(text):
    return text.replace("I", "ı").replace("İ", "i").lower()


def clean_for_bow(text):
    """Lowercased, punctuation-free version for TF-IDF / classic ML."""
    text = turkish_lower(text)
    text = text.replace("<url>", " ").replace("<email>", " ").replace("<tel>", " ")
    text = NON_WORD_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def has_letters(text):
    return bool(LETTER_RE.search(text))


def looks_turkish(text):
    tokens = turkish_lower(text).split()
    if not tokens:
        return False
    if any(ch in TR_CHARS for ch in text):
        return True
    tr = sum(t in TR_STOPWORDS for t in tokens)
    en = sum(t in EN_STOPWORDS for t in tokens)
    if en >= 2 and en > tr:
        return False
    return True


def rating_to_label(rating):
    if rating <= 2:
        return "negatif"
    if rating == 3:
        return "notr"
    return "pozitif"
