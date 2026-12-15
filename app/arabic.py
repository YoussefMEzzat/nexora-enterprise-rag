"""Light text normalization, mostly for Arabic.

Applied to the text we embed, never to the text we show: the user always
sees the original wording in answers and citations.
"""
from __future__ import annotations

import re
import unicodedata

_ARABIC_CHARS = re.compile(r"[؀-ۿ]")
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")  # tashkeel
_TATWEEL = "ـ"
_ALEF_VARIANTS = re.compile(r"[إأآٱ]")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_SPACES = re.compile(r"[ \t ]+")


def detect_language(text: str) -> str:
    """'ar' if most letters are Arabic, else 'en'. Good enough for routing and metadata."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    arabic = sum(1 for c in letters if _ARABIC_CHARS.match(c))
    return "ar" if arabic / len(letters) > 0.3 else "en"


def normalize_arabic(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = _ALEF_VARIANTS.sub("ا", text)
    text = text.replace("ى", "ي")  # alef maqsura -> yaa (common in Egyptian typing)
    text = text.replace("ة", "ه")  # taa marbuta -> haa (users type both)
    text = text.translate(_ARABIC_DIGITS)
    return text


def clean_text(text: str) -> str:
    """Whitespace cleanup that is safe for any language."""
    text = text.replace("\r", "\n")
    text = _SPACES.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_for_embedding(text: str) -> str:
    text = clean_text(text)
    if detect_language(text) == "ar" or _ARABIC_CHARS.search(text):
        text = normalize_arabic(text)
    return text
