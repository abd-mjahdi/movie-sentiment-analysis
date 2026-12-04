import re

HTML_TAG_RE = re.compile(r"<[^>]+>")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text_basic(text: str) -> str:
    """Remove HTML tags and normalize whitespace (used for BERT)."""
    text = HTML_TAG_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def clean_text_lstm(text: str) -> str:
    """Clean and lowercase text for GloVe + LSTM tokenization."""
    text = clean_text_basic(text).lower()
    text = NON_ALNUM_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def tokenize_lstm(text: str) -> list[str]:
    """Split cleaned text into word tokens."""
    cleaned = clean_text_lstm(text)
    if not cleaned:
        return []
    return cleaned.split()
