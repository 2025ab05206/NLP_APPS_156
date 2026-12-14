"""
Text cleaning, validation and sentence splitting.

Important: we do NOT lowercase, lemmatise, stem or remove stop words.
Those steps would destroy exactly the information a grammar checker
needs (tense, number, articles, word order, capital letters).
We only normalise unicode / whitespace and split into sentences.
"""

import re
import unicodedata

MAX_CHARS = 5000        # limit for one request
MAX_SENTENCES = 60      # to keep response time reasonable

# curly quotes and other characters copied from Word / PDFs
CHAR_MAP = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", " ": " ",
}


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    for k, v in CHAR_MAP.items():
        text = text.replace(k, v)
    # collapse multiple spaces / newlines
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def validate_text(text):
    """Returns an error message, or None if the input is fine."""
    if text is None:
        return "Field 'text' is missing."
    if not isinstance(text, str):
        return "Field 'text' must be a string."
    if text.strip() == "":
        return "Input text is empty."
    if len(text) > MAX_CHARS:
        return f"Input is too long (max {MAX_CHARS} characters)."
    if not re.search(r"[A-Za-z]", text):
        return "Input does not contain any English words."
    return None


def split_sentences(text, nlp):
    """Sentence tokenisation using the spaCy dependency parser."""
    doc = nlp(text)
    sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
    return sentences[:MAX_SENTENCES]


def same_sentence(a, b):
    """True if two sentences differ only by spacing."""
    def norm(s):
        s = re.sub(r"\s+([.,!?;:])", r"\1", s)
        return re.sub(r"\s+", " ", s).strip()
    return norm(a) == norm(b)
