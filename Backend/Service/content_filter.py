"""Case-insensitive substring filtering for public user-generated text."""
from pathlib import Path

WORD_LIST = Path(__file__).resolve().parents[1] / 'data' / 'banned_words.txt'


def check(text):
    """True means the text contains a banned term (never return the term)."""
    folded = text.casefold()
    return any(word.strip().casefold() in folded
               for word in WORD_LIST.read_text(encoding='utf-8').splitlines()
               if word.strip() and not word.lstrip().startswith('#'))
