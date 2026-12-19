"""Case-insensitive substring filtering for public user-generated text."""
from functools import lru_cache
import logging
from pathlib import Path

WORD_LIST = Path(__file__).resolve().parents[1] / 'data' / 'banned_words.txt'


@lru_cache(maxsize=1)
def _load_words():
    try:
        return tuple(word.strip().casefold()
                     for word in WORD_LIST.read_text(encoding='utf-8').splitlines()
                     if word.strip() and not word.lstrip().startswith('#'))
    except (OSError, UnicodeError):
        logging.getLogger(__name__).exception('Content word list unavailable; rejecting text')
        return None


def check(text):
    """True means blocked; fail closed if the word list cannot be loaded."""
    words = _load_words()
    if words is None:
        return True
    folded = text.casefold()
    return any(word in folded for word in words)
