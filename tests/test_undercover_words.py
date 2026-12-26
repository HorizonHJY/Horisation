"""Who Is the Undercover word bank: shape and repeats.

Run:  python -m pytest tests/test_undercover_words.py -q
Reads the JSON file; never opens the database.
"""

import json
import os
import re
import sys
import unicodedata
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

with open(os.path.join(ROOT, 'Backend', 'data', 'undercover_words.json'), encoding='utf-8') as f:
    PAIRS = json.load(f)['pairs']

MAX_LEN = 6   # one line on the word card at 390 px (34 px type)


def plain(word):
    """The word without punctuation, spaces, case or width differences."""
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', word)).lower()


def test_every_entry_is_two_short_words():
    for pair in PAIRS:
        assert isinstance(pair, list) and len(pair) == 2, pair
        for word in pair:
            assert isinstance(word, str) and word == word.strip(), pair
            assert 1 <= len(word) <= MAX_LEN, pair


def test_no_word_is_used_twice():
    """Covers a repeated pair, a pair the other way round, and a word paired
    with itself."""
    seen = Counter(plain(word) for pair in PAIRS for word in pair)
    assert [word for word, n in seen.items() if n > 1] == []


def test_the_game_reads_the_whole_bank():
    from Backend.Controller import uc_db
    assert uc_db.load_pairs() == PAIRS
