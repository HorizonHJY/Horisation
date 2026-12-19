"""Word lists load once per worker and failures reject text without a 500."""
from pathlib import Path
from unittest.mock import patch

import pytest

from Backend.Service import content_filter


@pytest.fixture(autouse=True)
def clear_word_cache():
    content_filter._load_words.cache_clear()
    yield
    content_filter._load_words.cache_clear()


def test_word_list_is_parsed_once_case_insensitively():
    with patch.object(Path, 'read_text', return_value='# ignored\n\n BANNED Word \n') as read:
        assert content_filter.check('Contains banned WORD here')
        assert not content_filter.check('Allowed words')
        assert read.call_count == 1


@pytest.mark.parametrize('error', [FileNotFoundError(), PermissionError(), UnicodeError()])
def test_unavailable_word_list_fails_closed_and_is_cached(error):
    with patch.object(Path, 'read_text', side_effect=error) as read:
        assert content_filter.check('Any submitted text')
        assert content_filter.check('Another submission')
        assert read.call_count == 1
