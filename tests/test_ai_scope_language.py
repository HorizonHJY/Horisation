"""The 语言 (reply-language) rule from scope.md must reach every tarot
prompt — the follow-up system prompts and the scope block that is appended
to every reader. Horizon's rule (2026-12-08): English question -> English
answer, Chinese -> Chinese; no question -> Chinese.

Run:  python -m pytest tests/test_ai_scope_language.py -q
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Service.ai.scope import prompt_block                           # noqa: E402
from Backend.Service.ai.prompts.tarot import (                              # noqa: E402
    _FOLLOWUP_SYSTEM,
    _DAILY_FOLLOWUP_SYSTEM,
    FOLLOWUP_VERSION,
    DAILY_FOLLOWUP_VERSION,
)


def _has_language_rule(text: str) -> bool:
    return '语言' in text and '英文提问' in text and '中文提问' in text


def test_prompt_block_plain_includes_language_rule():
    assert _has_language_rule(prompt_block())


def test_prompt_block_json_includes_language_rule():
    assert _has_language_rule(prompt_block(json_reply=True))


def test_followup_system_has_language_rule():
    assert _has_language_rule(_FOLLOWUP_SYSTEM)


def test_daily_followup_system_has_language_rule():
    assert _has_language_rule(_DAILY_FOLLOWUP_SYSTEM)


def test_followup_versions_bumped():
    # Bumped alongside the new language rule so clients/analytics can tell
    # the old prompt from the new one.
    assert FOLLOWUP_VERSION == 'tarot-ask-v2'
    assert DAILY_FOLLOWUP_VERSION == 'tarot-daily-ask-v2'


def test_prompt_block_still_carries_scope_sections():
    # The language rule is additive — the existing 只回答 / 不回答 / 拒答话术
    # must still be there.
    plain = prompt_block()
    assert '只回答' in plain
    assert '不回答' in plain
    assert '范围' in plain
