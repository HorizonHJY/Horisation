"""Cat stickers in message text, on the server side.

A sticker is stored in a message as ``[cat:<id>]`` (see
frontend/src/lib/stickers.js) and drawn by the web client. A push notification
is plain text, so there it reads as the sticker's name in the reader's
language. Ids and names match the frontend dictionary; tests/test_stickers.py
fails when they drift.
"""
import re

#: id -> (English, Chinese)
NAMES = {
    'smile':   ('Smiling cat', '猫猫微笑'),
    'laugh':   ('Laughing cat', '猫猫笑哭'),
    'cry':     ('Crying cat', '猫猫大哭'),
    'sad':     ('Sad cat', '猫猫委屈'),
    'stars':   ('Starry eyed cat', '猫猫星星眼'),
    'smirk':   ('Smirking cat', '猫猫坏笑'),
    'dunno':   ('Puzzled cat', '猫猫不知道'),
    'shock':   ('Shocked cat', '猫猫震惊'),
    'angry':   ('Angry cat', '猫猫生气'),
    'ears':    ('Grumpy cat', '猫猫飞机耳'),
    'meh':     ('Unimpressed cat', '猫猫无语'),
    'awkward': ('Awkward cat', '猫猫尴尬'),
    'sleep':   ('Sleeping cat', '猫猫睡觉'),
    'yawn':    ('Yawning cat', '猫猫哈欠'),
    'eat':     ('Eating cat', '猫猫干饭'),
    'peek':    ('Peeking cat', '猫猫暗中观察'),
    'cool':    ('Cool cat', '猫猫耍酷'),
}

_CODE = re.compile(r'\[cat:([a-z]+)\]')


def to_words(text: str, lang: str = 'en') -> str:
    """``[cat:cry]`` → ``[Crying cat]``. Unknown codes stay as written."""
    column = 1 if lang == 'zh' else 0

    def name(match):
        names = NAMES.get(match.group(1))
        return f'[{names[column]}]' if names else match.group(0)

    return _CODE.sub(name, text)


def clip(text: str, limit: int) -> str:
    """The first ``limit`` characters, without half a sticker code at the end."""
    cut = text[:limit]
    for match in _CODE.finditer(text):
        if match.start() < limit < match.end():
            return cut[:match.start()]
    return cut
