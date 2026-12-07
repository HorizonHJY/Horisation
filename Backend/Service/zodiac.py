"""Western zodiac from a birthday — arithmetic only, computed on the server.

The badge on a profile is derived from the stored birthday at read time and
never stored itself, so a changed birthday can never leave a stale sign
behind. The exact date stays owner-only; the sign is the only thing a
visitor learns from it.

Boundaries are the common tropical dates (Aries starts 21 March). The cusp
days shift by a day in some years depending on the solstice, but a profile
badge is not an ephemeris, and a fixed table is what people expect to see.
"""
from datetime import date
from typing import Optional

# (month, day) the sign starts, in calendar order starting from Capricorn's
# second half in January. Each entry covers from its start to the day before
# the next entry's start; Capricorn wraps around the year end.
SIGNS = [
    ((1, 20),  'aquarius',    'Aquarius',    '水瓶座', '♒'),
    ((2, 19),  'pisces',      'Pisces',      '双鱼座', '♓'),
    ((3, 21),  'aries',       'Aries',       '白羊座', '♈'),
    ((4, 20),  'taurus',      'Taurus',      '金牛座', '♉'),
    ((5, 21),  'gemini',      'Gemini',      '双子座', '♊'),
    ((6, 21),  'cancer',      'Cancer',      '巨蟹座', '♋'),
    ((7, 23),  'leo',         'Leo',         '狮子座', '♌'),
    ((8, 23),  'virgo',       'Virgo',       '处女座', '♍'),
    ((9, 23),  'libra',       'Libra',       '天秤座', '♎'),
    ((10, 23), 'scorpio',     'Scorpio',     '天蝎座', '♏'),
    ((11, 22), 'sagittarius', 'Sagittarius', '射手座', '♐'),
    ((12, 22), 'capricorn',   'Capricorn',   '摩羯座', '♑'),
]
_CAPRICORN = SIGNS[-1]


def _coerce(birthday) -> Optional[date]:
    if birthday is None or birthday == '':
        return None
    if isinstance(birthday, date):
        return birthday
    try:
        return date.fromisoformat(str(birthday)[:10])
    except ValueError:
        return None


def zodiac_for(birthday) -> Optional[dict]:
    """The compact badge for a birthday, or None when there is no birthday.

    Accepts a `date` or an ISO `YYYY-MM-DD` string (the shape `_user_to_dict`
    hands around). Returns `{key, name, name_zh, symbol}`.
    """
    d = _coerce(birthday)
    if d is None:
        return None
    md = (d.month, d.day)
    picked = _CAPRICORN                       # 1 Jan – 19 Jan
    for sign in SIGNS:
        if md >= sign[0]:
            picked = sign                     # the last start we have passed
    _, key, name, name_zh, symbol = picked
    return {'key': key, 'name': name, 'name_zh': name_zh, 'symbol': symbol}
