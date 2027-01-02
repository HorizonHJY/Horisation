"""猫猫归位: the puzzles, who cleared which level, and the clock of the daily one.

The puzzles are Backend/data/cat_levels.json, written by scripts/build-cat-levels.mjs,
which proves that each has exactly one solution. So `solved` needs only the rules.
Everybody is given the level they have reached: five to learn with, then the rest,
of which LIMIT may be cleared every six hours.

  cat_clears   one row per person and level they cleared
  cat_dailies  one row per person and day they opened the daily puzzle; `ms` is how
               long the first clear took, and nothing changes it afterwards
"""

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import time

from sqlalchemy import BigInteger, Column, Integer, String, func
from sqlalchemy.dialects.sqlite import insert

from Backend.Controller.market_db import Base, Session, User, engine
from Backend.Service.ai.service import BUSINESS_TZ, today_key

_SET = json.loads((Path(__file__).resolve().parents[1] / 'data' / 'cat_levels.json').read_text())
START, LEVELS, DAILY = _SET['start'], _SET['levels'], _SET['daily']
# By number, in the order they are played. The other numbers up to 200 were puzzles in
# earlier releases: their clears are kept, and those above 20 still count.
FIRST, COUNTS_ABOVE = 201, 20
PUZZLES = {**{int(n): regions for n, regions in START.items()}, **dict(enumerate(LEVELS, FIRST))}
LIMIT, LEADERS = 20, 100


class CatClear(Base):
    __tablename__ = 'cat_clears'

    username = Column(String(100), primary_key=True)
    level = Column(Integer, primary_key=True)
    at = Column(BigInteger, nullable=False)           # epoch ms


class CatDaily(Base):
    __tablename__ = 'cat_dailies'

    day = Column(String(10), primary_key=True)        # business day, YYYY-MM-DD
    username = Column(String(100), primary_key=True)
    started_at = Column(BigInteger, nullable=False)   # epoch ms
    ms = Column(BigInteger)


def init_cat_puzzle_db():
    """Create the two tables if missing. Nothing else is touched."""
    Base.metadata.create_all(engine, tables=[CatClear.__table__, CatDaily.__table__])


def now_ms() -> int:
    return int(time.time() * 1000)


# ── Puzzles ───────────────────────────────────────────────────────────────────

def daily_puzzle(day: str) -> str:
    return DAILY[date.fromisoformat(day).toordinal() % len(DAILY)]


def solved(regions: str, cats) -> bool:
    """`cats` is the column of the cat in each row: one per column and colour, none touching."""
    n = round(len(regions) ** .5)
    return (isinstance(cats, list) and len(cats) == n
            and all(type(c) is int and 0 <= c < n for c in cats)
            and len(set(cats)) == n
            and len({regions[r * n + c] for r, c in enumerate(cats)}) == n
            and all(abs(a - b) > 1 for a, b in zip(cats, cats[1:])))


# ── Levels ────────────────────────────────────────────────────────────────────

def _window() -> tuple:
    """Start and end (epoch ms) of the running six hours: 0:00, 6:00, 12:00, 18:00 in Chicago."""
    now = datetime.fromtimestamp(now_ms() / 1000, BUSINESS_TZ)
    start = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
    return tuple(int(at.timestamp() * 1000) for at in (start, start + timedelta(hours=6)))


def _clears(username) -> dict:
    with Session() as s:
        return dict(s.query(CatClear.level, CatClear.at).filter_by(username=username).all())


def reached(username) -> dict:
    """The level this person is at, or when the next ones open, or nothing when all are cleared.
    Their place among the levels is how many they cleared, whichever puzzles those were."""
    clears = _clears(username)
    for number, level in enumerate(map(int, START), 1):
        if level not in clears:
            return {'level': level, 'regions': PUZZLES[level], 'number': number, 'of': len(START)}
    counted = [at for n, at in clears.items() if n > COUNTS_ABOVE]
    if len(counted) >= len(LEVELS):
        return {}
    since, until = _window()
    if sum(at >= since for at in counted) >= LIMIT:
        return {'limit': LIMIT, 'opens_at': until}
    level = FIRST + len(counted)
    return {'level': level, 'regions': PUZZLES[level], 'number': len(counted) + 1}


def clear_level(username, level: int, cats) -> bool:
    """Only the level they are at. One they already have is fine too: the answer may have got lost."""
    if COUNTS_ABOVE < level < FIRST:
        return True                          # from a page opened before its puzzle was replaced: nothing to write, it moves on
    if level not in PUZZLES or not solved(PUZZLES[level], cats):
        return False
    if level not in _clears(username) and reached(username).get('level') != level:
        return False
    with Session() as s:
        s.execute(insert(CatClear).values(username=username, level=level, at=now_ms()).on_conflict_do_nothing())
        s.commit()
    return True


# ── Daily ─────────────────────────────────────────────────────────────────────

def _daily_view(row) -> dict:
    return {'day': row.day, 'regions': daily_puzzle(row.day), 'ms': row.ms, 'elapsed': now_ms() - row.started_at}


def daily(username) -> dict:
    """Today's puzzle as this person left it, or nothing when they have not opened it."""
    with Session() as s:
        row = s.get(CatDaily, (today_key(), username))
        return _daily_view(row) if row else {}


def open_daily(username) -> dict:
    """Today's puzzle. The first opening starts the clock; later ones find it running."""
    day = today_key()
    with Session() as s:
        s.execute(insert(CatDaily).values(day=day, username=username, started_at=now_ms()).on_conflict_do_nothing())
        s.commit()
        return _daily_view(s.get(CatDaily, (day, username)))


def clear_daily(username, day, cats):
    """The result, or None when the answer is wrong or that day was never opened."""
    now = now_ms()
    with Session() as s:
        row = s.get(CatDaily, (str(day), username))
        if not row or not solved(daily_puzzle(row.day), cats):
            return None
        s.query(CatDaily).filter_by(day=row.day, username=username, ms=None).update({'ms': now - row.started_at})
        s.commit()
        return _daily_view(row)


# ── Leaderboards ──────────────────────────────────────────────────────────────

def _board(username, query) -> dict:
    with Session() as s:
        rows = [{**row._mapping, 'place': n} for n, row in enumerate(query(s).filter(User.is_active.is_(True)), 1)]
    return {'rows': rows[:LEADERS], 'me': next((r for r in rows if r['username'] == username), None)}


_WHO = (User.username, User.display_name, User.avatar_url)


def daily_board(username) -> dict:
    """Everyone who cleared today's puzzle, fastest first."""
    return _board(username, lambda s: s.query(*_WHO, CatDaily.ms)
                  .join(CatDaily, CatDaily.username == User.username)
                  .filter(CatDaily.day == today_key(), CatDaily.ms.isnot(None))
                  .order_by(CatDaily.ms, CatDaily.started_at))


def levels_board(username) -> dict:
    """Most levels cleared; of two equals, who got there first."""
    count = func.count(CatClear.level).label('cleared')
    return _board(username, lambda s: s.query(*_WHO, count)
                  .join(CatClear, CatClear.username == User.username)
                  .filter(CatClear.level > COUNTS_ABOVE)
                  .group_by(User.username).order_by(count.desc(), func.max(CatClear.at)))
