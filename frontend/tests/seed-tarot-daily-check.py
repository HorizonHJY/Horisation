"""Seed for the tarot daily follow-up browser check.

Creates `tarotdaily` / `tarot-pass` (role horizon, so zh is available) and
seeds today's daily card plus two historical follow-ups so the chat shows
the empty-state starters, the loaded turns, and the counter.

Run with the same interpreter as Flask (python3.11 locally):
    LOCAL_DEV=1 python3.11 frontend/tests/seed-tarot-daily-check.py
"""
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Backend.Controller import market_db as mdb      # noqa: E402
from Backend.Controller import tarot_db as tdb       # noqa: E402

mdb.init_db()
tdb.Base.metadata.create_all(tdb.engine)

if not mdb.db_get_user('tarotdaily'):
    mdb.db_create_user('tarotdaily', 'tarot-pass', 'horizon',
                       email='tarotdaily@example.test', display_name='Tarot Daily')
else:
    mdb.db_update_user('tarotdaily', role='horizon')

today = datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d')

# Wipe prior rows for this user so the seed is idempotent.
with tdb.Session() as s:
    s.query(tdb.TarotDaily).filter(tdb.TarotDaily.username == 'tarotdaily').delete(synchronize_session=False)
    s.query(tdb.TarotDailyFollowup).filter(tdb.TarotDailyFollowup.username == 'tarotdaily').delete(synchronize_session=False)
    s.commit()

tdb.set_daily('tarotdaily', today,
              card_id='star',
              card_name='The Star',
              upright=True,
              text_='今天让自己慢下来，相信方向会清晰。星牌提醒你：平静里有答案。',
              source='fallback')

# One answered follow-up so the chat renders with history.
fu = tdb.ask_daily('tarotdaily', today, '这张牌今天在提醒我什么？')
tdb.answer_daily(fu.id,
                 text_='星牌今天让你把节奏放慢一点。等心静下来再决定一件小事，不必追求马上的答案；一个诚实的小动作，比完美的计划更贴近方向。',
                 model='seed', prompt_version='tarot-daily-ask-v1')

print('seeded tarotdaily with daily card', today)
