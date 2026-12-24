"""mbti_db.py — MBTI test results.

One row per completed test. A user may re-take; the latest row (by taken_at)
is their "current" result. Earlier rows stay for the history view.

Visibility is per-row because someone may re-take under a new mood and want
only the latest to be public, with history private.

Two generations of rows share the table. `scoring` tells them apart; never
guess from the numbers:
  - NULL         two-choice test. counts_json holds votes; no A/T was measured,
                 so `identity` stays NULL and nothing ever fills it in.
  - 'likert-v1'  five-point test. counts_json holds percentages (each pair adds
                 up to 100) plus an "identity" pair {"A": 35, "T": 65}.
`type` is always the four letters: it is the key for type cards, images and
badge colours. The suffix lives in `identity`; `label` joins the two.
"""

import json
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Column, DateTime, String, Text, Integer, Index, create_engine, event, text
from sqlalchemy.orm import sessionmaker, declarative_base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


DB_PATH = '_data/market.db'

engine = create_engine(f'sqlite:///{DB_PATH}', echo=False,
                       connect_args={'check_same_thread': False})
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()


class MBTIResult(Base):
    __tablename__ = 'mbti_results'

    id          = Column(String(36),  primary_key=True)
    username    = Column(String(100), nullable=False, index=True)
    type_       = Column('type', String(4), nullable=False)
    counts_json = Column(Text, nullable=False)   # see the module docstring
    mode        = Column(String(10), nullable=False)   # 'short' | 'full'
    visibility  = Column(String(10), nullable=False, default='friends')  # private | friends | public
    taken_at    = Column(DateTime, nullable=False, default=_utcnow, index=True)
    identity    = Column(String(1),   nullable=True)   # 'A' | 'T'; NULL on two-choice rows
    scoring     = Column(String(20),  nullable=True)   # question bank version; NULL = two-choice

    __table_args__ = (Index('idx_mbti_user_taken', 'username', 'taken_at'),)

    def to_dict(self) -> dict:
        counts = json.loads(self.counts_json)
        identity_counts = counts.pop('identity', None) if self.scoring else None
        return {
            'id':         self.id,
            'username':   self.username,
            'type':       self.type_,
            'identity':   self.identity,
            'label':      f'{self.type_}-{self.identity}' if self.identity else self.type_,
            'scoring':    self.scoring,
            'counts':     counts,
            'identity_counts': identity_counts,
            'mode':       self.mode,
            'visibility': self.visibility,
            'taken_at':   self.taken_at.isoformat() if self.taken_at else None,
        }


def init_mbti_db() -> None:
    Base.metadata.create_all(engine)
    # create_all does not add columns to a table that already exists. Both
    # columns are nullable with no default, so existing rows read as NULL.
    with engine.begin() as c:
        cols = {row[1] for row in c.execute(text('PRAGMA table_info(mbti_results)'))}
        for col in ('identity VARCHAR(1)', 'scoring VARCHAR(20)'):
            if col.split()[0] not in cols:
                c.execute(text(f'ALTER TABLE mbti_results ADD COLUMN {col}'))


def record(username: str, type_: str, counts: dict, mode: str,
           visibility: str = 'friends', identity: Optional[str] = None,
           identity_counts: Optional[dict] = None, scoring: Optional[str] = None) -> dict:
    stored = {**counts, 'identity': identity_counts} if identity_counts else counts
    row = MBTIResult(
        id=uuid.uuid4().hex, username=username, type_=type_,
        counts_json=json.dumps(stored), mode=mode, visibility=visibility,
        identity=identity, scoring=scoring,
    )
    with Session() as s:
        s.add(row); s.commit(); s.refresh(row)
        return row.to_dict()


def latest(username: str) -> Optional[dict]:
    """Caller's most recent result (private included — this is their own)."""
    with Session() as s:
        row = (s.query(MBTIResult)
                 .filter_by(username=username)
                 .order_by(MBTIResult.taken_at.desc())
                 .first())
        return row.to_dict() if row else None


def latest_visible(username: str, viewer: Optional[str], is_friend: bool) -> Optional[dict]:
    """Someone else looking at `username`'s result — honour visibility.
    `viewer` may be None (guest). public → everyone; friends → viewer must be
    a friend or the owner; private → owner only."""
    with Session() as s:
        row = (s.query(MBTIResult)
                 .filter_by(username=username)
                 .order_by(MBTIResult.taken_at.desc())
                 .first())
        if row is None:
            return None
        v = row.visibility
        if v == 'public':                           return row.to_dict()
        if v == 'friends' and (viewer == username or is_friend): return row.to_dict()
        if v == 'private' and viewer == username:   return row.to_dict()
        return None


def history(username: str, limit: int = 20) -> list[dict]:
    with Session() as s:
        rows = (s.query(MBTIResult)
                 .filter_by(username=username)
                 .order_by(MBTIResult.taken_at.desc())
                 .limit(limit).all())
        return [r.to_dict() for r in rows]


def set_latest_visibility(username: str, visibility: str) -> bool:
    """Change visibility on the user's latest row."""
    if visibility not in ('private', 'friends', 'public'):
        return False
    with Session() as s:
        row = (s.query(MBTIResult)
                 .filter_by(username=username)
                 .order_by(MBTIResult.taken_at.desc())
                 .first())
        if row is None:
            return False
        row.visibility = visibility
        s.commit(); return True


def wipe(username: str) -> int:
    """Delete every result for the caller — resets as if never tested."""
    with Session() as s:
        n = s.query(MBTIResult).filter_by(username=username).delete()
        s.commit(); return n
