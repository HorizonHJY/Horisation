"""
tarot_db.py
The `tarot_readings` table: every spread that was drawn, and — if the reader
asked — the question, the model's answer, and how well they said it fit.

This is business data and stays with the app; `ai_usage` (the AI layer's
accounting) is a different table with a different owner. Kept apart on
purpose: this one grows into history, sharing, and one day a training set.

One row per /draw, whether or not a reading is ever requested. /draw stores
the whole shuffled deck in `deck_order_json` and an empty spread; each /pick
turns over the card at the seat the reader touched and appends it. The rows that
never get one are data too — how many people drew and did not ask.
"""

import json
import secrets
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text, UniqueConstraint, create_engine, event, Index, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import sessionmaker, declarative_base


# Naive UTC, like every other DateTime column in market.db — but without the
# deprecated utcnow().
def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


DB_PATH = '_data/market.db'   # reuse the shared SQLite file

engine = create_engine(f'sqlite:///{DB_PATH}', echo=False, connect_args={'check_same_thread': False})
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()


class TarotReading(Base):
    __tablename__ = 'tarot_readings'
    id             = Column(String(36), primary_key=True)
    username       = Column(String(64), nullable=False)
    spread_json    = Column(Text, nullable=False)        # [{position, card, seat}], grows to 3 as picked
    deck_order_json = Column(Text, nullable=True)        # card ids by seat, as shuffled; never sent out
    question       = Column(Text, nullable=True)
    reading_raw    = Column(Text, nullable=True)         # the model's reply, untouched
    reading_json   = Column(Text, nullable=True)         # parsed; NULL if it broke the schema
    model          = Column(String(80), nullable=True)
    prompt_version = Column(String(40), nullable=True)
    rating         = Column(Integer, nullable=True)      # 1–5
    rating_note    = Column(Text, nullable=True)
    rated_at       = Column(DateTime, nullable=True)
    created_at     = Column(DateTime, default=_utcnow)   # drawn
    read_at        = Column(DateTime, nullable=True)             # interpreted

    __table_args__ = (Index('idx_tarot_user_day', 'username', 'created_at'),)

    def to_dict(self, *, include_spread=True) -> dict:
        d = {
            'id': self.id,
            'question': self.question,
            'reading': json.loads(self.reading_json) if self.reading_json else None,
            'reading_text': self.reading_raw if self.reading_raw and not self.reading_json else None,
            'model': self.model,
            'prompt_version': self.prompt_version,
            'rating': self.rating,
            'rating_note': self.rating_note,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'read_at': self.read_at.isoformat() if self.read_at else None,
        }
        if include_spread:
            d['spread'] = json.loads(self.spread_json)
        return d


def init_tarot_db() -> None:
    # Production starts four workers at once; the ones that lose the race to
    # create a new table find it there and must still boot.
    for table in Base.metadata.sorted_tables:
        try:
            table.create(engine, checkfirst=True)
        except OperationalError as exc:
            if 'already exists' not in str(exc):
                raise
    # create_all does not add columns to a table that already exists.
    with engine.begin() as c:
        cols = {row[1] for row in c.execute(text('PRAGMA table_info(tarot_readings)'))}
        if 'deck_order_json' not in cols:
            c.execute(text('ALTER TABLE tarot_readings ADD COLUMN deck_order_json TEXT'))
        daily_cols = {row[1] for row in c.execute(text('PRAGMA table_info(tarot_daily)'))}
        if 'revealed_at' not in daily_cols:
            c.execute(text('ALTER TABLE tarot_daily ADD COLUMN revealed_at DATETIME'))
        # The admin activity card groups by day; the existing (username, day)
        # index does not serve a day-only range scan.
        c.execute(text('CREATE INDEX IF NOT EXISTS idx_tarot_daily_day ON tarot_daily(day)'))


# ── Helpers ───────────────────────────────────────────────────────────────────

def create_reading(username: str, deck_order: list[str]) -> str:
    rid = uuid.uuid4().hex
    with Session() as s:
        s.add(TarotReading(id=rid, username=username, spread_json='[]',
                           deck_order_json=json.dumps(deck_order)))
        s.commit()
    return rid


def append_pick(rid: str, old_spread_json: str, spread: list) -> bool:
    """Write the grown spread only if nobody else wrote first — two picks
    racing on the same row must not both land in the same position."""
    with Session() as s:
        n = (s.query(TarotReading)
              .filter(TarotReading.id == rid, TarotReading.spread_json == old_spread_json)
              .update({'spread_json': json.dumps(spread, ensure_ascii=False)}))
        s.commit()
        return n == 1


def get_reading(rid: str, username: str) -> TarotReading | None:
    """Only the owner's. A wrong username is the same as a wrong id."""
    with Session() as s:
        r = s.get(TarotReading, rid)
        if r is None or r.username != username:
            return None
        s.expunge(r)
        return r


def save_interpretation(rid: str, *, question: str | None, raw: str, data: dict | None,
                        model: str, prompt_version: str) -> None:
    with Session() as s:
        r = s.get(TarotReading, rid)
        if r is None:
            return
        r.question = question
        r.reading_raw = raw
        r.reading_json = json.dumps(data, ensure_ascii=False) if data is not None else None
        r.model = model
        r.prompt_version = prompt_version
        r.read_at = _utcnow()
        s.commit()


def save_rating(rid: str, username: str, rating: int, note: str | None) -> bool:
    with Session() as s:
        r = s.get(TarotReading, rid)
        if r is None or r.username != username or r.read_at is None:
            return False
        r.rating = rating
        r.rating_note = note
        r.rated_at = _utcnow()
        s.commit()
        return True


def list_readings(username: str, *, limit: int = 20, before: str | None = None) -> list[dict]:
    """The owner's interpreted readings, newest first. Draws that were never
    read are skipped — there is nothing to look back at."""
    with Session() as s:
        q = (s.query(TarotReading)
              .filter(TarotReading.username == username, TarotReading.read_at.isnot(None)))
        if before:
            q = q.filter(TarotReading.read_at < datetime.fromisoformat(before))
        rows = q.order_by(TarotReading.read_at.desc()).limit(limit).all()
        return [r.to_dict() for r in rows]


# ── Follow-up questions ──────────────────────────────────────────────────────
# A reading is one thing; the questions after it are another. Same shape as
# bazi's: pending → answered or error, polled by id.

def _state(row) -> str:
    if row.status == 'pending':
        return 'pending'
    if row.status == 'error':
        return 'error'
    return 'done'


class TarotFollowup(Base):
    __tablename__ = 'tarot_followups'
    id             = Column(String(36), primary_key=True)
    reading_id     = Column(String(36), nullable=False)
    username       = Column(String(64), nullable=False)
    question       = Column(Text, nullable=False)
    status         = Column(String(16), nullable=True)
    started_at     = Column(DateTime, nullable=True)
    error_json     = Column(Text, nullable=True)
    answer         = Column(Text, nullable=True)
    model          = Column(String(80), nullable=True)
    prompt_version = Column(String(40), nullable=True)
    created_at     = Column(DateTime, default=_utcnow)
    answered_at    = Column(DateTime, nullable=True)

    __table_args__ = (Index('idx_tarot_fu_reading', 'reading_id', 'created_at'),)

    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'question': self.question,
            'answer': self.answer,
            'state': _state(self),
            'error': json.loads(self.error_json) if self.status == 'error' and self.error_json else None,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


def followups(rid: str) -> list[TarotFollowup]:
    with Session() as s:
        rows = (s.query(TarotFollowup).filter(TarotFollowup.reading_id == rid)
                 .order_by(TarotFollowup.created_at).all())
        for r in rows:
            s.expunge(r)
        return rows


def ask(rid: str, username: str, question: str) -> TarotFollowup:
    fid = uuid.uuid4().hex
    with Session() as s:
        f = TarotFollowup(id=fid, reading_id=rid, username=username, question=question,
                          status='pending', started_at=_utcnow())
        s.add(f)
        s.commit()
        s.refresh(f)
        s.expunge(f)
        return f


def ask_screened(rid: str, username: str, question: str, reply: str, *, kind: str) -> TarotFollowup:
    now = _utcnow()
    with Session() as s:
        f = TarotFollowup(id=uuid.uuid4().hex, reading_id=rid, username=username, question=question,
                          answer=reply, model=f'screen:{kind}', started_at=now, answered_at=now)
        s.add(f)
        s.commit()
        s.refresh(f)
        s.expunge(f)
        return f


def get_followup(fid: str, username: str) -> TarotFollowup | None:
    with Session() as s:
        f = s.get(TarotFollowup, fid)
        if f is None or f.username != username:
            return None
        s.expunge(f)
        return f


def answer(fid: str, *, text_: str, model: str, prompt_version: str) -> None:
    with Session() as s:
        f = s.get(TarotFollowup, fid)
        if f is None:
            return
        f.status = None
        f.answer = text_
        f.model = model
        f.prompt_version = prompt_version
        f.answered_at = _utcnow()
        s.commit()


def fail_followup(fid: str, error: dict) -> None:
    with Session() as s:
        f = s.get(TarotFollowup, fid)
        if f is None:
            return
        f.status = 'error'
        f.error_json = json.dumps(error, ensure_ascii=False)
        s.commit()


# ── Daily card (今日一签) ───────────────────────────────────────────────────
# One row per user per business day; the card itself is chosen deterministically
# in the controller, the short text comes from the AI (or a fallback).

class TarotDaily(Base):
    __tablename__ = 'tarot_daily'
    id         = Column(Integer, primary_key=True, autoincrement=True)
    username   = Column(String(64), nullable=False)
    day        = Column(String(10), nullable=False)      # YYYY-MM-DD, America/Chicago
    card_id    = Column(String(8),  nullable=False)
    card_name  = Column(String(64), nullable=False)
    upright    = Column(Boolean,    nullable=False, default=True)
    text       = Column(Text,       nullable=False)
    source     = Column(String(16), nullable=False, default='ai')  # ai | fallback
    created_at = Column(DateTime,   default=_utcnow)
    # When the reader turned the card face up. Kept here, not in the browser,
    # so a card turned over on the phone is already face up on the laptop and
    # the home-screen app (it used to live in localStorage, one per device).
    revealed_at = Column(DateTime,  nullable=True)

    __table_args__ = (
        UniqueConstraint('username', 'day', name='uq_tarot_daily_user_day'),
        Index('idx_tarot_daily_user_day', 'username', 'day'),
    )

    def to_dict(self) -> dict:
        return {
            'day': self.day,
            'card_id': self.card_id,
            'card_name': self.card_name,
            'upright': bool(self.upright),
            'text': self.text,
            'source': self.source,
            'revealed': self.revealed_at is not None,
        }


def get_daily(username: str, day: str) -> TarotDaily | None:
    with Session() as s:
        r = (s.query(TarotDaily)
              .filter(TarotDaily.username == username, TarotDaily.day == day)
              .first())
        if r is None:
            return None
        s.expunge(r)
        return r


def set_daily(username: str, day: str, *, card_id: str, card_name: str,
              upright: bool, text_: str, source: str) -> TarotDaily:
    """Insert the row for today. If another request raced us (unique index
    hits), return the row that landed first — same person, same day, same card."""
    with Session() as s:
        r = TarotDaily(username=username, day=day, card_id=card_id,
                       card_name=card_name, upright=bool(upright),
                       text=text_, source=source)
        s.add(r)
        try:
            s.commit()
        except IntegrityError:
            s.rollback()
            r = (s.query(TarotDaily)
                  .filter(TarotDaily.username == username, TarotDaily.day == day)
                  .first())
            s.expunge(r)
            return r
        s.refresh(r)
        s.expunge(r)
        return r


def reveal_daily(username: str, day: str) -> TarotDaily | None:
    """Mark today's card face up. Idempotent: the first reveal's time stays.
    None when the person has no card for that day yet."""
    with Session() as s:
        r = (s.query(TarotDaily)
              .filter(TarotDaily.username == username, TarotDaily.day == day)
              .first())
        if r is None:
            return None
        if r.revealed_at is None:
            r.revealed_at = _utcnow()
            s.commit()
            s.refresh(r)
        s.expunge(r)
        return r


# ── Upgraded card faces (牌组) ───────────────────────────────────────────────
# `tarot_faces` holds one row per face a person has, `tarot_spares` one row per
# extra copy, the only thing they can give away. `ref` says what a copy came
# from: 'first' (their first flip), the business day a streak reward fell on,
# or g<id>, the spare a friend gave them. One ref pays once across both tables;
# win_faces and give_spare hold SQLite's write lock while they check.

REPEAT_PERCENT = 30      # chance that a win is a card they already have


class TarotFace(Base):
    __tablename__ = 'tarot_faces'
    id         = Column(Integer, primary_key=True, autoincrement=True)
    username   = Column(String(64), nullable=False)
    card_id    = Column(String(8),  nullable=False)
    ref        = Column(String(10), nullable=False)      # 'first' | YYYY-MM-DD | g<spare id>
    in_use     = Column(Boolean,    nullable=False, default=True)   # False = shows the classic face
    created_at = Column(DateTime,   default=_utcnow)

    __table_args__ = (
        UniqueConstraint('username', 'card_id', name='uq_tarot_face_card'),
        UniqueConstraint('username', 'ref', name='uq_tarot_face_ref'),
    )


class TarotSpare(Base):
    __tablename__ = 'tarot_spares'
    id         = Column(Integer, primary_key=True, autoincrement=True)
    username   = Column(String(64), nullable=False)
    card_id    = Column(String(8),  nullable=False)
    ref        = Column(String(10), nullable=False)      # as in tarot_faces
    created_at = Column(DateTime,   default=_utcnow)
    given_to   = Column(String(64), nullable=True)       # NULL = still theirs to give
    given_at   = Column(DateTime,   nullable=True)

    __table_args__ = (UniqueConstraint('username', 'ref', name='uq_tarot_spare_ref'),)


@contextmanager
def _write():
    """One read-check-write at a time, across the workers."""
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        yield s
        s.commit()


def _rows(model, username: str) -> list:
    with Session() as s:
        rows = s.query(model).filter(model.username == username).order_by(model.id).all()
        s.expunge_all()
        return rows


def list_faces(username: str) -> list[TarotFace]:
    return _rows(TarotFace, username)


def list_spares(username: str) -> list[TarotSpare]:
    """Every spare they ever got, given away or not: a given one keeps its ref paid."""
    return _rows(TarotSpare, username)


def win_faces(username: str, refs: list[str], pool: tuple[str, ...]) -> list[str]:
    """One random card out of `pool` per ref: a new one, or REPEAT_PERCENT of
    the time a spare of one they have. The first is always new, and once they
    have them all every win is a spare. Returns the card ids won by this call;
    a ref already paid wins nothing."""
    won = []
    with _write() as s:
        rows = [r for m in (TarotFace, TarotSpare) for r in s.query(m).filter(m.username == username)]
        paid = {r.ref for r in rows}
        mine = {r.card_id for r in rows if isinstance(r, TarotFace)}
        for ref in refs:
            if ref in paid:
                continue
            have = [c for c in pool if c in mine]
            new = [c for c in pool if c not in mine]
            repeat = have and (not new or (ref != 'first' and secrets.randbelow(100) < REPEAT_PERCENT))
            card_id = secrets.choice(have if repeat else new)
            s.add((TarotSpare if repeat else TarotFace)(username=username, card_id=card_id, ref=ref))
            mine.add(card_id)
            won.append(card_id)
    return won


def give_spare(spare_id: int, giver: str, to: str) -> tuple[str | None, bool]:
    """Move a spare to `to`: their first copy of that card, or a spare of theirs.
    Returns (card id, given by this call). Asking again for the same friend
    changes nothing; (None, False) when it is not the giver's to give."""
    with _write() as s:
        spare = s.get(TarotSpare, spare_id)
        if spare is None or spare.username != giver or spare.given_to not in (None, to):
            return None, False
        if spare.given_to:
            return spare.card_id, False
        spare.given_to, spare.given_at = to, _utcnow()
        has = s.query(TarotFace).filter_by(username=to, card_id=spare.card_id).first()
        s.add((TarotSpare if has else TarotFace)(username=to, card_id=spare.card_id, ref=f'g{spare_id}'))
        return spare.card_id, True


def use_face(username: str, card_id: str, in_use: bool) -> bool:
    """Show the won face or the classic one. False when they have not won it."""
    with Session() as s:
        n = (s.query(TarotFace)
              .filter(TarotFace.username == username, TarotFace.card_id == card_id)
              .update({'in_use': in_use}))
        s.commit()
        return n == 1


def daily_stats(today: str, days: int = 7) -> dict:
    """Draws and reveals per business day for the admin activity card.

    `today` is a YYYY-MM-DD business-day key (the controller owns the
    timezone). Returns today's counts plus the last `days` days as a series
    (missing days are zero rows, so the chart has a bar per day) and the
    reveal rate over that window. Counts only; no usernames."""
    days = max(1, int(days))
    since = (date.fromisoformat(today) - timedelta(days=days - 1)).isoformat()
    with Session() as s:
        rows = s.execute(text(
            'SELECT day, COUNT(*) AS draws, '
            'SUM(CASE WHEN revealed_at IS NOT NULL THEN 1 ELSE 0 END) AS reveals '
            'FROM tarot_daily WHERE day >= :since AND day <= :today '
            'GROUP BY day ORDER BY day'
        ), {'since': since, 'today': today}).fetchall()
    by_day = {r[0]: (int(r[1]), int(r[2] or 0)) for r in rows}
    series = []
    d = date.fromisoformat(since)
    end = date.fromisoformat(today)
    while d <= end:
        draws, reveals = by_day.get(d.isoformat(), (0, 0))
        series.append({'day': d.isoformat(), 'draws': draws, 'reveals': reveals})
        d += timedelta(days=1)
    draws = sum(x['draws'] for x in series)
    reveals = sum(x['reveals'] for x in series)
    t_draws, t_reveals = by_day.get(today, (0, 0))
    return {
        'today': {'day': today, 'draws': t_draws, 'reveals': t_reveals},
        'window': {
            'days': days, 'since': since, 'draws': draws, 'reveals': reveals,
            'rate': (reveals / draws) if draws else None,
            'series': series,
        },
    }


# ── Daily card follow-up questions ───────────────────────────────────────────
# A daily card is one small thing; a question about it is another. One row per
# question, scoped to the business day so the per-day limit is a cheap COUNT.

class TarotDailyFollowup(Base):
    __tablename__ = 'tarot_daily_followups'
    id             = Column(String(36), primary_key=True)
    username       = Column(String(64), nullable=False)
    day            = Column(String(10), nullable=False)      # YYYY-MM-DD, America/Chicago
    question       = Column(Text, nullable=False)
    status         = Column(String(16), nullable=True)       # NULL | 'pending' | 'error'
    started_at     = Column(DateTime, nullable=True)
    error_json     = Column(Text, nullable=True)
    answer         = Column(Text, nullable=True)
    model          = Column(String(80), nullable=True)
    prompt_version = Column(String(40), nullable=True)
    created_at     = Column(DateTime, default=_utcnow)
    answered_at    = Column(DateTime, nullable=True)

    __table_args__ = (Index('idx_tarot_daily_fu_user_day', 'username', 'day', 'created_at'),)

    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'question': self.question,
            'answer': self.answer,
            'state': _state(self),
            'error': json.loads(self.error_json) if self.status == 'error' and self.error_json else None,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'day': self.day,
        }


def list_daily_followups(username: str, day: str) -> list[TarotDailyFollowup]:
    with Session() as s:
        rows = (s.query(TarotDailyFollowup)
                 .filter(TarotDailyFollowup.username == username, TarotDailyFollowup.day == day)
                 .order_by(TarotDailyFollowup.created_at).all())
        for r in rows:
            s.expunge(r)
        return rows


def count_daily_followups(username: str, day: str) -> int:
    with Session() as s:
        return (s.query(TarotDailyFollowup)
                 .filter(TarotDailyFollowup.username == username, TarotDailyFollowup.day == day)
                 .count())


def ask_daily(username: str, day: str, question: str) -> TarotDailyFollowup:
    fid = uuid.uuid4().hex
    with Session() as s:
        f = TarotDailyFollowup(id=fid, username=username, day=day, question=question,
                               status='pending', started_at=_utcnow())
        s.add(f)
        s.commit()
        s.refresh(f)
        s.expunge(f)
        return f


def ask_daily_screened(username: str, day: str, question: str, reply: str, *, kind: str) -> TarotDailyFollowup:
    """A question answered by the scope screen, not the model — recorded all
    the same so the data shows what people ask on the daily card."""
    now = _utcnow()
    with Session() as s:
        f = TarotDailyFollowup(id=uuid.uuid4().hex, username=username, day=day, question=question,
                               answer=reply, model=f'screen:{kind}', started_at=now, answered_at=now)
        s.add(f)
        s.commit()
        s.refresh(f)
        s.expunge(f)
        return f


def get_daily_followup(fid: str, username: str) -> TarotDailyFollowup | None:
    with Session() as s:
        f = s.get(TarotDailyFollowup, fid)
        if f is None or f.username != username:
            return None
        s.expunge(f)
        return f


def answer_daily(fid: str, *, text_: str, model: str, prompt_version: str) -> None:
    with Session() as s:
        f = s.get(TarotDailyFollowup, fid)
        if f is None:
            return
        f.status = None
        f.answer = text_
        f.model = model
        f.prompt_version = prompt_version
        f.answered_at = _utcnow()
        s.commit()


def fail_daily_followup(fid: str, error: dict) -> None:
    with Session() as s:
        f = s.get(TarotDailyFollowup, fid)
        if f is None:
            return
        f.status = 'error'
        f.error_json = json.dumps(error, ensure_ascii=False)
        s.commit()
