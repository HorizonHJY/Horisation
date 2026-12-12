"""
poll_db.py
Home feature voting. Three tables:

  polls         — one row per poll. `status` is 'active' or 'closed'; at most
                  one row is active at a time (the application refuses a
                  second one, and a partial unique index on SQLite backs it).
  poll_options  — the three fixed options plus every custom "Other" option a
                  member submitted. `is_custom` + `created_by` mark the latter;
                  a guarded unique index keeps one custom option per person
                  per poll.
  poll_votes    — one row per (poll, username). UNIQUE on the pair is the
                  whole "one vote, no changes" story: the second insert hits
                  the constraint and nothing changes.

Rules the code keeps, by decision (Horizon, 2026-12-09):
  - signed-in members only; the horizon role creates / closes / deletes.
  - exactly three fixed options at creation; no editing once published.
  - a custom submission (1–80 chars) is the submitter's vote and becomes an
    option everyone else can pick.
  - counts are hidden until the viewer has voted; horizon always sees them.
  - a closed poll keeps its results and takes no more votes.

Added 2026-12-12 (Horizon):
  - every poll has a deadline, `ends_at`. Horizon picks the duration when
    creating it (`duration_hours`, 1–720, default 168 = one week). Once the
    deadline passes the poll is closed on the next read or vote — no
    scheduler; `closed_at` is set to the deadline, not to the read time.
  - the poll that was live when the column arrived got one week from the
    migration.
  - voting is anonymous: who voted for what never leaves this module, not
    even to horizon. `poll_votes.username` exists only to keep one vote each.

Everything lives in the shared market.db file like the other modules.
"""
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import (Boolean, Column, DateTime, ForeignKey, Index, Integer,
                        String, UniqueConstraint, create_engine, event, func,
                        text)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import declarative_base, sessionmaker


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH  = os.path.join(BASE_DIR, '_data', 'market.db')

engine = create_engine(f'sqlite:///{DB_PATH}', echo=False, connect_args={'check_same_thread': False})
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()

STATUS_ACTIVE = 'active'
STATUS_CLOSED = 'closed'

FIXED_OPTION_COUNT = 3
QUESTION_MAX       = 200
FIXED_OPTION_MAX   = 120
CUSTOM_OPTION_MAX  = 80

DURATION_MIN_HOURS     = 1
DURATION_MAX_HOURS     = 720          # 30 days
DURATION_DEFAULT_HOURS = 168          # one week


class Poll(Base):
    __tablename__ = 'polls'

    id         = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    question   = Column(String(QUESTION_MAX), nullable=False)
    status     = Column(String(16), nullable=False, default=STATUS_ACTIVE, index=True)
    created_by = Column(String(64), nullable=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    closed_at  = Column(DateTime, nullable=True)
    ends_at    = Column(DateTime, nullable=True)


class PollOption(Base):
    __tablename__ = 'poll_options'

    id         = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    poll_id    = Column(String(36), ForeignKey('polls.id', ondelete='CASCADE'), nullable=False, index=True)
    text       = Column(String(FIXED_OPTION_MAX), nullable=False)
    is_custom  = Column(Boolean, nullable=False, default=False)
    created_by = Column(String(64), nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    sort_order = Column(Integer, nullable=False, default=0)


class PollVote(Base):
    __tablename__ = 'poll_votes'
    __table_args__ = (UniqueConstraint('poll_id', 'username', name='uq_poll_vote_user'),)

    id         = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    poll_id    = Column(String(36), ForeignKey('polls.id', ondelete='CASCADE'), nullable=False, index=True)
    option_id  = Column(String(36), ForeignKey('poll_options.id', ondelete='CASCADE'), nullable=False, index=True)
    username   = Column(String(64), nullable=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow)


# Guarded (partial) unique indexes. SQLite supports `WHERE` on an index, so
# these back the two application rules without rejecting the rows that are
# allowed to repeat (fixed options have created_by NULL; closed polls may
# pile up).
Index('uq_poll_custom_per_user', PollOption.poll_id, PollOption.created_by,
      unique=True, sqlite_where=text('is_custom = 1'))
Index('uq_poll_single_active', Poll.status,
      unique=True, sqlite_where=text("status = 'active'"))


def init_poll_db() -> None:
    Base.metadata.create_all(engine)
    _migrate_ends_at()


def _migrate_ends_at() -> None:
    """Additive: add `polls.ends_at` and give a live poll without one a
    week from now. Idempotent — a second run finds the column and no NULLs."""
    with engine.begin() as conn:
        cols = {r[1] for r in conn.execute(text('PRAGMA table_info(polls)'))}
        if 'ends_at' not in cols:
            conn.execute(text('ALTER TABLE polls ADD COLUMN ends_at DATETIME'))
        conn.execute(
            text("UPDATE polls SET ends_at = :t WHERE status = 'active' AND ends_at IS NULL"),
            {'t': _utcnow() + timedelta(hours=DURATION_DEFAULT_HOURS)})


def _expire_due(s) -> None:
    """Close every active poll whose deadline has passed. Called at the top
    of each read and write, so the deadline holds without a scheduler."""
    now = _utcnow()
    rows = (s.query(Poll)
             .filter(Poll.status == STATUS_ACTIVE, Poll.ends_at.isnot(None), Poll.ends_at <= now)
             .all())
    for p in rows:
        p.status = STATUS_CLOSED
        p.closed_at = p.ends_at
    if rows:
        s.commit()


def _clean_duration(value) -> int:
    if value is None:
        return DURATION_DEFAULT_HOURS
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise PollError('DURATION_INVALID', 'Duration must be a whole number of hours.')
    hours = int(value)
    if not DURATION_MIN_HOURS <= hours <= DURATION_MAX_HOURS:
        raise PollError('DURATION_INVALID',
                        f'Duration must be {DURATION_MIN_HOURS}–{DURATION_MAX_HOURS} hours.')
    return hours


class PollError(Exception):
    """A rule violation the API turns into a 4xx with a stable code."""
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


# ── Serialisation ────────────────────────────────────────────────────────────

def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() + 'Z' if dt else None


def _serialize(s, poll: Poll, viewer: Optional[str], *, show_counts: bool) -> dict:
    options = (s.query(PollOption)
                .filter(PollOption.poll_id == poll.id)
                .order_by(PollOption.sort_order.asc(), PollOption.created_at.asc())
                .all())
    counts = {}
    total = 0
    if show_counts:
        counts = dict(s.query(PollVote.option_id, func.count(PollVote.id))
                       .filter(PollVote.poll_id == poll.id)
                       .group_by(PollVote.option_id)
                       .all())
        total = sum(counts.values())
    my_vote = None
    my_custom = False
    if viewer:
        row = (s.query(PollVote)
                .filter(PollVote.poll_id == poll.id, PollVote.username == viewer)
                .one_or_none())
        my_vote = row.option_id if row else None
        my_custom = any(o.is_custom and o.created_by == viewer for o in options)

    def opt(o: PollOption) -> dict:
        d = {
            'id': o.id,
            'text': o.text,
            'is_custom': bool(o.is_custom),
            'is_mine': bool(o.is_custom and viewer and o.created_by == viewer),
        }
        if show_counts:
            d['votes'] = int(counts.get(o.id, 0))
        return d

    remaining = None
    if poll.status == STATUS_ACTIVE and poll.ends_at:
        remaining = max(0, int((poll.ends_at - _utcnow()).total_seconds()))
    return {
        'id': poll.id,
        'question': poll.question,
        'status': poll.status,
        'anonymous': True,
        'created_at': _iso(poll.created_at),
        'closed_at': _iso(poll.closed_at),
        'ends_at': _iso(poll.ends_at),
        # Seconds left by the server's clock; the countdown runs from this,
        # so a phone with a wrong clock still shows the right time.
        'remaining_seconds': remaining,
        'options': [opt(o) for o in options],
        'total_votes': int(total) if show_counts else 0,
        'my_vote': my_vote,
        'my_custom_submitted': my_custom,
        'counts_visible': bool(show_counts),
    }


def _poll_view(s, poll: Poll, viewer: Optional[str], is_admin: bool) -> dict:
    voted = False
    if viewer:
        voted = s.query(PollVote.id).filter(
            PollVote.poll_id == poll.id, PollVote.username == viewer).first() is not None
    return _serialize(s, poll, viewer, show_counts=bool(is_admin or voted))


# ── Reads ────────────────────────────────────────────────────────────────────

def get_current(viewer: str, is_admin: bool = False) -> Optional[dict]:
    """The active poll as the viewer should see it, or None."""
    with Session() as s:
        _expire_due(s)
        poll = s.query(Poll).filter(Poll.status == STATUS_ACTIVE).order_by(Poll.created_at.desc()).first()
        if not poll:
            return None
        return _poll_view(s, poll, viewer, is_admin)


def get_poll(poll_id: str, viewer: str, is_admin: bool = False) -> Optional[dict]:
    with Session() as s:
        _expire_due(s)
        poll = s.get(Poll, poll_id)
        if not poll:
            return None
        return _poll_view(s, poll, viewer, is_admin)


def list_polls(viewer: str, limit: int = 100) -> list[dict]:
    """Admin listing: every poll, active first, newest first, counts always on."""
    limit = max(1, min(int(limit or 100), 500))
    with Session() as s:
        _expire_due(s)
        rows = (s.query(Poll)
                 .order_by((Poll.status == STATUS_ACTIVE).desc(), Poll.created_at.desc())
                 .limit(limit)
                 .all())
        return [_serialize(s, p, viewer, show_counts=True) for p in rows]


# ── Writes ───────────────────────────────────────────────────────────────────

def _clean_text(value, max_len: int, *, code: str) -> str:
    text_ = (value if isinstance(value, str) else '').strip()
    if not text_:
        raise PollError(f'{code}_REQUIRED', 'Text is required.')
    if len(text_) > max_len:
        raise PollError(f'{code}_TOO_LONG', f'Text must be at most {max_len} characters.')
    return text_


def create_poll(question: str, options, created_by: str, duration_hours=None) -> dict:
    """Create the one active poll with exactly three fixed options, open for
    `duration_hours` (default one week)."""
    q = _clean_text(question, QUESTION_MAX, code='QUESTION')
    hours = _clean_duration(duration_hours)
    if not isinstance(options, (list, tuple)) or len(options) != FIXED_OPTION_COUNT:
        raise PollError('OPTIONS_COUNT', f'Exactly {FIXED_OPTION_COUNT} options are required.')
    cleaned = [_clean_text(o, FIXED_OPTION_MAX, code='OPTION') for o in options]
    if len({c.casefold() for c in cleaned}) != FIXED_OPTION_COUNT:
        raise PollError('OPTIONS_DUPLICATE', 'Options must be different from each other.')

    with Session() as s:
        _expire_due(s)
        if s.query(Poll.id).filter(Poll.status == STATUS_ACTIVE).first():
            raise PollError('POLL_ALREADY_ACTIVE', 'Close the active poll before creating another.', 409)
        now = _utcnow()
        poll = Poll(question=q, status=STATUS_ACTIVE, created_by=created_by,
                    created_at=now, ends_at=now + timedelta(hours=hours))
        s.add(poll)
        s.flush()
        for i, txt in enumerate(cleaned):
            s.add(PollOption(poll_id=poll.id, text=txt, is_custom=False, created_by=None, sort_order=i))
        try:
            s.commit()
        except IntegrityError:
            s.rollback()
            raise PollError('POLL_ALREADY_ACTIVE', 'Close the active poll before creating another.', 409)
        return _serialize(s, poll, created_by, show_counts=True)


def close_poll(poll_id: str, viewer: str) -> dict:
    with Session() as s:
        _expire_due(s)
        poll = s.get(Poll, poll_id)
        if not poll:
            raise PollError('POLL_NOT_FOUND', 'Poll not found.', 404)
        if poll.status != STATUS_ACTIVE:
            raise PollError('POLL_NOT_ACTIVE', 'This poll is already closed.', 409)
        poll.status = STATUS_CLOSED
        poll.closed_at = _utcnow()
        s.commit()
        return _serialize(s, poll, viewer, show_counts=True)


def delete_poll(poll_id: str) -> bool:
    """Remove the poll with its options and votes. Explicit deletes rather
    than relying on SQLite foreign-key cascades, which are off by default."""
    with Session() as s:
        poll = s.get(Poll, poll_id)
        if not poll:
            return False
        s.query(PollVote).filter(PollVote.poll_id == poll_id).delete(synchronize_session=False)
        s.query(PollOption).filter(PollOption.poll_id == poll_id).delete(synchronize_session=False)
        s.delete(poll)
        s.commit()
        return True


def vote(poll_id: str, username: str, *, option_id: Optional[str] = None,
         custom_text: Optional[str] = None, is_admin: bool = False) -> dict:
    """Cast the one vote. Either `option_id` (an existing option) or
    `custom_text` (a new "Other" option that is also this person's vote).
    Everything is checked inside one transaction; the UNIQUE constraints are
    the last line of defence against a concurrent double-submit."""
    if (option_id is None) == (custom_text is None):
        raise PollError('VOTE_CHOICE_REQUIRED', 'Choose an option or write your own.')

    with Session() as s:
        _expire_due(s)
        poll = s.get(Poll, poll_id)
        if not poll:
            raise PollError('POLL_NOT_FOUND', 'Poll not found.', 404)
        if poll.status != STATUS_ACTIVE:
            raise PollError('POLL_CLOSED', 'This poll is closed.', 409)
        already = s.query(PollVote.id).filter(
            PollVote.poll_id == poll_id, PollVote.username == username).first()
        if already:
            raise PollError('ALREADY_VOTED', 'You have already voted in this poll.', 409)

        if custom_text is not None:
            txt = _clean_text(custom_text, CUSTOM_OPTION_MAX, code='CUSTOM')
            dup_mine = s.query(PollOption.id).filter(
                PollOption.poll_id == poll_id, PollOption.is_custom.is_(True),
                PollOption.created_by == username).first()
            if dup_mine:
                raise PollError('CUSTOM_ALREADY_SUBMITTED', 'You already submitted an option.', 409)
            same_text = s.query(PollOption.id).filter(
                PollOption.poll_id == poll_id, func.lower(PollOption.text) == txt.lower()).first()
            if same_text:
                raise PollError('CUSTOM_DUPLICATE_TEXT', 'That option already exists; pick it instead.', 409)
            next_order = (s.query(func.coalesce(func.max(PollOption.sort_order), -1))
                           .filter(PollOption.poll_id == poll_id).scalar() or 0) + 1
            option = PollOption(poll_id=poll_id, text=txt, is_custom=True,
                                created_by=username, sort_order=next_order)
            s.add(option)
            s.flush()
            option_id = option.id
        else:
            option = s.get(PollOption, str(option_id))
            if not option or option.poll_id != poll_id:
                raise PollError('OPTION_NOT_FOUND', 'That option does not belong to this poll.', 404)

        s.add(PollVote(poll_id=poll_id, option_id=option_id, username=username))
        try:
            s.commit()
        except IntegrityError:
            s.rollback()
            raise PollError('ALREADY_VOTED', 'You have already voted in this poll.', 409)
        return _serialize(s, poll, username, show_counts=True)
