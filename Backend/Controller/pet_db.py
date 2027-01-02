"""
pet_db.py
电子猫 (the virtual cat). One cat at a time, nine breeds, three meters, three
chores a day, and a visitor's pat. Two tables:

  pets              — one row per owner. Name and breed can both change; it
                      stays the same cat. hunger / mood / bond are 0–100 and are stored as
                      of `last_decay_day`: the owner's every read first rolls the meters
                      forward by the days elapsed (DECAY per day each), so
                      there is no scheduler and a cat that nobody opened for a
                      month costs nothing until someone looks.
  pet_interactions  — one row per (owner, actor, kind, day). UNIQUE on all
                      four is the whole once-a-day story: feed / play / brush
                      by the owner, `touch` by a visitor. The second insert
                      hits the constraint and nothing is paid.

Rules the code keeps, by decision (PRODUCT.md 2026-11-11, 2026-12-30):
  - the cat never dies and never loses a stage. Neglect only lowers the
    meters; care brings them back. Only its owner can end it: abandon()
    deletes the cat and its interactions, and the next one starts at level 1.
  - stage is read off bond alone: 幼崽 < 40, 成年 ≥ 40. Because
    bond only decays to 0 and never below, and the stage is recomputed,
    a cat can in principle step back from 成年 to 幼崽 after a long absence;
    the floor rule below stops that: the highest stage reached is remembered
    and shown — the meter may drop, the title does not.
  - XP: each chore pays +2 through xp_db (`pet_care`, 3/day), a visitor's
    touch pays the visitor +1 (`pet_touch`, 3/day). Both ride the existing
    (username, kind, ref) idempotency, so a new cat on the same day can be
    cared for again but never pays the same chore twice.

Level (1–10) counts this cat's pet_interactions rows: every chore and every
pat is one point. It is computed, never stored, and only abandon() deletes
rows, so nothing else lowers it and a change of breed does not touch it.

Days are America/Chicago business days, the same clock as the daily card.
"""

from datetime import date, datetime, timezone
from typing import Optional

from sqlalchemy import (
    Column, DateTime, Integer, String, UniqueConstraint, and_, case, create_engine, event, func,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import declarative_base, sessionmaker

from Backend.Controller import market_db, moderation_db
from Backend.Service.ai.service import today_key


# ── The fixed tables ─────────────────────────────────────────────────────────
# The breeds a member can choose; names live in the dictionaries (pet.breed.<slug>)
# and drawings in cat3d.js :: LOOKS. A cat of a breed taken off this list keeps its row
# as it was until its owner picks another.
BREEDS = ('blue', 'tuxedo', 'calico', 'golden', 'black', 'siamese', 'mainecoon', 'tabby', 'ragdoll')

MAX_NAME_CHARS = 12

# action -> (meter, gain). One of each per day.
CARE = {
    'feed':  ('hunger', 30),
    'play':  ('mood',   25),
    'brush': ('bond',   12),
}
TOUCH_BOND = 1            # a visitor's pat, to the cat
# Per calendar day of absence. Hunger goes first, the bond last.
DECAY = {'hunger': 12, 'mood': 10, 'bond': 8}
START = {'hunger': 70, 'mood': 70, 'bond': 20}

# (stage slug, 中文, English, min bond)
STAGES = [
    ('kitten', '幼崽', 'Kitten', 0),
    ('adult',  '成年', 'Grown',  40),
]
MAX_LEVEL = 10

STAGE_INDEX = {s[0]: i for i, s in enumerate(STAGES)}

# XP rule names, see xp_db.RULES
XP_CARE  = 'pet_care'
XP_TOUCH = 'pet_touch'


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


DB_PATH = '_data/market.db'   # the shared SQLite file

engine = create_engine(f'sqlite:///{DB_PATH}', echo=False, connect_args={'check_same_thread': False})
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()


class Pet(Base):
    __tablename__ = 'pets'
    username       = Column(String(100), primary_key=True)
    breed          = Column(String(16),  nullable=False)
    name           = Column(String(40),  nullable=False)
    hunger         = Column(Integer,     nullable=False, default=START['hunger'])
    mood           = Column(Integer,     nullable=False, default=START['mood'])
    bond           = Column(Integer,     nullable=False, default=START['bond'])
    # Highest stage index ever reached; the title never goes back down.
    stage_max      = Column(Integer,     nullable=False, default=0)
    last_decay_day = Column(String(10),  nullable=False)   # YYYY-MM-DD, Chicago
    created_at     = Column(DateTime,    nullable=False, default=_utcnow)
    updated_at     = Column(DateTime,    nullable=False, default=_utcnow, onupdate=_utcnow)


class PetInteraction(Base):
    __tablename__ = 'pet_interactions'
    id         = Column(Integer, primary_key=True, autoincrement=True)
    owner      = Column(String(100), nullable=False, index=True)
    actor      = Column(String(100), nullable=False, index=True)
    kind       = Column(String(16),  nullable=False)   # feed | play | brush | touch
    day        = Column(String(10),  nullable=False)
    created_at = Column(DateTime,    nullable=False, default=_utcnow)

    __table_args__ = (
        UniqueConstraint('owner', 'actor', 'kind', 'day', name='uq_pet_interaction'),
    )


def init_pet_db():
    """Create the two tables if missing. Additive only; nothing else is touched."""
    Base.metadata.create_all(engine)


# ── Pure helpers ─────────────────────────────────────────────────────────────

def _clamp(v) -> int:
    return max(0, min(100, int(v)))


def stage_for(bond: int) -> str:
    cur = STAGES[0][0]
    for slug, _zh, _en, floor in STAGES:
        if bond >= floor:
            cur = slug
    return cur


def level_for(points: int) -> tuple[int, Optional[int]]:
    """(level, points still missing for the next one — None at the top).
    Level L starts at 3·L·(L−1) points: 6, 18, 36, 60 … 270."""
    level = 1
    while level < MAX_LEVEL and points >= 3 * level * (level + 1):
        level += 1
    return level, None if level == MAX_LEVEL else 3 * level * (level + 1) - points


def _stage_dict(idx: int) -> dict:
    slug, zh, en, floor = STAGES[idx]
    return {'stage': slug, 'stage_zh': zh, 'stage_en': en}


def _days_between(a: str, b: str) -> int:
    try:
        return max(0, (date.fromisoformat(b) - date.fromisoformat(a)).days)
    except ValueError:
        return 0


def apply_decay(meters: dict, days: int) -> dict:
    """Pure: roll three meters forward by `days` of absence."""
    if days <= 0:
        return dict(meters)
    return {k: _clamp(meters[k] - DECAY[k] * days) for k in DECAY}


def clean_name(name) -> Optional[str]:
    name = ' '.join(str(name or '').split())
    if not name or len(name) > MAX_NAME_CHARS:
        return None
    return name


# ── Reads ────────────────────────────────────────────────────────────────────

def _settle(s, row: Pet, day: str) -> None:
    """Roll the row forward to `day`. Writes only when a day has passed."""
    days = _days_between(row.last_decay_day, day)
    if days <= 0:
        return
    m = apply_decay({'hunger': row.hunger, 'mood': row.mood, 'bond': row.bond}, days)
    row.hunger, row.mood, row.bond = m['hunger'], m['mood'], m['bond']
    row.last_decay_day = day
    s.commit()


def _row_dict(row: Pet, points: int) -> dict:
    # Rows written when there was a third stage hold a 2: that cat is an adult.
    stage_idx = min(max(int(row.stage_max or 0), STAGE_INDEX[stage_for(row.bond)]), len(STAGES) - 1)
    out = {
        'breed': row.breed, 'name': row.name,
        'hunger': int(row.hunger), 'mood': int(row.mood), 'bond': int(row.bond),
        'created_at': row.created_at.isoformat() if row.created_at else None,
    }
    out.update(_stage_dict(stage_idx))
    out['level'], out['level_left'] = level_for(points)
    return out


def _done_today(s, owner: str, actor: str, day: str) -> set[str]:
    rows = s.query(PetInteraction.kind).filter(
        PetInteraction.owner == owner, PetInteraction.actor == actor,
        PetInteraction.day == day).all()
    return {r[0] for r in rows}


def get_pet(username: str, day: Optional[str] = None) -> Optional[dict]:
    """The owner's view: the cat plus what has been done today. None if no cat."""
    day = day or today_key()
    with Session() as s:
        row = s.get(Pet, username)
        if row is None:
            return None
        _settle(s, row, day)
        out = _row_dict(row, s.query(PetInteraction).filter_by(owner=username).count())
        done = _done_today(s, username, username, day)
        out['today'] = {k: (k in done) for k in CARE}
        out['day'] = day
        return out


def public_cards(owners, viewer: Optional[str] = None, day: Optional[str] = None) -> dict[str, dict]:
    """What others see of these members' cats, by owner: breed, name, stage, level, and whether
    this viewer has already touched it today. Nobody without a cat is in it."""
    patted = and_(PetInteraction.actor == viewer, PetInteraction.kind == 'touch', PetInteraction.day == (day or today_key()))
    with Session() as s:
        rows = s.query(Pet, func.count(PetInteraction.id), func.max(case((patted, 1), else_=0))).outerjoin(
            PetInteraction, PetInteraction.owner == Pet.username).filter(Pet.username.in_(owners)).group_by(Pet.username)
        cards = {row.username: (_row_dict(row, points), bool(touched)) for row, points, touched in rows}
    return {name: {**{k: d[k] for k in ('breed', 'name', 'stage', 'stage_zh', 'stage_en', 'level')}, 'touched_today': touched}
            for name, (d, touched) in cards.items()}


def public_card(owner: str, viewer: Optional[str] = None, day: Optional[str] = None) -> Optional[dict]:
    """One member's cat as others see it. None if the person has no cat."""
    return public_cards([owner], viewer, day).get(owner)


def friends_cats(viewer: str) -> list[dict]:
    """The cats `viewer` may visit, each with its owner; the ones they can still pat today come first."""
    cards = public_cards(moderation_db.visitable_friends(viewer), viewer)
    friends = [{**who, 'pet': cards[name]} for name, who in market_db.identities(list(cards)).items()]
    return sorted(friends, key=lambda f: (f['pet']['touched_today'], f['display_name'], f['username']))


# ── Writes ───────────────────────────────────────────────────────────────────

def adopt(username: str, breed: str, name: str, day: Optional[str] = None) -> tuple[Optional[dict], Optional[str]]:
    """(pet, None) on success; (None, error) otherwise. One cat at a time."""
    day = day or today_key()
    if breed not in BREEDS:
        return None, 'Pick one of the breeds on the list.'
    name = clean_name(name)
    if not name:
        return None, f'Name is 1 to {MAX_NAME_CHARS} characters.'
    with Session() as s:
        if s.get(Pet, username) is not None:
            return None, 'You already have a cat.'
        s.add(Pet(username=username, breed=breed, name=name, last_decay_day=day, **START))
        try:
            s.commit()
        except IntegrityError:
            s.rollback()
            return None, 'You already have a cat.'
    return get_pet(username, day), None


def update(username: str, name=None, breed=None) -> tuple[Optional[dict], Optional[str]]:
    """Change the name, the breed, or both. Everything else stays as it is."""
    if breed is not None and breed not in BREEDS:
        return None, 'Pick one of the breeds on the list.'
    if name is not None or breed is None:
        name = clean_name(name)
        if not name:
            return None, f'Name is 1 to {MAX_NAME_CHARS} characters.'
    with Session() as s:
        row = s.get(Pet, username)
        if row is None:
            return None, 'No cat yet.'
        row.name = name or row.name
        row.breed = breed or row.breed
        s.commit()
    return get_pet(username), None


def abandon(username: str) -> None:
    """弃养: the cat goes, and its interactions with it, so the level starts over with the
    next one. No cat is already the end state, so a second call changes nothing."""
    with Session() as s:
        s.query(PetInteraction).filter(PetInteraction.owner == username).delete()
        s.query(Pet).filter(Pet.username == username).delete()
        s.commit()


def _record(s, owner: str, actor: str, kind: str, day: str) -> bool:
    s.add(PetInteraction(owner=owner, actor=actor, kind=kind, day=day))
    try:
        s.flush()
        return True
    except IntegrityError:
        s.rollback()
        return False


def care(username: str, action: str, day: Optional[str] = None) -> tuple[Optional[dict], Optional[str], bool]:
    """One chore. Returns (pet, error, applied). `applied` is False when the
    chore was already done today — the meters do not move again, and the
    caller must not pay XP for it."""
    day = day or today_key()
    if action not in CARE:
        return None, 'Unknown action.', False
    meter, gain = CARE[action]
    with Session() as s:
        row = s.get(Pet, username)
        if row is None:
            return None, 'No cat yet.', False
        _settle(s, row, day)
        if not _record(s, username, username, action, day):
            return get_pet(username, day), None, False
        setattr(row, meter, _clamp(getattr(row, meter) + gain))
        row.stage_max = max(int(row.stage_max or 0), STAGE_INDEX[stage_for(row.bond)])
        s.commit()
    return get_pet(username, day), None, True


def touch(owner: str, actor: str, day: Optional[str] = None) -> tuple[Optional[dict], Optional[str], bool]:
    """A visitor's pat: +1 bond to the cat, once per visitor per day.
    Returns (public card, error, applied)."""
    day = day or today_key()
    if owner == actor:
        return None, 'You cannot pet your own cat here — go to /pet.', False
    with Session() as s:
        row = s.get(Pet, owner)
        if row is None:
            return None, 'This person has no cat.', False
        _settle(s, row, day)
        if not _record(s, owner, actor, 'touch', day):
            return public_card(owner, actor, day), None, False
        row.bond = _clamp(row.bond + TOUCH_BOND)
        row.stage_max = max(int(row.stage_max or 0), STAGE_INDEX[stage_for(row.bond)])
        s.commit()
    return public_card(owner, actor, day), None, True
