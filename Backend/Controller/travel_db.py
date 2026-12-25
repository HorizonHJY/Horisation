"""
travel_db.py
SQLAlchemy models and helpers for the Travel Planner feature.
Plans are identified by a short human-friendly ID (e.g. "ABC123").
Anyone with the ID can view and edit — designed for small-group collaboration.

A public link is a different thing: the owner turns it on, it carries its own
long random `share_code`, and it only ever reads (see "Public link" below).
"""

import uuid
import random
import secrets
from datetime import datetime

from sqlalchemy import Boolean, Column, Integer, String, Text, DateTime, UniqueConstraint, create_engine, event, text, update
from sqlalchemy.orm import sessionmaker, declarative_base

DB_PATH = '_data/market.db'   # reuse the shared SQLite file

engine = create_engine(
    f'sqlite:///{DB_PATH}',
    echo=False,
    connect_args={'check_same_thread': False},
)
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()

# Unambiguous uppercase alphanumeric chars (no 0/O, 1/I/L)
_ID_CHARS = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789'
_SHARE_CODE_LEN = 20   # about 99 bits: a public link cannot be guessed
MAX_DAYS = 30          # the planner stops adding days here


def _gen_plan_id():
    return ''.join(random.choices(_ID_CHARS, k=6))


def new_plan_id(session):
    """A free plan id. Exposed so the same id can name the plan's bill."""
    for _ in range(20):
        pid = _gen_plan_id()
        if not session.get(TravelPlan, pid):
            return pid
    return _gen_plan_id()


# ── Models ────────────────────────────────────────────────────────────────────

class TravelPlan(Base):
    __tablename__ = 'travel_plans'
    id         = Column(String(10),  primary_key=True)
    name       = Column(Text,        nullable=False)
    created_by = Column(String(64),  nullable=False)
    num_days   = Column(Integer,     nullable=False, default=1)
    created_at = Column(DateTime,    default=datetime.utcnow)
    # A plan carries its own bill (see travel_bill.py). Stored here rather than
    # looked up by convention so an old plan without one reads as None, not as
    # a missing bill to chase.
    bill_id    = Column(String(10), nullable=True)
    # Public read-only link. NULL = not public. Never the plan id, which edits.
    share_code  = Column(String(32), nullable=True)
    share_notes = Column(Boolean, nullable=False, default=False, server_default=text('0'))


class TravelPlanMember(Base):
    """A plan someone saved from a share link. Owner rows are in
    travel_plans.created_by; this table only holds the people who joined."""
    __tablename__ = 'travel_plan_members'
    id       = Column(Integer, primary_key=True, autoincrement=True)
    plan_id  = Column(String(10), nullable=False, index=True)
    username = Column(String(64), nullable=False, index=True)
    added_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint('plan_id', 'username', name='uq_travel_member'),
    )


class TravelEntry(Base):
    __tablename__ = 'travel_entries'
    id            = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    plan_id       = Column(String(10), nullable=False, index=True)
    day_number    = Column(Integer,    nullable=False, default=1)
    type          = Column(String(32), nullable=False, default='other')
    time_start    = Column(String(8))    # "09:00"
    time_end      = Column(String(8))    # "11:30"
    name          = Column(Text,        nullable=False)
    address       = Column(Text)
    notes         = Column(Text)
    display_order = Column(Integer,    default=0)
    created_at    = Column(DateTime,   default=datetime.utcnow)


def init_travel_db():
    """Create tables if they don't exist. Called once on app startup."""
    Base.metadata.create_all(engine)
    _migrate_columns()
    # A plan's expenses live on a bill. Legacy plans were created before
    # travel_plan_members existed, so mirror the bill's members onto the plan.
    from sqlalchemy import text
    with engine.connect() as c:
        try:
            c.execute(text('''
                INSERT OR IGNORE INTO travel_plan_members (plan_id, username, added_at)
                SELECT tp.id, bm.username, datetime('now')
                FROM travel_plans tp
                JOIN bill_members bm ON bm.bill_id = tp.bill_id
                WHERE bm.username <> tp.created_by
            '''))
            c.commit()
        except Exception:
            pass


def _migrate_columns():
    """Additive, idempotent column migrations — the pattern market_db uses.

    `create_all` only creates whole tables, so a column added after a table
    already exists has to be ALTERed in here. Safe to run on every boot.
    """
    wanted = {
        'bill_id':     'VARCHAR(10)',
        'share_code':  'VARCHAR(32)',
        'share_notes': 'BOOLEAN NOT NULL DEFAULT 0',
    }
    with engine.connect() as conn:
        # Several workers boot at once: look only after taking the write lock.
        conn.exec_driver_sql('BEGIN IMMEDIATE')
        cols = {row[1] for row in conn.exec_driver_sql('PRAGMA table_info(travel_plans)')}
        for name, ddl in wanted.items():
            if name not in cols:
                conn.exec_driver_sql(f'ALTER TABLE travel_plans ADD COLUMN {name} {ddl}')
        conn.exec_driver_sql('CREATE UNIQUE INDEX IF NOT EXISTS ux_travel_plans_share_code '
                             'ON travel_plans (share_code)')
        conn.commit()


# ── Serialisers ───────────────────────────────────────────────────────────────

def _entry_dict(e):
    return {
        'id':            e.id,
        'plan_id':       e.plan_id,
        'day_number':    e.day_number,
        'type':          e.type,
        'time_start':    e.time_start,
        'time_end':      e.time_end,
        'name':          e.name,
        'address':       e.address,
        'notes':         e.notes,
        'display_order': e.display_order,
        'created_at':    e.created_at.isoformat() if e.created_at else None,
    }


def _plan_dict(p, entries=None, bill_id=None):
    return {
        'id':         p.id,
        'name':       p.name,
        'created_by': p.created_by,
        'num_days':   p.num_days,
        'created_at': p.created_at.isoformat() if p.created_at else None,
        'bill_id':    bill_id if bill_id is not None else getattr(p, 'bill_id', None),
        # Whether a public link exists, for everyone on the trip. The code
        # itself goes to the owner only, through share_state().
        'is_public':  bool(p.share_code),
        'public_notes': bool(p.share_code and p.share_notes),
        'entries':    [_entry_dict(e) for e in (entries or [])],
    }


# ── Plan helpers ──────────────────────────────────────────────────────────────

def create_plan(name, username):
    """Create a plan and the bill that will hold its shared expenses.

    Every plan gets a bill up front (id equal to the plan id). Giving them the
    same code means one string opens both the itinerary and the pot, and the
    Expenses tab is never "not set up yet".
    """
    from Backend.Controller import bill_db
    with Session() as s:
        pid = new_plan_id(s)
        plan = TravelPlan(id=pid, name=name, created_by=username, num_days=1, bill_id=pid)
        s.add(plan)
        s.commit()
        s.refresh(plan)
    # The bill lives in bill_db's table but on the same SQLite file.
    bill_db.create_bill_for_plan(pid, name, username)
    return get_plan(pid)


def set_plan_bill_id(plan_id, bill_id):
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan:
            return False
        plan.bill_id = bill_id
        s.commit()
        return True


def bill_id_for(plan_id):
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        return plan.bill_id if plan else None


def plan_members(plan_id):
    """Creator plus everyone who saved this plan from a share link."""
    from sqlalchemy import text
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan:
            return []
        owner = s.execute(
            text('select coalesce(display_name, username), avatar_url from user where username = :u'),
            {'u': plan.created_by}).fetchone()
        out = [{'username': plan.created_by,
                'display_name': (owner[0] if owner else plan.created_by),
                'avatar_url': (owner[1] if owner and len(owner) > 1 else '/avatars/fox.svg'),
                'is_owner': True}]
        rows = s.execute(
            text('select tm.username, coalesce(u.display_name, tm.username), u.avatar_url '
                 'from travel_plan_members tm left join user u on u.username = tm.username '
                 'where tm.plan_id = :p order by tm.added_at'),
            {'p': plan.id}).fetchall()
        seen = {out[0]['username']}
        for username, display, avatar in rows:
            if username in seen:
                continue
            seen.add(username)
            out.append({'username': username, 'display_name': display or username,
                        'avatar_url': avatar or '/avatars/fox.svg', 'is_owner': False})
        return out


def get_plan(plan_id):
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan:
            return None
        entries = (
            s.query(TravelEntry)
             .filter_by(plan_id=plan.id)
             .order_by(TravelEntry.day_number, TravelEntry.display_order, TravelEntry.time_start)
             .all()
        )
        out = _plan_dict(plan, entries, bill_id=plan.bill_id)
        out['members'] = plan_members(plan.id)
        return out


def get_my_plans(username):
    """Owned plans plus the ones saved from a share link."""
    with Session() as s:
        owned = s.query(TravelPlan).filter_by(created_by=username).all()
        joined = {pid for (pid,) in
                  s.query(TravelPlanMember.plan_id).filter_by(username=username).all()}
        if joined:
            owned += s.query(TravelPlan).filter(TravelPlan.id.in_(joined)).all()
        seen, out = set(), []
        for p in sorted(owned, key=lambda x: x.created_at or datetime.min, reverse=True):
            if p.id in seen:
                continue
            seen.add(p.id)
            out.append(_plan_dict(p))
        return out


def add_plan_member(plan_id, username):
    """Save a shared plan to this person's list. Idempotent; the owner is
    already on the list and is not written here."""
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan:
            return None
        if plan.created_by != username:
            exists = (s.query(TravelPlanMember)
                      .filter_by(plan_id=plan.id, username=username).first())
            if not exists:
                s.add(TravelPlanMember(plan_id=plan.id, username=username))
                s.commit()
        return _plan_dict(plan)


def is_member(plan_id, username):
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan:
            return False
        if plan.created_by == username:
            return True
        return s.query(TravelPlanMember.id).filter_by(
            plan_id=plan.id, username=username).first() is not None


def update_plan(plan_id, name=None, num_days=None):
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan:
            return False
        if name is not None:
            plan.name = name
        if num_days is not None:
            # A longer trip from before the limit may still shrink day by day.
            plan.num_days = max(1, min(int(num_days), max(MAX_DAYS, plan.num_days)))
        s.commit()
        return True


def delete_plan(plan_id, username):
    """Remove the itinerary and the bill that went with it.

    Horizon's call (2026-10-16): the two are one thing, so deleting the plan
    deletes the expenses too. The plan owner's word is final here — a
    collaborator editing entries still cannot delete the whole trip.
    """
    from Backend.Controller import bill_db
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan or plan.created_by != username:
            return False
        bill_id = plan.bill_id
        s.query(TravelEntry).filter_by(plan_id=plan_id.upper()).delete()
        s.delete(plan)
        s.commit()
    if bill_id:
        # delete_bill is owner-scoped; the plan creator made the bill, so the
        # same username passes. Force through anyway — the plan is gone and an
        # orphan bill would be unreachable.
        bill_db.delete_bill_force(bill_id)
    return True


# ── Entry helpers ─────────────────────────────────────────────────────────────

def add_entry(plan_id, day_number, type_, time_start, time_end, name, address, notes, display_order=None):
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan:
            return None
        # Auto-append to end of the day's list when no order is specified
        if display_order is None:
            from sqlalchemy import func as _func
            max_order = s.query(_func.max(TravelEntry.display_order)).filter_by(
                plan_id=plan_id.upper(), day_number=int(day_number)
            ).scalar()
            display_order = (max_order + 1) if max_order is not None else 0
        entry = TravelEntry(
            id=str(uuid.uuid4()),
            plan_id=plan_id.upper(),
            day_number=int(day_number),
            type=type_ or 'other',
            time_start=time_start or None,
            time_end=time_end or None,
            name=name,
            address=address or None,
            notes=notes or None,
            display_order=int(display_order),
        )
        s.add(entry)
        s.commit()
        s.refresh(entry)
        return _entry_dict(entry)


def update_entry(entry_id, plan_id, **kwargs):
    with Session() as s:
        entry = s.query(TravelEntry).filter_by(id=entry_id, plan_id=plan_id.upper()).first()
        if not entry:
            return None
        allowed = {'day_number', 'type', 'time_start', 'time_end', 'name', 'address', 'notes', 'display_order'}
        for k, v in kwargs.items():
            if k in allowed:
                # Store empty strings as None for optional fields
                if k in ('time_start', 'time_end', 'address', 'notes') and v == '':
                    setattr(entry, k, None)
                else:
                    setattr(entry, k, v)
        s.commit()
        s.refresh(entry)
        return _entry_dict(entry)


def reorder_entries(plan_id, orders):
    """Batch-update display_order for entries in a plan.
    orders: [{'id': '<uuid>', 'display_order': 0}, ...]
    """
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan:
            return False
        for item in orders:
            entry = s.query(TravelEntry).filter_by(
                id=item['id'], plan_id=plan_id.upper()
            ).first()
            if entry:
                entry.display_order = int(item['display_order'])
        s.commit()
        return True


def delete_entry(entry_id, plan_id):
    with Session() as s:
        entry = s.query(TravelEntry).filter_by(id=entry_id, plan_id=plan_id.upper()).first()
        if not entry:
            return False
        s.delete(entry)
        s.commit()
        return True


# ── Public link ───────────────────────────────────────────────────────────────
# A stranger holding a share code may read the itinerary, nothing else. What
# they get is the list below and only that: a new column on the plan or the
# entry stays private until somebody adds it here on purpose.

_PUBLIC_ENTRY_FIELDS = ('id', 'day_number', 'type', 'time_start', 'time_end', 'name', 'address')
_COPIED_ENTRY_FIELDS = ('type', 'time_start', 'time_end', 'name', 'address')


def _new_share_code():
    return ''.join(secrets.choice(_ID_CHARS) for _ in range(_SHARE_CODE_LEN))


def _plan_by_share_code(s, code):
    return s.query(TravelPlan).filter(TravelPlan.share_code == code).first() if code else None


def _reading_order(e):
    """The planner's own order: dragged position, then time, untimed last."""
    return (e.day_number, e.display_order or 0, e.time_start is None, e.time_start or '')


def _shared_entries(s, plan):
    """Entries a reader can see. A day removed from the end of a trip can leave
    rows behind that the planner no longer shows; those stay private."""
    rows = (s.query(TravelEntry)
             .filter(TravelEntry.plan_id == plan.id,
                     TravelEntry.day_number.between(1, plan.num_days))
             .all())
    return sorted(rows, key=_reading_order)


def share_state(plan_id):
    """{'code', 'show_notes'} for the owner's dialog; code None when private."""
    with Session() as s:
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan:
            return None
        return {'code': plan.share_code, 'show_notes': bool(plan.share_code and plan.share_notes)}


def set_share(plan_id, enabled, show_notes=None):
    """Turn the public link on or off. The caller has checked ownership.

    Off forgets the code, so an old link is dead for good and turning it on
    again mints a new one. Notes go back to hidden with it.
    """
    pid = plan_id.upper()
    with Session() as s:
        if not enabled:
            s.execute(update(TravelPlan).where(TravelPlan.id == pid)
                      .values(share_code=None, share_notes=False))
        else:
            # Conditional, so two tabs turning it on together keep one code.
            s.execute(update(TravelPlan)
                      .where(TravelPlan.id == pid, TravelPlan.share_code.is_(None))
                      .values(share_code=_new_share_code(), share_notes=False))
            if show_notes is not None:
                s.execute(update(TravelPlan).where(TravelPlan.id == pid)
                          .values(share_notes=show_notes))
        s.commit()
    return share_state(pid)


def _sharer_name(s, username):
    """The owner's display name, or None. Never the username: signing up
    without a display name stores the username in its place, so an equal
    value counts as not set."""
    name = (s.execute(text('select display_name from user where username = :u'),
                      {'u': username}).scalar() or '').strip()
    return name if name and name.casefold() != username.casefold() else None


def get_shared_plan(code):
    """The public view of a plan, or None when the code opens nothing."""
    with Session() as s:
        plan = _plan_by_share_code(s, code)
        if not plan:
            return None
        fields = _PUBLIC_ENTRY_FIELDS + (('notes',) if plan.share_notes else ())
        return {
            'name':     plan.name,
            'num_days': plan.num_days,
            'shared_by': _sharer_name(s, plan.created_by),
            'entries':  [{f: getattr(e, f) for f in fields} for e in _shared_entries(s, plan)],
        }


def _copy_of(entry, with_notes, **where):
    return TravelEntry(id=str(uuid.uuid4()),
                       notes=entry.notes if with_notes else None,
                       **{f: getattr(entry, f) for f in _COPIED_ENTRY_FIELDS}, **where)


def copy_shared_plan(code, username):
    """A new plan of `username`'s own with the shared itinerary in it: no
    members, no expenses, and notes only while the owner shows them."""
    from Backend.Controller import bill_db
    with Session() as s:
        source = _plan_by_share_code(s, code)
        if not source:
            return None
        pid, name = new_plan_id(s), source.name
        s.add(TravelPlan(id=pid, name=name, created_by=username,
                         num_days=source.num_days, bill_id=pid))
        for e in _shared_entries(s, source):
            s.add(_copy_of(e, source.share_notes, plan_id=pid, day_number=e.day_number,
                           display_order=e.display_order))
        s.commit()
    bill_db.create_bill_for_plan(pid, name, username)
    return get_plan(pid)


def copy_shared_entry(code, entry_id, plan_id, day_number, username):
    """Put one shared entry into a plan `username` is on.

    `day_number` may be one past the last day, which adds that day. Returns
    (entry dict, None) or (None, error code).
    """
    with Session() as s:
        source = _plan_by_share_code(s, code)
        if not source:
            return None, 'SHARE_NOT_FOUND'
        entry = next((e for e in _shared_entries(s, source) if e.id == entry_id), None)
        if not entry:
            return None, 'ENTRY_NOT_FOUND'
        plan = s.get(TravelPlan, plan_id.upper())
        if not plan or not is_member(plan.id, username):
            return None, 'PLAN_NOT_FOUND'
        last = max(plan.num_days, min(plan.num_days + 1, MAX_DAYS))
        if not 1 <= day_number <= last:
            return None, 'BAD_DAY'
        plan.num_days = max(plan.num_days, day_number)
        orders = [o or 0 for (o,) in s.query(TravelEntry.display_order)
                  .filter_by(plan_id=plan.id, day_number=day_number)]
        # A day nobody has dragged is all zeros and sorts by time: keep it so.
        top = max(orders, default=0)
        copy = _copy_of(entry, source.share_notes, plan_id=plan.id, day_number=day_number,
                        display_order=top + 1 if top else 0)
        s.add(copy)
        s.commit()
        s.refresh(copy)
        return _entry_dict(copy), None
