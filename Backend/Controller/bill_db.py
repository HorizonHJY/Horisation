"""
bill_db.py
SQLAlchemy models and helpers for the Bill Split feature.
Bills are identified by a short human-friendly ID (e.g. "ABC123").
Anyone with the ID can view and edit - designed for small-group collaboration.
"""

import uuid
import json
import random
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP

from sqlalchemy import Column, Date, Float, Integer, String, Text, DateTime, UniqueConstraint, event, text
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy import create_engine

DB_PATH = '_data/market.db'

engine = create_engine(
    f'sqlite:///{DB_PATH}',
    echo=False,
    connect_args={'check_same_thread': False},
)
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()

_ID_CHARS = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789'

# Shown in place of an account whose display name is blank. A username is a
# login, and a bill is rendered to everyone on it, so the login never stands
# in for a missing label. Matches the front end's `common.member`; deliberately
# one fixed string, so a stored participant name cannot depend on the locale
# of whoever added it.
MEMBER_FALLBACK_NAME = 'Member'


def _gen_bill_id():
    return ''.join(random.choices(_ID_CHARS, k=6))


# ── Models ────────────────────────────────────────────────────────────────────

class Bill(Base):
    __tablename__ = 'bill_splits'
    id         = Column(String(10), primary_key=True)
    name       = Column(Text,       nullable=False)
    created_by = Column(String(64), nullable=False)
    created_at = Column(DateTime,   default=datetime.utcnow)
    # A closed ledger is a receipt: no more expenses, no more transfers.
    closed_at  = Column(DateTime,   nullable=True)
    closed_by  = Column(String(64), nullable=True)


class BillMember(Base):
    """A bill someone joined from a share link. The creator lives on
    bills.created_by; this table only holds the people who joined."""
    __tablename__ = 'bill_members'
    id       = Column(Integer, primary_key=True, autoincrement=True)
    bill_id  = Column(String(10), nullable=False, index=True)
    username = Column(String(64), nullable=False, index=True)
    added_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint('bill_id', 'username', name='uq_bill_member'),
    )


class BillParticipant(Base):
    """One name the ledger splits on.

    `username` is the account behind the name, or NULL for a guest somebody
    typed by hand. It exists so the member table can tell an account row from
    a guest row without guessing from the label: two different people may
    legitimately render as the same string, and a guess would hand one of them
    the other's ledger access.
    """
    __tablename__ = 'bill_participants'
    id       = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    bill_id  = Column(String(10), nullable=False, index=True)
    name     = Column(String(64), nullable=False)
    username = Column(String(64), nullable=True, index=True)


# One list, one source of truth. The client renders the chips; the server
# coerces anything unknown back to 其他 so a stale tab cannot write a new one.
EXPENSE_CATEGORIES = ['住宿', '餐饮', '食材', '交通', '门票', '娱乐', '购物', '其他']
DEFAULT_EXPENSE_CATEGORY = '其他'


class BillExpense(Base):
    __tablename__ = 'bill_expenses'
    id           = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    bill_id      = Column(String(10), nullable=False, index=True)
    desc         = Column(Text,       nullable=False)
    amount       = Column(Float,      nullable=False)
    paid_by      = Column(String(64), nullable=False)
    split_among  = Column(Text,       nullable=False)  # JSON array
    spent_at     = Column(Date,        nullable=True)  # the day the money was spent
    category     = Column(String(32),  nullable=True)  # see EXPENSE_CATEGORIES
    created_at   = Column(DateTime,   default=datetime.utcnow)


class BillSettlement(Base):
    """One transfer in the minimal settlement, and how far it got.

    pending   the payer said "sent"
    confirmed the receiver said "got it"

    Keyed by the pair, not by a snapshot id. Confirmed rows retain the amount
    actually paid when a recommendation grows; closing still requires an
    exact match to the current recommendation."""
    __tablename__ = 'bill_settlements'
    id           = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    bill_id      = Column(String(10), nullable=False, index=True)
    from_name    = Column(String(64), nullable=False)
    to_name      = Column(String(64), nullable=False)
    amount       = Column(Float,      nullable=False)
    status       = Column(String(16), nullable=False, default='pending')
    created_at   = Column(DateTime,   default=datetime.utcnow)
    confirmed_at = Column(DateTime,   nullable=True)

    __table_args__ = (
        UniqueConstraint('bill_id', 'from_name', 'to_name', name='uq_bill_settlement'),
    )


def init_bill_db():
    Base.metadata.create_all(engine)
    # Additive migration for databases created before spent_at existed.
    from sqlalchemy import text
    with engine.connect() as c:
        try:
            cols = [r[1] for r in c.execute(text('PRAGMA table_info(bill_expenses)')).fetchall()]
            if 'spent_at' not in cols:
                c.execute(text('ALTER TABLE bill_expenses ADD COLUMN spent_at DATE'))
                c.commit()
            if 'category' not in cols:
                c.execute(text('ALTER TABLE bill_expenses ADD COLUMN category VARCHAR(32)'))
                c.commit()
            bill_cols = [r[1] for r in c.execute(text('PRAGMA table_info(bill_splits)')).fetchall()]
            if 'closed_at' not in bill_cols:
                c.execute(text('ALTER TABLE bill_splits ADD COLUMN closed_at DATETIME'))
                c.commit()
            if 'closed_by' not in bill_cols:
                c.execute(text('ALTER TABLE bill_splits ADD COLUMN closed_by VARCHAR(64)'))
                c.commit()
            # Participants predate the account link. The column is nullable
            # because a hand-typed guest has no account and never will.
            part_cols = [r[1] for r in c.execute(text('PRAGMA table_info(bill_participants)')).fetchall()]
            if 'username' not in part_cols:
                c.execute(text('ALTER TABLE bill_participants ADD COLUMN username VARCHAR(64)'))
                c.commit()
            # Old rows predate categories; 其他 is the honest answer.
            c.execute(text("UPDATE bill_expenses SET category = '其他' WHERE category IS NULL OR category = ''"))
            c.commit()
            # Old rows get the day they were recorded; nobody has to re-enter them.
            c.execute(text("UPDATE bill_expenses SET spent_at = date(created_at) WHERE spent_at IS NULL"))
            c.commit()
            _link_legacy_members(c)
            # Plans created before travel_plan_members: mirror the bill's people.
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
        # Last, and on its own: it reads the member rows the block above may
        # have just written, and a database with no `user` table (a unit test
        # that only needs the bill tables) must not lose the migrations above
        # to this one's failure.
        try:
            # Creators first: once a creator has a row of their own, the name
            # matching below can no longer take a same-named guest for them.
            _backfill_creator_participants(c)
            _backfill_participant_usernames(c)
        except Exception:
            pass


# Only an account already on this bill may be matched: the backfill links a
# name to an account, and an account linked to a bill is an account that can
# open it. Matching against the whole user table would let an unrelated
# stranger who happens to share a display name inherit a ledger row.
_LINKED_ACCOUNT_WHERE = '''
     where (lower(nullif(u.display_name, '')) = lower(bp.name)
            or lower(u.username) = lower(bp.name))
       and (u.username = (select created_by from bill_splits where id = bp.bill_id)
            or exists (select 1 from bill_members bm
                        where bm.bill_id = bp.bill_id and bm.username = u.username))
'''


def _link_legacy_members(c):
    """Give a genuinely legacy ledger its member rows back.

    Bills written before `bill_members` existed held their people as free-text
    names, so an account that matched one by name really was a member and
    would otherwise lose the bill from its list.

    Two guards, because a name is not proof of an account. Only bills with no
    member row at all are touched: anything added or joined through today's
    screens has one, and on those a name is a label somebody typed — the
    member table calls it a guest, and a guest named after a real person must
    not hand that person access to the ledger. And only a name exactly one
    account answers to is linked, so two people who share a display name do
    not both walk in. A participant that already names its account is not a
    loose name, so it is never matched against anybody else.
    """
    rows = c.execute(text('''
        select bp.bill_id, u.username
          from bill_participants bp
          join user u on (lower(u.username) = lower(bp.name)
                          or lower(nullif(u.display_name, '')) = lower(bp.name))
          join bill_splits b on b.id = bp.bill_id
         where u.username <> b.created_by
           and bp.username is null
           and not exists (select 1 from bill_members m where m.bill_id = bp.bill_id)
           and (select count(*) from user u2
                 where lower(u2.username) = lower(bp.name)
                    or lower(nullif(u2.display_name, '')) = lower(bp.name)) = 1
    ''')).fetchall()
    for bill_id, username in rows:
        c.execute(text("insert or ignore into bill_members (bill_id, username, added_at) "
                       "values (:b, :u, datetime('now'))"), {'b': bill_id, 'u': username})
    c.commit()


def _creator_name(display_name, used=()):
    """The ledger name for a bill's creator, never one that is already `used`.

    A name in use belongs to somebody's money: taking it over would merge two
    people, so the creator gets a numbered one instead.
    """
    base = (display_name or '').strip() or MEMBER_FALLBACK_NAME
    taken = {n.casefold() for n in used}
    name, n = base, 2
    while name.casefold() in taken:
        name, n = f'{base} ({n})', n + 1
    return name


def _backfill_creator_participants(c):
    """Put the creator on the ledgers made before `create_bill` did it.

    Only ever inserts a row, and the settlement ignores a participant no
    expense mentions, so no balance can move. That is also why a name counts
    as used when an expense still mentions it although its member row is gone:
    bringing that exact name back would pull those expenses into the result.

    A hand-typed guest with the creator's name is left alone. It may be the
    creator, it may be somebody else, and only a person can say which.

    Travel bills are skipped. They have always started with their creator, so
    one without was taken off the trip on purpose and must not return on every
    restart.
    """
    has_plans = c.execute(text(
        "select 1 from sqlite_master where type = 'table' and name = 'travel_plans'")).fetchone()
    not_a_trip = ('and not exists (select 1 from travel_plans tp '
                  'where tp.id = b.id or tp.bill_id = b.id)') if has_plans else ''
    rows = c.execute(text(f'''
        select b.id, b.created_by, u.display_name
          from bill_splits b join user u on u.username = b.created_by
         where not exists (select 1 from bill_participants bp
                            where bp.bill_id = b.id and bp.username = b.created_by)
           {not_a_trip}
    ''')).fetchall()
    for bill_id, creator, display_name in rows:
        # One bill at a time: a row nobody can read must not keep the creators
        # of every other bill off their ledgers.
        try:
            used = {n for (n,) in c.execute(
                text('select name from bill_participants where bill_id = :b'), {'b': bill_id})}
            for paid_by, among in c.execute(
                    text('select paid_by, split_among from bill_expenses where bill_id = :b'),
                    {'b': bill_id}).fetchall():
                used.add(paid_by)
                used.update(json.loads(among))
            # Checked again inside the insert: several workers start at once.
            c.execute(text('''
                insert into bill_participants (id, bill_id, name, username)
                select :id, :b, :n, :u
                 where not exists (select 1 from bill_participants
                                    where bill_id = :b and username = :u)
            '''), {'id': str(uuid.uuid4()), 'b': bill_id, 'u': creator,
                   'n': _creator_name(display_name, used)})
            c.commit()
        except Exception:
            c.rollback()


def _backfill_participant_usernames(c):
    """Link old participant rows to the account they already stand for.

    An account that already has a row on the bill is not linked again: a
    second row reading like it is a guest with the same name. It still counts
    towards the ambiguity below, or the guest would fall to whoever is left.

    Ambiguity is left alone: when two linked accounts render as the same
    label the server cannot tell which one the row means, and a wrong guess
    would move somebody's money or access. Those rows stay guests until a
    person says otherwise.
    """
    c.execute(text(f'''
        UPDATE bill_participants AS bp
           SET username = (select u.username from user u {_LINKED_ACCOUNT_WHERE} limit 1)
         WHERE bp.username IS NULL
           AND (select count(*) from user u {_LINKED_ACCOUNT_WHERE}) = 1
           AND not exists (select 1 from bill_participants own
                            where own.bill_id = bp.bill_id
                              and own.username = (select u.username from user u {_LINKED_ACCOUNT_WHERE}))
    '''))
    c.commit()


# ── Guest avatars ─────────────────────────────────────────────────────────────
# A guest has no profile, so the picture has to come from the name. It is a
# pure function of the name on purpose: a random pick would hand the same
# person a different face on every reload. `frontend/src/lib/guestAvatar.js`
# runs the identical arithmetic so an optimistic client render matches.
GUEST_AVATARS = ['bear.svg', 'bloom.svg', 'bunny.svg', 'cat.svg', 'fish.svg',
                 'fox.svg', 'leaf.svg', 'moon.svg', 'owl.svg', 'star.svg']


def guest_avatar(name):
    h = 7
    for ch in (name or ''):
        h = (h * 31 + ord(ch)) % 1000003
    return '/avatars/' + GUEST_AVATARS[h % len(GUEST_AVATARS)]


# ── Serialisers ───────────────────────────────────────────────────────────────

def _expense_dict(e):
    return {
        'id':          e.id,
        'bill_id':     e.bill_id,
        'desc':        e.desc,
        'amount':      e.amount,
        'paidBy':      e.paid_by,
        'splitAmong':  json.loads(e.split_among),
        'spentAt':     e.spent_at.isoformat() if e.spent_at else None,
        'category':    e.category or DEFAULT_EXPENSE_CATEGORY,
        'created_at':  e.created_at.isoformat() if e.created_at else None,
    }


def _bill_dict(b, participants=None, expenses=None):
    return {
        'id':           b.id,
        'name':         b.name,
        'created_by':   b.created_by,
        'created_at':   b.created_at.isoformat() if b.created_at else None,
        'participants': [p.name for p in (participants or [])],
        'expenses':     [_expense_dict(e) for e in (expenses or [])],
        'closed_at':    b.closed_at.isoformat() if b.closed_at else None,
        'closed_by':    b.closed_by,
    }


# ── Bill helpers ──────────────────────────────────────────────────────────────

def create_bill(name, username):
    """A new ledger, with its creator already on it as the first name to
    split with: whoever opens a bill is part of it by default."""
    with Session() as s:
        for _ in range(10):
            bid = _gen_bill_id()
            if not s.get(Bill, bid):
                break
        display_name = s.execute(
            text('select display_name from user where username = :u'),
            {'u': username}).scalar()
        s.add(Bill(id=bid, name=name, created_by=username))
        s.add(BillParticipant(bill_id=bid, name=_creator_name(display_name),
                              username=username))
        s.commit()
    return get_bill(bid)


def create_bill_for_plan(plan_id, name, username):
    """The bill behind a travel plan's Expenses tab.

    Same id as the plan, so the id already in the page's URL opens both. The
    creator is a participant from the start (Horizon's call) — they are on the
    trip by definition, and an empty participants list would block the first
    expense. Idempotent: if the bill is already there, only the founder is
    ensured as a participant.
    """
    with Session() as s:
        bill = s.get(Bill, plan_id.upper())
        if not bill:
            bill = Bill(id=plan_id.upper(), name=f'{name} · 费用', created_by=username)
            s.add(bill)
            s.commit()
    add_participant(plan_id, username, username=username)
    return get_bill(plan_id)


# ── The trip behind a bill ────────────────────────────────────────────────────
# A travel plan and its bill have the same people. Both member tables live in
# one file, so the two lists are kept together here, where members change.

_PLANS_OF_BILL = 'select id from travel_plans where bill_id = :b'


def _has_plans(s):
    return bool(s.execute(text("select 1 from sqlite_master where type = 'table' "
                               "and name = 'travel_plan_members'")).first())


def _join_plan(s, bill_id, username):
    if _has_plans(s):
        s.execute(text('insert or ignore into travel_plan_members (plan_id, username, added_at) '
                       'select id, :u, :now from travel_plans where bill_id = :b and created_by <> :u'),
                  {'b': bill_id, 'u': username, 'now': datetime.utcnow().isoformat(' ')})


def _on_plan(s, bill_id, username=None):
    """Usernames that saved the trip, oldest first."""
    if not _has_plans(s):
        return []
    rows = s.execute(text(f'select username from travel_plan_members where plan_id in ({_PLANS_OF_BILL}) '
                          'order by added_at, id'), {'b': bill_id})
    return [u for (u,) in rows if username in (None, u)]


def bill_members(bill_id):
    """Accounts that can open this bill: the creator plus everyone who joined
    from a share link, of the bill or of the trip it belongs to. Display names come from the user table."""
    from sqlalchemy import text
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return []
        owner = s.execute(
            text('select display_name, avatar_url from user where username = :u'),
            {'u': bill.created_by}).fetchone()
        out = [{'username': bill.created_by,
                'display_name': ((owner[0] or '').strip() if owner else '') or MEMBER_FALLBACK_NAME,
                'avatar_url': (owner[1] if owner and len(owner) > 1 else '/avatars/fox.svg'),
                'is_owner': True}]
        rows = s.execute(
            text('select bm.username, u.display_name, u.avatar_url '
                 'from bill_members bm left join user u on u.username = bm.username '
                 'where bm.bill_id = :b order by bm.added_at'),
            {'b': bill.id}).fetchall()
        seen = {out[0]['username']}
        for username, display, avatar in rows:
            if username in seen:
                continue
            seen.add(username)
            # A blank stored name reads as the neutral label, never as the
            # login: this list is rendered to everyone who can open the bill.
            out.append({'username': username,
                        'display_name': (display or '').strip() or MEMBER_FALLBACK_NAME,
                        'avatar_url': avatar or '/avatars/fox.svg', 'is_owner': False})
        for username in _on_plan(s, bill.id):
            if username in seen:
                continue
            seen.add(username)
            u = s.execute(text('select display_name, avatar_url from user where username = :u'),
                          {'u': username}).fetchone()
            out.append({'username': username,
                        'display_name': ((u[0] or '').strip() if u else '') or MEMBER_FALLBACK_NAME,
                        'avatar_url': (u[1] if u else None) or '/avatars/fox.svg', 'is_owner': False})
        return out


def members_view(bill_id):
    """One list for the member table: accounts first, then hand-typed guests.

    The two halves are different kinds of thing and the table has to say so.
    An **account** row is a person who can open this ledger; its name and
    picture come from the profile, so neither is editable here. A **guest**
    row is only a name in this ledger; it can be renamed, and its picture is
    derived from the name.

    `participant_name` is the key the expenses and the settlement split on,
    and it is `None` for an account that joined from a share link but was
    never added to the ledger itself. `username` is in the payload because the
    profile link and the friend button need it; nothing renders it.
    `ledger_name` is set when the expense form knows an account by another name
    than its profile shows: a numbered one ("Sam (2)") because a guest already
    used it, or the one from before a profile change. Travel bills store the
    login as the name, and a login is never offered for display.
    """
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return []
        parts = s.query(BillParticipant).filter_by(bill_id=bill.id).all()
    accounts = bill_members(bill_id)
    by_username = {}
    for p in parts:
        if p.username and p.username not in by_username:
            by_username[p.username] = p.name

    rows, claimed = [], set()
    for a in accounts:
        name = by_username.get(a['username'])
        if name is None:
            # Legacy rows the backfill could not link (no `user` table to
            # read, or an ambiguous label) still belong to their account when
            # the label matches exactly one of them.
            labels = {(a['display_name'] or '').casefold(), a['username'].casefold()}
            same = [p.name for p in parts
                    if not p.username and p.name.casefold() in labels
                    and p.name not in claimed]
            if len(same) == 1:
                name = same[0]
        if name is not None:
            claimed.add(name)
        rows.append({
            'kind':             'account',
            'username':         a['username'],
            'display_name':     a['display_name'],
            'avatar_url':       a['avatar_url'] or '/avatars/fox.svg',
            'is_owner':         a['is_owner'],
            'participant_name': name,
            'ledger_name':      name if name not in (a['display_name'], a['username']) else None,
            'can_rename':       False,
            'can_delete':       not a['is_owner'],
        })

    guests = []
    for p in parts:
        if p.name in claimed or any(g['participant_name'] == p.name for g in guests):
            continue
        guests.append({
            'kind':             'guest',
            'username':         None,
            'display_name':     p.name,
            'avatar_url':       guest_avatar(p.name),
            'is_owner':         False,
            'participant_name': p.name,
            'ledger_name':      None,
            'can_rename':       True,
            'can_delete':       True,
        })

    rows.sort(key=lambda r: (not r['is_owner'], (r['display_name'] or '').casefold()))
    guests.sort(key=lambda r: (r['display_name'] or '').casefold())
    return rows + guests


def get_bill(bill_id):
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return None
        participants = s.query(BillParticipant).filter_by(bill_id=bill.id).all()
        expenses     = (
            s.query(BillExpense)
             .filter_by(bill_id=bill.id)
             .order_by(BillExpense.created_at)
             .all()
        )
        out = _bill_dict(bill, participants, expenses)
        out['members'] = bill_members(bill.id)
        out['members_view'] = members_view(bill.id)
        out['settlements'] = settlements_for(out)
        return out


def get_my_bills(username):
    """Owned bills plus the ones joined from a share link."""
    with Session() as s:
        bills = s.query(Bill).filter_by(created_by=username).all()
        joined = {bid for (bid,) in
                  s.query(BillMember.bill_id).filter_by(username=username).all()}
        if joined:
            bills += s.query(Bill).filter(Bill.id.in_(joined)).all()
        seen, result = set(), []
        for b in sorted(bills, key=lambda x: x.created_at or datetime.min, reverse=True):
            if b.id in seen:
                continue
            seen.add(b.id)
            participants = s.query(BillParticipant).filter_by(bill_id=b.id).all()
            expenses     = s.query(BillExpense).filter_by(bill_id=b.id).all()
            out = _bill_dict(b, participants, expenses)
            out['members'] = bill_members(b.id)
            out['members_view'] = members_view(b.id)
            out['settlements'] = settlements_for(out)
            result.append(out)
        return result


def add_bill_member(bill_id, username):
    """Join a shared bill. Idempotent; the creator is not written here."""
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return None
        if bill.created_by != username:
            exists = (s.query(BillMember)
                      .filter_by(bill_id=bill.id, username=username).first())
            if not exists:
                s.add(BillMember(bill_id=bill.id, username=username))
                _join_plan(s, bill.id, username)
                s.commit()
        return get_bill(bill.id)


def bill_gate(bill_id, username):
    """A bill without its money, for an invite: what it is called, whether it
    is closed, who can open it, and whether `username` is one of them."""
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return None
        out = {'id': bill.id, 'name': bill.name, 'closed': bool(bill.closed_at)}
    out['people'] = [m['username'] for m in bill_members(out['id'])]
    out['joined'] = username in out['people']
    return out


def update_bill_name(bill_id, name):
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return False
        bill.name = name
        s.commit()
        return True


def delete_bill(bill_id, username):
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill or bill.created_by != username:
            return False
        s.query(BillParticipant).filter_by(bill_id=bill_id.upper()).delete()
        s.query(BillExpense).filter_by(bill_id=bill_id.upper()).delete()
        s.delete(bill)
        s.commit()
        return True


def delete_bill_force(bill_id):
    """Delete a bill regardless of who owns it.

    Only for the travel-plan path, where the plan's own delete has already run
    and an orphaned bill would be unreachable. Never call this from a route
    that takes a bare bill id from the client.
    """
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return False
        s.query(BillParticipant).filter_by(bill_id=bill_id.upper()).delete()
        s.query(BillExpense).filter_by(bill_id=bill_id.upper()).delete()
        s.delete(bill)
        s.commit()
        return True


# ── Participant helpers ───────────────────────────────────────────────────────

def add_participant(bill_id, name, username=None):
    """Put a name on the ledger. Idempotent by name.

    A name already typed by hand is *linked* rather than duplicated when an
    account turns up under it: a second row would split that person's balance
    in two. The link only ever fills a blank — an existing account link is
    never reassigned to a different account from here.
    """
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return False
        existing = s.query(BillParticipant).filter_by(bill_id=bill_id.upper(), name=name).first()
        if existing:
            if username and not existing.username:
                existing.username = username
                s.commit()
            return True  # already there
        p = BillParticipant(bill_id=bill_id.upper(), name=name, username=username)
        s.add(p)
        s.commit()
        return True


def add_accounts(bill_id, people):
    """Put accounts on a ledger: a name to split on, and access to open it.

    `people` is a list of (username, name). Each one stands alone: a name that
    belongs to somebody else is refused for that person and the rest still go
    in, because the ledger splits on names and sharing one would pool two
    people's balances. Somebody already on the ledger is left as they are.

    A guest typed under that name is linked, not duplicated: the caller picked
    this very person from their friends. The neutral fallback is the exception,
    since it is a label nobody chose and says nothing about who was meant.

    Returns {username: ledger name, or None when refused}, or 'nobill' |
    'closed'.
    """
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))   # two joins at once must not add one person twice
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return 'nobill'
        if bill.closed_at:
            return 'closed'
        parts = s.query(BillParticipant).filter_by(bill_id=bill.id).all()
        own = {p.username: p for p in parts if p.username}
        by_name = {p.name: p for p in parts}
        joined = {m.username for m in s.query(BillMember).filter_by(bill_id=bill.id)}
        joined.add(bill.created_by)
        out = {}
        for username, name in people:
            row = own.get(username)
            if row is None:
                row = by_name.get(name)
                if row is None:
                    row = BillParticipant(bill_id=bill.id, name=name, username=username)
                    s.add(row)
                elif row.username or (name == MEMBER_FALLBACK_NAME and username not in joined):
                    out[username] = None
                    continue
                else:
                    row.username = username
                own[username] = by_name[name] = row
            if username not in joined:
                s.add(BillMember(bill_id=bill.id, username=username))
                _join_plan(s, bill.id, username)
                joined.add(username)
            out[username] = row.name
        s.commit()
        return out


def participant_in_use(bill_id, name):
    """True when an expense still points at this name."""
    with Session() as s:
        for e in s.query(BillExpense).filter_by(bill_id=bill_id.upper()).all():
            if e.paid_by == name or name in json.loads(e.split_among):
                return True
    return False


def rename_participant(bill_id, old_name, new_name):
    """Rename a guest, and move every reference to the new name with it.

    The ledger splits on names, so a rename that touched only the member row
    would orphan the person's expenses and silently change who owes what. The
    expense rows and the stored settlement state move in the same transaction.

    Account rows are not renamed here: that name is the profile's, shown on
    every screen, and a ledger-only alias would make the same person read as
    two people across the app.

    Returns 'ok' | 'nobill' | 'closed' | 'nosuch' | 'account' | 'taken'.
    """
    if old_name == new_name:
        return 'ok'
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return 'nobill'
        if bill.closed_at:
            return 'closed'
        p = (s.query(BillParticipant)
              .filter_by(bill_id=bill.id, name=old_name).first())
        if not p:
            return 'nosuch'
        if p.username:
            return 'account'
    # Read the member labels before the write starts: two people must not end
    # up rendering as one row, whichever half of the table they came from.
    taken = {m['display_name'].casefold() for m in bill_members(bill_id)}
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        others = [q.name for q in s.query(BillParticipant)
                  .filter_by(bill_id=bill.id).all() if q.name != old_name]
        if new_name.casefold() in taken or new_name.casefold() in {o.casefold() for o in others}:
            return 'taken'
        p = s.query(BillParticipant).filter_by(bill_id=bill.id, name=old_name).first()
        if not p:
            return 'nosuch'
        p.name = new_name
        for e in s.query(BillExpense).filter_by(bill_id=bill.id).all():
            if e.paid_by == old_name:
                e.paid_by = new_name
            among = json.loads(e.split_among)
            if old_name in among:
                e.split_among = json.dumps([new_name if a == old_name else a for a in among])
        # Nobody was on the ledger under the new name, so a settlement row
        # that already mentions it is stale and would collide with the
        # re-keyed one on UNIQUE(bill_id, from_name, to_name).
        for r in s.query(BillSettlement).filter_by(bill_id=bill.id).all():
            if r.from_name == new_name or r.to_name == new_name:
                s.delete(r)
        s.flush()
        for r in s.query(BillSettlement).filter_by(bill_id=bill.id).all():
            if r.from_name == old_name:
                r.from_name = new_name
            if r.to_name == old_name:
                r.to_name = new_name
        s.commit()
    return 'ok'


def participant_account(bill_id, name):
    """The account a ledger name is linked to, or None when it is a guest.

    Only the stored column counts here. A label that merely *reads* like
    somebody's profile name is not that person, so this never guesses.
    """
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return None
        p = s.query(BillParticipant).filter_by(bill_id=bill.id, name=name).first()
        return p.username if p else None


def member_mutation_gate(bill_id, actor, target_username=None):
    """Who may rename or remove a member row, answered in a fixed order.

    A bill is shared by its six-character id, so *reading* it only takes the
    id — but changing who is on it must not. The ledger belongs to its
    creator: they are the only person who can rename a guest or remove
    somebody else. The one other allowed case is an account acting on its own
    row, which is how a person leaves a bill they were added to. Guests have
    no account, so only the creator can touch them.

    The order is part of the contract, because each answer leaks less than
    the next: a bill that does not exist is a 404 before anything else is
    considered, a closed ledger is a 409 for everyone including the creator,
    and only then does the caller's identity decide. Row-level answers (owner,
    in use, no such row) come after this gate, so a stranger cannot use them
    to probe who is on a ledger.

    Returns 'ok' | 'nobill' | 'closed' | 'forbidden'.
    """
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return 'nobill'
        if bill.closed_at:
            return 'closed'
        created_by = bill.created_by
    if actor == created_by:
        return 'ok'
    if target_username and actor == target_username:
        return 'ok'
    return 'forbidden'


def remove_guest(bill_id, name):
    """Remove a guest row: a name in this ledger and nothing else.

    Accounts are refused rather than handled here, because a name is not a
    safe key for them: a share-link account and a hand-typed guest can render
    as the same string, and whichever one this route picked, it could be the
    other person's row. `remove_account` takes a username, which is nobody
    else's. The table decides what a row *is* — a legacy participant the
    member list stands behind is shown as that account, so deleting it as a
    guest would leave the account able to open a ledger it no longer appears
    on.

    A name an expense still points at is refused rather than cascaded: the
    money would otherwise be split between fewer people than actually spent
    it. Remove or re-point the expenses first.

    Returns 'ok' | 'nobill' | 'closed' | 'account' | 'nosuch' | 'inuse'.
    """
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return 'nobill'
        if bill.closed_at:
            return 'closed'
    row = next((m for m in members_view(bill_id)
                if m['participant_name'] == name), None)
    if row is None:
        return 'nosuch'
    if row['kind'] != 'guest':
        return 'account'
    if participant_in_use(bill_id, name):
        return 'inuse'
    with Session() as s:
        s.query(BillParticipant).filter_by(bill_id=bill_id.upper(), name=name).delete()
        for r in s.query(BillSettlement).filter_by(bill_id=bill_id.upper()).all():
            if r.from_name == name or r.to_name == name:
                s.delete(r)
        s.commit()
    return 'ok'


def remove_account(bill_id, username):
    """Remove an account row: its ledger name *and* its access, by username.

    Leaving the account able to open a ledger it was removed from would make
    the table a lie, so both go. The ledger name that goes with it is the
    participant row linked by column, never one that merely reads like the
    profile name — that string may well be a different person who was typed
    in by hand.

    The creator is not removable: the bill is theirs, and
    `bill_splits.created_by` has nowhere to go. A name an expense still
    points at is refused, same as for a guest, and the refusal happens before
    any write so a 409 cannot leave somebody named in a ledger they can no
    longer open.

    Returns 'ok' | 'nobill' | 'closed' | 'owner' | 'nosuch' | 'inuse'.
    """
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return 'nobill'
        if bill.closed_at:
            return 'closed'
        if bill.created_by == username:
            return 'owner'
        joined = bool(s.query(BillMember)
                      .filter_by(bill_id=bill.id, username=username).first()
                      or _on_plan(s, bill.id, username))
        linked = (s.query(BillParticipant)
                  .filter_by(bill_id=bill.id, username=username).first())
        name = linked.name if linked else None
    if not joined and name is None:
        return 'nosuch'
    if name and participant_in_use(bill_id, name):
        return 'inuse'
    with Session() as s:
        if name:
            s.query(BillParticipant).filter_by(bill_id=bill_id.upper(), name=name).delete()
            for r in s.query(BillSettlement).filter_by(bill_id=bill_id.upper()).all():
                if r.from_name == name or r.to_name == name:
                    s.delete(r)
        (s.query(BillMember)
          .filter_by(bill_id=bill_id.upper(), username=username).delete())
        if _has_plans(s):
            s.execute(text(f'delete from travel_plan_members where username = :u and plan_id in ({_PLANS_OF_BILL})'),
                      {'b': bill_id.upper(), 'u': username})
        s.commit()
    return 'ok'


# ── Expense helpers ───────────────────────────────────────────────────────────

def add_expense(bill_id, desc, amount, paid_by, split_among, spent_at=None, category=DEFAULT_EXPENSE_CATEGORY):
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return None
        e = BillExpense(
            bill_id=bill_id.upper(),
            desc=desc,
            amount=float(amount),
            paid_by=paid_by,
            split_among=json.dumps(split_among),
            spent_at=spent_at,
            category=category,
        )
        s.add(e)
        s.commit()
        s.refresh(e)
        return _expense_dict(e)


def update_expense(bill_id, expense_id, desc, amount, paid_by, split_among, spent_at=None, category=DEFAULT_EXPENSE_CATEGORY):
    with Session() as s:
        e = s.query(BillExpense).filter_by(id=expense_id, bill_id=bill_id.upper()).first()
        if not e:
            return None
        e.desc = desc
        e.amount = float(amount)
        e.paid_by = paid_by
        e.split_among = json.dumps(split_among)
        e.category = category
        if spent_at is not None:
            e.spent_at = spent_at
        s.commit()
        s.refresh(e)
        return _expense_dict(e)


def delete_expense(bill_id, expense_id):
    with Session() as s:
        e = s.query(BillExpense).filter_by(id=expense_id, bill_id=bill_id.upper()).first()
        if not e:
            return False
        s.delete(e)
        s.commit()
        return True


# ── Settlement state ──────────────────────────────────────────────────────────
# The minimal transfer list is derived, never stored. Only "who said they paid"
# and "who confirmed" are stored, keyed by the pair.

def roundCents(amount):
    """Round decimal amounts to cents, with half cents away from zero."""
    return float(Decimal(str(amount)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))


def compute_settlement(participants, expenses):
    """Minimal transfer list, same algorithm as the client's calcSettlement."""
    actual = set()
    for e in expenses:
        if e.get('paidBy'):
            actual.add(e['paidBy'])
        for p in e.get('splitAmong') or []:
            actual.add(p)
    active = [p for p in participants if p in actual]
    net = {p: 0.0 for p in active}
    for e in expenses:
        amt = float(e.get('amount') or 0)
        among = [p for p in (e.get('splitAmong') or []) if p in active]
        if not among:
            continue
        share = amt / len(among)
        paid_by = e.get('paidBy')
        if paid_by in net:
            net[paid_by] += amt
        for p in among:
            net[p] -= share
    net = {n: roundCents(b) for n, b in net.items()}
    creditors = sorted([(n, b) for n, b in net.items() if b > 0],
                       key=lambda x: -x[1])
    debtors = sorted([(n, b) for n, b in net.items() if b < 0],
                     key=lambda x: x[1])
    txns = []
    ci = di = 0
    while ci < len(creditors) and di < len(debtors):
        cname, cbal = creditors[ci]
        dname, dbal = debtors[di]
        transfer = min(cbal, -dbal)
        txns.append({'from': dname, 'to': cname, 'amount': roundCents(transfer)})
        cbal = roundCents(cbal - transfer)
        dbal = roundCents(dbal + transfer)
        creditors[ci] = (cname, cbal)
        debtors[di] = (dname, dbal)
        if abs(cbal) < 0.01:
            ci += 1
        if abs(dbal) < 0.01:
            di += 1
    return txns


def is_closed(bill_id):
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        return bool(bill and bill.closed_at)


def _sync_rows(s, bill_dict):
    """Drop stored rows that no longer describe the current transfer list."""
    txns = compute_settlement(bill_dict['participants'], bill_dict['expenses'])
    wanted = {(t['from'], t['to']): t['amount'] for t in txns}
    rows = s.query(BillSettlement).filter_by(bill_id=bill_dict['id']).all()
    changed = False
    for r in rows:
        amt = wanted.get((r.from_name, r.to_name))
        paid = roundCents(r.amount or 0)
        # Keep confirmed payments for surviving pairs unless the new debt shrinks below what was paid.
        preserve = r.status == 'confirmed' and amt is not None and amt >= paid
        if not preserve and (amt is None or paid != roundCents(amt)):
            s.delete(r)
            changed = True
    if changed:
        s.commit()


def settlements_for(bill_dict):
    """Stored state joined to the current transfers; unmarked pairs read open."""
    txns = compute_settlement(bill_dict['participants'], bill_dict['expenses'])
    with Session() as s:
        _sync_rows(s, bill_dict)
        rows = s.query(BillSettlement).filter_by(bill_id=bill_dict['id']).all()
    by_pair = {(r.from_name, r.to_name): r for r in rows}
    out = []
    for t in txns:
        r = by_pair.get((t['from'], t['to']))
        out.append({
            'from': t['from'], 'to': t['to'], 'amount': t['amount'],
            'status': (r.status if r else 'open'),
            'confirmed_at': r.confirmed_at.isoformat() if r and r.confirmed_at else None,
        })
    return out


def _may_act(actor, name, bill):
    """Creator may move free-text names; a linked account acts only for itself."""
    return actor == bill['created_by'] or actor == name


def mark_settlement(bill, actor, from_name, to_name):
    """Payer says the money left. Authorises before anything is stored."""
    txns = compute_settlement(bill['participants'], bill['expenses'])
    match = next((t for t in txns if t['from'] == from_name and t['to'] == to_name), None)
    if not match:
        return 'notx'
    if not _may_act(actor, from_name, bill):
        return 'forbidden'
    with Session() as s:
        row = (s.query(BillSettlement)
               .filter_by(bill_id=bill['id'], from_name=from_name, to_name=to_name).first())
        if row is None:
            row = BillSettlement(bill_id=bill['id'], from_name=from_name,
                                 to_name=to_name, amount=match['amount'], status='pending')
            s.add(row)
        else:
            row.amount = match['amount']
            row.status = 'pending'
            row.confirmed_at = None
        s.commit()
    return 'ok'


def confirm_settlement(bill, actor, from_name, to_name):
    """Receiver says the money arrived. Only a pending row can be confirmed."""
    if not _may_act(actor, to_name, bill):
        return 'forbidden'
    with Session() as s:
        bill_row = s.get(Bill, bill['id'].upper())
        if not bill_row or bill_row.closed_at:
            return 'closed'
        row = (s.query(BillSettlement)
               .filter_by(bill_id=bill['id'], from_name=from_name, to_name=to_name).first())
        if row is None or row.status != 'pending':
            return 'notpending'
        row.status = 'confirmed'
        row.confirmed_at = datetime.utcnow()
        s.commit()
    return 'ok'


def close_bill(bill_id, actor):
    """One transaction: re-read, re-check every pair, then lock."""
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill or bill.closed_at or bill.created_by != actor:
            return False
        participants = [p.name for p in
                        s.query(BillParticipant).filter_by(bill_id=bill.id).all()]
        expenses = [_expense_dict(e) for e in
                    s.query(BillExpense).filter_by(bill_id=bill.id).all()]
        txns = compute_settlement(participants, expenses)
        rows = {(r.from_name, r.to_name): r for r in
                s.query(BillSettlement).filter_by(bill_id=bill.id).all()}
        for t in txns:
            r = rows.get((t['from'], t['to']))
            if (r is None or r.status != 'confirmed'
                    or roundCents(r.amount or 0) != roundCents(t['amount'])):
                return False
        bill.closed_at = datetime.utcnow()
        bill.closed_by = actor
        s.commit()
    return True


def _dict_for(bill, s):
    participants = s.query(BillParticipant).filter_by(bill_id=bill.id).all()
    expenses = (s.query(BillExpense).filter_by(bill_id=bill.id)
                .order_by(BillExpense.created_at).all())
    out = _bill_dict(bill, participants, expenses)
    return out
