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
    __tablename__ = 'bill_participants'
    id      = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    bill_id = Column(String(10), nullable=False, index=True)
    name    = Column(String(64), nullable=False)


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

    Keyed by the pair, not by a snapshot id: if the expenses change, the pair's
    amount no longer matches and the row is cleared, so an old confirmation can
    never bless a new number."""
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
            # Old rows predate categories; 其他 is the honest answer.
            c.execute(text("UPDATE bill_expenses SET category = '其他' WHERE category IS NULL OR category = ''"))
            c.commit()
            # Old rows get the day they were recorded; nobody has to re-enter them.
            c.execute(text("UPDATE bill_expenses SET spent_at = date(created_at) WHERE spent_at IS NULL"))
            c.commit()
            # Legacy bills predate bill_members: their people were free-text
            # names in bill_participants. Link the ones that match a real
            # account (username or display name) so old ledgers show members.
            c.execute(text('''
                INSERT OR IGNORE INTO bill_members (bill_id, username, added_at)
                SELECT bp.bill_id, u.username, datetime('now')
                FROM bill_participants bp
                JOIN user u ON (lower(u.username) = lower(bp.name) OR lower(u.display_name) = lower(bp.name))
                JOIN bill_splits b ON b.id = bp.bill_id
                WHERE u.username <> b.created_by
            '''))
            c.commit()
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
    with Session() as s:
        for _ in range(10):
            bid = _gen_bill_id()
            if not s.get(Bill, bid):
                break
        bill = Bill(id=bid, name=name, created_by=username)
        s.add(bill)
        s.commit()
        s.refresh(bill)
        return _bill_dict(bill)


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
    add_participant(plan_id, username)
    return get_bill(plan_id)


def bill_members(bill_id):
    """Accounts that can open this bill: the creator plus everyone who joined
    from a share link. Display names come from the user table."""
    from sqlalchemy import text
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return []
        owner = s.execute(
            text('select coalesce(display_name, username), avatar_url from user where username = :u'),
            {'u': bill.created_by}).fetchone()
        out = [{'username': bill.created_by,
                'display_name': (owner[0] if owner else bill.created_by),
                'avatar_url': (owner[1] if owner and len(owner) > 1 else '/avatars/fox.svg'),
                'is_owner': True}]
        rows = s.execute(
            text('select bm.username, coalesce(u.display_name, bm.username), u.avatar_url '
                 'from bill_members bm left join user u on u.username = bm.username '
                 'where bm.bill_id = :b order by bm.added_at'),
            {'b': bill.id}).fetchall()
        seen = {out[0]['username']}
        for username, display, avatar in rows:
            if username in seen:
                continue
            seen.add(username)
            out.append({'username': username, 'display_name': display or username,
                        'avatar_url': avatar or '/avatars/fox.svg', 'is_owner': False})
        return out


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
                s.commit()
        return get_bill(bill.id)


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

def add_participant(bill_id, name):
    with Session() as s:
        bill = s.get(Bill, bill_id.upper())
        if not bill:
            return False
        existing = s.query(BillParticipant).filter_by(bill_id=bill_id.upper(), name=name).first()
        if existing:
            return True  # already there
        p = BillParticipant(bill_id=bill_id.upper(), name=name)
        s.add(p)
        s.commit()
        return True


def remove_participant(bill_id, name):
    with Session() as s:
        s.query(BillParticipant).filter_by(bill_id=bill_id.upper(), name=name).delete()
        s.commit()
        return True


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
# and "who confirmed" are stored, keyed by the pair, and discarded whenever the
# amount behind that pair changes.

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
    creditors = sorted([(n, round(b, 2)) for n, b in net.items() if b > 0.01],
                       key=lambda x: -x[1])
    debtors = sorted([(n, round(b, 2)) for n, b in net.items() if b < -0.01],
                     key=lambda x: x[1])
    txns = []
    ci = di = 0
    while ci < len(creditors) and di < len(debtors):
        cname, cbal = creditors[ci]
        dname, dbal = debtors[di]
        transfer = min(cbal, -dbal)
        txns.append({'from': dname, 'to': cname, 'amount': round(transfer, 2)})
        cbal -= transfer
        dbal += transfer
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
        if amt is None or abs((r.amount or 0) - amt) > 0.005:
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


def _user_for_name(name):
    """The account behind a participant name, if one exists."""
    with Session() as s:
        row = s.execute(text(
            "select username from user "
            "where lower(username) = lower(:n) or lower(display_name) = lower(:n) limit 1"
        ), {'n': name}).fetchone()
    return row[0] if row else None


def _may_act(actor, name, bill):
    """A real account acts only for itself. Free-text names (妈妈, a colleague
    with no account) fall to the ledger's creator, or nobody could ever move
    them. The creator has no blanket power: a linked account must click."""
    owner = _user_for_name(name)
    if owner:
        return owner == actor
    return bill['created_by'] == actor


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
                    or abs((r.amount or 0) - t['amount']) > 0.005):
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
