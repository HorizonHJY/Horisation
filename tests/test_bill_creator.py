"""The creator of a bill is one of the people it splits between.

New bills get the creator's row when they are made. Bills from before get it
from a start-up backfill, and that backfill may not move anybody's money or
decide that a hand-typed name is the creator.

Run:  python -m pytest tests/test_bill_creator.py -q
"""

import pytest
from sqlalchemy import text

from Backend.Controller import bill_db, market_db
from tests.test_bill_members_table import (add_expense, add_friend, add_guest,  # noqa: F401
                                           client, close, make_bill, members_of, view)


def rows(bill_id):
    with bill_db.Session() as s:
        return [(p.name, p.username) for p in
                s.query(bill_db.BillParticipant).filter_by(bill_id=bill_id)]


def make_old(bill_id, *drop):
    """Back to how the bill looked before creators were added."""
    with bill_db.Session() as s:
        s.query(bill_db.BillParticipant).filter(
            bill_db.BillParticipant.bill_id == bill_id,
            bill_db.BillParticipant.name.in_(drop or ['Alice Wang'])).delete()
        s.commit()


def insert_row(bill_id, name, username=None):
    with bill_db.Session() as s:
        s.add(bill_db.BillParticipant(bill_id=bill_id, name=name, username=username))
        s.commit()


def ledger(bill_id):
    b = bill_db.get_bill(bill_id)
    with bill_db.Session() as s:
        stored = sorted((r.from_name, r.to_name, r.amount, r.status, r.confirmed_at)
                        for r in s.query(bill_db.BillSettlement).filter_by(bill_id=bill_id))
    return b['expenses'], b['settlements'], stored


# ── New bills ─────────────────────────────────────────────────────────────────

def test_a_new_bill_starts_with_its_creator(client):
    bill = make_bill(client)
    assert bill['participants'] == ['Alice Wang']
    assert rows(bill['id']) == [('Alice Wang', 'alice')]
    # The reply is enough to draw the table without a second request.
    assert [(r['username'], r['participant_name'], r['ledger_name'])
            for r in bill['members_view']] == [('alice', 'Alice Wang', None)]


def test_a_creator_without_a_display_name_never_shows_the_login(client):
    with market_db.Session() as s:
        s.query(market_db.User).filter_by(username='alice').one().display_name = '  '
        s.commit()
    assert make_bill(client)['participants'] == ['Member']


# ── Old bills ─────────────────────────────────────────────────────────────────

def old_bill_with_money(c):
    bill_id = make_bill(c)['id']
    add_friend(c, bill_id, 'bob')
    add_guest(c, bill_id, 'Ann')
    make_old(bill_id)
    add_expense(c, bill_id, 'Dinner', 90, 'Bob Smith', ['Bob Smith', 'Ann'])
    c.post(f'/api/bill/bills/{bill_id}/settlements/mark',
           json={'from': 'Ann', 'to': 'Bob Smith'})
    c.post(f'/api/bill/bills/{bill_id}/settlements/confirm',
           json={'from': 'Ann', 'to': 'Bob Smith'})
    return bill_id


@pytest.mark.parametrize('closed', [False, True])
def test_the_backfill_adds_the_creator_and_moves_no_money(client, closed):
    bill_id = old_bill_with_money(client)
    if closed:
        close(bill_id)
    before = ledger(bill_id)
    assert before[1][0]['status'] == 'confirmed'

    bill_db.init_bill_db()
    assert rows(bill_id) == [('Bob Smith', 'bob'), ('Ann', None), ('Alice Wang', 'alice')]
    assert ledger(bill_id) == before


def test_restarting_does_not_add_the_creator_twice(client):
    bill_id = old_bill_with_money(client)
    for _ in range(3):
        bill_db.init_bill_db()
    assert [u for _, u in rows(bill_id)].count('alice') == 1


def test_a_guest_with_the_creators_name_is_not_merged(client):
    """It may be the creator, it may be somebody else. The guest keeps the
    name and the money; the creator comes in under a numbered name. The guest
    must survive later restarts too, when the name matching runs again."""
    bill_id = make_bill(client)['id']
    make_old(bill_id)
    insert_row(bill_id, 'alice wang')
    insert_row(bill_id, 'Ann')
    add_expense(client, bill_id, 'Taxi', 40, 'alice wang', ['alice wang', 'Ann'])
    before = ledger(bill_id)

    for _ in range(2):
        bill_db.init_bill_db()
        assert rows(bill_id) == [('alice wang', None), ('Ann', None), ('Alice Wang (2)', 'alice')]
        assert ledger(bill_id) == before
    table = view(bill_id)
    assert [(r['kind'], r['display_name'], r['participant_name'], r['ledger_name'])
            for r in table] == [
        ('account', 'Alice Wang', 'Alice Wang (2)', 'Alice Wang (2)'),
        ('guest', 'alice wang', 'alice wang', None),
        ('guest', 'Ann', 'Ann', None)]


def test_a_name_only_an_old_expense_mentions_is_not_brought_back(client):
    """An expense may name somebody whose row is gone; the settlement leaves
    them out. Adding the creator under that exact name would let them back in
    and change who owes what."""
    bill_id = make_bill(client)['id']
    add_guest(client, bill_id, 'Ann')
    add_guest(client, bill_id, 'Bea')
    add_expense(client, bill_id, 'Hotel', 90, 'Ann', ['Alice Wang', 'Ann', 'Bea'])
    make_old(bill_id)
    before = ledger(bill_id)

    bill_db.init_bill_db()
    assert ('Alice Wang (2)', 'alice') in rows(bill_id)
    assert ledger(bill_id) == before


def test_a_same_named_member_does_not_inherit_the_guest(client):
    """Creator, member and guest all read "Alice Wang". Giving the creator a
    row of their own must not make the member the only candidate left for the
    guest's money."""
    with market_db.Session() as s:
        s.query(market_db.User).filter_by(username='bob').one().display_name = 'Alice Wang'
        s.commit()
    bill_id = make_bill(client)['id']
    make_old(bill_id)
    insert_row(bill_id, 'Alice Wang')
    add_expense(client, bill_id, 'Taxi', 90, 'Alice Wang', ['Alice Wang'])
    bill_db.add_bill_member(bill_id, 'bob')

    for _ in range(2):
        bill_db.init_bill_db()
        assert rows(bill_id) == [('Alice Wang', None), ('Alice Wang (2)', 'alice')]


def test_a_profile_renamed_later_says_which_name_the_ledger_uses(client):
    bill_id = make_bill(client)['id']
    with market_db.Session() as s:
        s.query(market_db.User).filter_by(username='alice').one().display_name = 'Al'
        s.commit()
    assert [(r['display_name'], r['ledger_name']) for r in view(bill_id)] == [('Al', 'Alice Wang')]


def test_a_login_used_as_a_travel_name_is_never_offered_for_display(client):
    bill_db.create_bill_for_plan('TRIP22', 'Kyoto', 'alice')
    assert [(r['participant_name'], r['ledger_name']) for r in view('TRIP22')] == [('alice', None)]


@pytest.mark.parametrize('among', ['not json', '5', 'null', '[1]', '[["a"]]'])
def test_an_unreadable_expense_skips_that_bill_and_no_other(client, among):
    broken, fine = make_bill(client)['id'], make_bill(client)['id']
    for b in (broken, fine):
        make_old(b)
    with bill_db.engine.connect() as c:
        c.execute(text("insert into bill_expenses (id, bill_id, desc, amount, paid_by, split_among) "
                       "values ('x', :b, 'd', 1, 'Ann', :among)"), {'b': broken, 'among': among})
        c.commit()
    bill_db.init_bill_db()
    assert rows(broken) == []
    assert rows(fine) == [('Alice Wang', 'alice')]


def test_a_creator_taken_off_a_trip_stays_off(client):
    """Travel bills always started with their creator, and the trip page lets
    people remove them. A restart must not undo that."""
    with bill_db.engine.connect() as c:
        c.execute(text('create table travel_plans (id text, bill_id text, created_by text)'))
        c.commit()
    trip, bill = make_bill(client)['id'], make_bill(client)['id']
    with bill_db.engine.connect() as c:
        c.execute(text('insert into travel_plans values (:b, :b, :u)'), {'b': trip, 'u': 'alice'})
        c.commit()
    make_old(trip)
    make_old(bill)
    bill_db.init_bill_db()
    assert rows(trip) == []
    assert rows(bill) == [('Alice Wang', 'alice')]


def test_the_creators_row_never_opens_the_bill_to_a_namesake(client):
    """A bill with no member rows reads as legacy, and legacy names are
    matched to accounts. The creator's own row is not such a name, even after
    they change their display name and somebody else takes the old one."""
    bill_id = make_bill(client)['id']
    with market_db.Session() as s:
        s.query(market_db.User).filter_by(username='alice').one().display_name = 'Al'
        s.query(market_db.User).filter_by(username='carol').one().display_name = 'Alice Wang'
        s.commit()
    bill_db.init_bill_db()
    assert members_of(bill_id) == []
