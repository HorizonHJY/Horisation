"""The member table: one list of accounts and guests, and what editing it does.

A bill splits money between *names*. The table in front of it mixes two very
different things under those names — accounts that can open the ledger, and
guests who are only a label in it — so this file pins which operations are
allowed on which kind, and that none of them can quietly move somebody's
money or their access.

Run:  python3 -m pytest tests/test_bill_members_table.py -q
Like test_bill_friends.py, the database is a temp SQLite file holding the bill
tables *and* the real `user` table, read through the real `market_db`
accessors; only the session check and the friend graph are faked.
"""

import os
import sys
from datetime import datetime

import pytest
from flask import Flask
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import (auth_controller, bill_controller, bill_db,  # noqa: E402
                                market_db)

ACCOUNTS = {
    'alice': {'username': 'alice', 'display_name': 'Alice Wang', 'avatar_url': None},
    'bob':   {'username': 'bob',   'display_name': 'Bob Smith',  'avatar_url': '/avatars/owl.svg'},
    'carol': {'username': 'carol', 'display_name': 'Carol Tan',  'avatar_url': None},
}
FRIENDS = {('alice', 'bob'), ('alice', 'carol')}


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')
    monkeypatch.setattr(bill_db, 'engine', engine)
    monkeypatch.setattr(bill_db, 'Session', sessionmaker(bind=engine))
    market_db.User.__table__.create(engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    bill_db.init_bill_db()
    with market_db.Session() as s:
        for a in ACCOUNTS.values():
            s.add(market_db.User(username=a['username'], password='x', role='user',
                                 email='', display_name=a['display_name'],
                                 avatar_url=a['avatar_url']))
        s.commit()

    users = {'tok-a': {'username': 'alice', 'role': 'user'},
             'tok-b': {'username': 'bob', 'role': 'user'}}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    monkeypatch.setattr('Backend.Controller.market_db.are_friends',
                        lambda a, b: tuple(sorted((a, b))) in
                        {tuple(sorted(p)) for p in FRIENDS})

    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(bill_controller.bill_bp)
    c = app.test_client()
    with c.session_transaction() as s:
        s['session_token'] = 'tok-a'
    return c


def make_bill(c, name='Dinner'):
    d = c.post('/api/bill/bills', json={'name': name}).get_json()
    assert d['ok'], d
    return d['bill']


def add_friend(c, bill_id, username):
    return c.post(f'/api/bill/bills/{bill_id}/participants/friend',
                  json={'username': username})


def add_guest(c, bill_id, name):
    return c.post(f'/api/bill/bills/{bill_id}/participants', json={'name': name})


def rename(c, bill_id, old, new):
    return c.patch(f'/api/bill/bills/{bill_id}/participants/{old}', json={'name': new})


def drop(c, bill_id, name):
    return c.delete(f'/api/bill/bills/{bill_id}/participants/{name}')


def view(bill_id):
    return bill_db.get_bill(bill_id)['members_view']


def members_of(bill_id):
    with bill_db.Session() as s:
        return sorted(m.username for m in
                      s.query(bill_db.BillMember).filter_by(bill_id=bill_id).all())


def add_expense(c, bill_id, desc, amount, paid_by, among):
    r = c.post(f'/api/bill/bills/{bill_id}/expenses',
               json={'desc': desc, 'amount': amount, 'paidBy': paid_by, 'splitAmong': among})
    assert r.status_code == 201, r.get_json()
    return r.get_json()['expense']


def close(bill_id, by='alice'):
    with bill_db.Session() as s:
        row = s.get(bill_db.Bill, bill_id)
        row.closed_at, row.closed_by = datetime.utcnow(), by
        s.commit()


# ── One table ─────────────────────────────────────────────────────────────────

def test_the_table_is_accounts_then_guests(client):
    """The two halves are not interchangeable, so the order is not cosmetic:
    an account row carries ledger access and a profile, a guest row carries a
    name. Accounts first, owner at the top, each half alphabetical."""
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Zoe Guest')
    add_guest(client, bill['id'], 'Ann Guest')
    assert add_friend(client, bill['id'], 'bob').status_code == 200

    rows = view(bill['id'])
    assert [(r['kind'], r['display_name']) for r in rows] == [
        ('account', 'Alice Wang'),      # the creator
        ('account', 'Bob Smith'),
        ('guest',   'Ann Guest'),
        ('guest',   'Zoe Guest'),
    ]
    assert [r['is_owner'] for r in rows] == [True, False, False, False]


def test_an_account_row_carries_its_profile_picture_and_split_key(client):
    bill = make_bill(client)
    add_friend(client, bill['id'], 'bob')

    bob = next(r for r in view(bill['id']) if r['username'] == 'bob')
    assert bob['kind'] == 'account'
    assert bob['avatar_url'] == '/avatars/owl.svg'
    assert bob['display_name'] == 'Bob Smith'
    # The name the expenses and the settlement split on.
    assert bob['participant_name'] == 'Bob Smith'
    # Named by the profile, not by this ledger; removable because not the creator.
    assert bob['can_rename'] is False and bob['can_delete'] is True


def test_the_creator_has_a_picture_even_with_no_avatar_set(client):
    bill = make_bill(client)
    owner = view(bill['id'])[0]
    assert owner['avatar_url'] == '/avatars/fox.svg'
    assert owner['can_delete'] is False


def test_an_account_that_only_joined_has_no_split_key_yet(client):
    """Opening a share link grants access without putting anybody on the
    ledger. The row still belongs in the table — they can open the book — but
    it has no name for the expenses to split on until they are added."""
    bill = make_bill(client)
    with client.session_transaction() as s:
        s['session_token'] = 'tok-b'
    client.post(f"/api/bill/bills/{bill['id']}/join", json={})

    bob = next(r for r in view(bill['id']) if r['username'] == 'bob')
    assert bob['kind'] == 'account'
    assert bob['participant_name'] is None
    assert bill_db.get_bill(bill['id'])['participants'] == []


def test_a_guest_row_is_a_name_and_nothing_else(client):
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Taxi Driver')

    guest = next(r for r in view(bill['id']) if r['kind'] == 'guest')
    assert guest['username'] is None
    assert guest['display_name'] == guest['participant_name'] == 'Taxi Driver'
    assert guest['can_rename'] is True and guest['can_delete'] is True


def test_the_table_never_renders_a_login(client):
    """`username` is in the payload because the profile link needs it; no
    label may be built from it. A blank display name reads as the neutral
    fallback instead."""
    bill = make_bill(client)
    with market_db.Session() as s:
        s.query(market_db.User).filter_by(username='carol').first().display_name = ''
        s.commit()
    add_friend(client, bill['id'], 'carol')

    for row in view(bill['id']):
        label = f"{row['display_name']} {row['participant_name'] or ''}"
        for account in ACCOUNTS:
            assert account not in label, f'{account} leaked as a label'
    carol = next(r for r in view(bill['id']) if r['username'] == 'carol')
    assert carol['display_name'] == bill_controller.PARTICIPANT_FALLBACK_NAME
    # The legacy `members` list is the same list of people and used to hand
    # back the login here, because `coalesce` only catches NULL and a blank
    # display name is the empty string.
    legacy = {m['username']: m['display_name']
              for m in bill_db.get_bill(bill['id'])['members']}
    assert legacy['carol'] == bill_controller.PARTICIPANT_FALLBACK_NAME


# ── Guest avatars ─────────────────────────────────────────────────────────────

def test_a_guest_avatar_is_the_same_picture_on_every_read(client):
    """A random pick would give the same person a different face each reload."""
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Taxi Driver')
    first = view(bill['id'])[-1]['avatar_url']
    assert first == view(bill['id'])[-1]['avatar_url']
    assert first == bill_db.guest_avatar('Taxi Driver')
    assert first.rsplit('/', 1)[1] in bill_db.GUEST_AVATARS


def test_the_guest_avatar_follows_the_name(client):
    """Derived from the name, so it is stable — and so a rename moves it."""
    assert bill_db.guest_avatar('Ann') != bill_db.guest_avatar('Bea')
    assert bill_db.guest_avatar('') in [f'/avatars/{a}' for a in bill_db.GUEST_AVATARS]
    assert bill_db.guest_avatar('小明') == bill_db.guest_avatar('小明')


# ── Rename ────────────────────────────────────────────────────────────────────

def test_renaming_a_guest_carries_their_expenses_with_them(client):
    """The ledger splits on names. A rename that moved only the member row
    would orphan the expenses and silently change who owes what."""
    bill = make_bill(client)
    for name in ('Ann', 'Bea', 'Cal'):
        add_guest(client, bill['id'], name)
    add_expense(client, bill['id'], 'Taxi', 30, 'Ann', ['Ann', 'Bea', 'Cal'])
    add_expense(client, bill['id'], 'Beer', 12, 'Bea', ['Ann', 'Bea'])
    before = bill_db.get_bill(bill['id'])['settlements']

    r = rename(client, bill['id'], 'Ann', 'Annie')
    assert r.status_code == 200, r.get_json()

    after = r.get_json()['bill']
    assert sorted(after['participants']) == ['Annie', 'Bea', 'Cal']
    assert [e['paidBy'] for e in after['expenses']] == ['Annie', 'Bea']
    assert after['expenses'][0]['splitAmong'] == ['Annie', 'Bea', 'Cal']
    assert after['expenses'][1]['splitAmong'] == ['Annie', 'Bea']
    assert 'Ann' not in [n for e in after['expenses']
                        for n in [e['paidBy'], *e['splitAmong']]]
    # Same money, same direction, only the label moved.
    assert ([(t['amount'], t['status']) for t in after['settlements']]
            == [(t['amount'], t['status']) for t in before])
    assert {t['from'] for t in after['settlements']} <= {'Annie', 'Bea', 'Cal'}


def test_a_rename_moves_the_transfer_somebody_already_marked(client):
    """Settlement state is keyed by the pair of names. Losing it on a rename
    would ask for a payment that has already been made."""
    bill = make_bill(client)
    for name in ('Ann', 'Bea'):
        add_guest(client, bill['id'], name)
    add_expense(client, bill['id'], 'Taxi', 30, 'Ann', ['Ann', 'Bea'])
    pair = bill_db.get_bill(bill['id'])['settlements'][0]
    assert client.post(f"/api/bill/bills/{bill['id']}/settlements/mark",
                       json={'from': pair['from'], 'to': pair['to']}).status_code == 200

    assert rename(client, bill['id'], pair['from'], 'Renamed').status_code == 200
    moved = bill_db.get_bill(bill['id'])['settlements']
    assert [(t['from'], t['to'], t['status']) for t in moved] == [
        ('Renamed', pair['to'], 'pending')]


def test_the_guest_avatar_moves_with_the_new_name(client):
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Ann')
    assert rename(client, bill['id'], 'Ann', 'Annie').status_code == 200
    assert view(bill['id'])[-1]['avatar_url'] == bill_db.guest_avatar('Annie')


def test_a_name_another_row_already_uses_is_refused(client):
    """Participants are keyed by name, so a merge would pool two balances."""
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Ann')
    add_guest(client, bill['id'], 'Bea')

    r = rename(client, bill['id'], 'Ann', 'Bea')
    assert r.status_code == 409
    assert r.get_json()['code'] == 'PARTICIPANT_NAME_TAKEN'
    assert sorted(bill_db.get_bill(bill['id'])['participants']) == ['Ann', 'Bea']


def test_a_guest_may_not_take_an_account_members_name(client):
    """The same refusal from the other half of the table: the ledger would
    render the guest and the account as one person."""
    bill = make_bill(client)
    add_friend(client, bill['id'], 'bob')
    add_guest(client, bill['id'], 'Ann')

    r = rename(client, bill['id'], 'Ann', 'bob smith')
    assert r.status_code == 409
    assert r.get_json()['code'] == 'PARTICIPANT_NAME_TAKEN'


def test_fixing_the_capitalisation_of_a_name_is_allowed(client):
    """The collision check must not block a row from editing itself."""
    bill = make_bill(client)
    add_guest(client, bill['id'], 'ann')
    assert rename(client, bill['id'], 'ann', 'Ann').status_code == 200
    assert bill_db.get_bill(bill['id'])['participants'] == ['Ann']


def test_an_account_member_is_named_by_its_profile(client):
    """A ledger-only alias would make one person read as two across the app."""
    bill = make_bill(client)
    add_friend(client, bill['id'], 'bob')

    r = rename(client, bill['id'], 'Bob Smith', 'Bobby')
    assert r.status_code == 409
    assert r.get_json()['code'] == 'ACCOUNT_NAME_READONLY'
    assert bill_db.get_bill(bill['id'])['participants'] == ['Bob Smith']


def test_a_blank_rename_is_rejected(client):
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Ann')
    assert rename(client, bill['id'], 'Ann', '   ').status_code == 400
    assert bill_db.get_bill(bill['id'])['participants'] == ['Ann']


def test_renaming_somebody_who_is_not_here_is_a_404(client):
    bill = make_bill(client)
    assert rename(client, bill['id'], 'Nobody', 'Somebody').status_code == 404
    assert rename(client, 'NOPE12', 'Nobody', 'Somebody').status_code == 404


def test_a_closed_ledger_cannot_be_renamed(client):
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Ann')
    close(bill['id'])
    assert rename(client, bill['id'], 'Ann', 'Annie').status_code == 409
    assert bill_db.get_bill(bill['id'])['participants'] == ['Ann']


# ── Delete ────────────────────────────────────────────────────────────────────

def test_deleting_a_guest_removes_the_row(client):
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Ann')
    assert drop(client, bill['id'], 'Ann').status_code == 200
    assert bill_db.get_bill(bill['id'])['participants'] == []
    assert [r['kind'] for r in view(bill['id'])] == ['account']


def test_deleting_an_account_also_takes_its_access(client):
    """Horizon's call: the table says who is on this bill, so a row removed
    from it must stop being able to open the bill. Anything else makes the
    table a lie."""
    bill = make_bill(client)
    add_friend(client, bill['id'], 'bob')
    assert members_of(bill['id']) == ['bob']

    assert drop(client, bill['id'], 'Bob Smith').status_code == 200
    assert members_of(bill['id']) == []
    assert bill_db.get_bill(bill['id'])['participants'] == []
    # And it is gone from bob's own list, not merely hidden on this screen.
    with client.session_transaction() as s:
        s['session_token'] = 'tok-b'
    assert client.get('/api/bill/my').get_json()['bills'] == []


def test_deleting_an_account_that_only_joined_revokes_access(client):
    """No participant row to delete, but the access is the point."""
    bill = make_bill(client)
    with client.session_transaction() as s:
        s['session_token'] = 'tok-b'
    client.post(f"/api/bill/bills/{bill['id']}/join", json={})
    with client.session_transaction() as s:
        s['session_token'] = 'tok-a'

    assert drop(client, bill['id'], 'Bob Smith').status_code == 200
    assert members_of(bill['id']) == []
    assert [r['username'] for r in view(bill['id'])] == ['alice']


def test_the_creator_cannot_be_removed(client):
    """The bill is theirs; `bill_splits.created_by` has nowhere to go."""
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Alice Wang')   # the owner's own ledger row

    r = drop(client, bill['id'], 'Alice Wang')
    assert r.status_code == 403
    assert r.get_json()['code'] == 'MEMBER_IS_OWNER'
    assert bill_db.get_bill(bill['id'])['participants'] == ['Alice Wang']


def test_somebody_an_expense_points_at_is_refused(client):
    """Dropping the name would re-split that money between whoever is left."""
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Ann')
    add_guest(client, bill['id'], 'Bea')
    add_expense(client, bill['id'], 'Taxi', 30, 'Ann', ['Ann', 'Bea'])

    for name in ('Ann', 'Bea'):
        r = drop(client, bill['id'], name)
        assert r.status_code == 409, name
        assert r.get_json()['code'] == 'PARTICIPANT_IN_USE'
    assert sorted(bill_db.get_bill(bill['id'])['participants']) == ['Ann', 'Bea']


def test_an_account_an_expense_points_at_keeps_its_access(client):
    """The refusal has to be atomic: a 409 that had already revoked access
    would leave the person named in the ledger but locked out of it."""
    bill = make_bill(client)
    add_friend(client, bill['id'], 'bob')
    add_guest(client, bill['id'], 'Ann')
    add_expense(client, bill['id'], 'Taxi', 30, 'Bob Smith', ['Bob Smith', 'Ann'])

    assert drop(client, bill['id'], 'Bob Smith').status_code == 409
    assert members_of(bill['id']) == ['bob']
    assert 'Bob Smith' in bill_db.get_bill(bill['id'])['participants']


def test_deleting_somebody_already_gone_is_not_an_error(client):
    """The caller asked for a state that already holds."""
    bill = make_bill(client)
    assert drop(client, bill['id'], 'Ghost').status_code == 200


def test_a_closed_ledger_keeps_its_members(client):
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Ann')
    close(bill['id'])
    assert drop(client, bill['id'], 'Ann').status_code == 409
    assert bill_db.get_bill(bill['id'])['participants'] == ['Ann']


def test_a_deleted_guest_takes_their_stale_transfers_with_them(client):
    bill = make_bill(client)
    for name in ('Ann', 'Bea'):
        add_guest(client, bill['id'], name)
    add_expense(client, bill['id'], 'Taxi', 30, 'Ann', ['Ann', 'Bea'])
    pair = bill_db.get_bill(bill['id'])['settlements'][0]
    client.post(f"/api/bill/bills/{bill['id']}/settlements/mark",
                json={'from': pair['from'], 'to': pair['to']})
    # Remove the expense first, so the name is free to go.
    expense = bill_db.get_bill(bill['id'])['expenses'][0]
    client.delete(f"/api/bill/bills/{bill['id']}/expenses/{expense['id']}")

    assert drop(client, bill['id'], pair['from']).status_code == 200
    with bill_db.Session() as s:
        assert s.query(bill_db.BillSettlement).filter_by(bill_id=bill['id']).all() == []


# ── The account link ──────────────────────────────────────────────────────────

def test_a_friend_add_records_the_account_behind_the_name(client):
    """Without the link the table has to guess an account from a label, and
    two people may legitimately render as the same string."""
    bill = make_bill(client)
    add_friend(client, bill['id'], 'bob')
    with bill_db.Session() as s:
        rows = s.query(bill_db.BillParticipant).filter_by(bill_id=bill['id']).all()
    assert [(r.name, r.username) for r in rows] == [('Bob Smith', 'bob')]


def test_a_hand_typed_name_stays_a_guest(client):
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Taxi Driver')
    with bill_db.Session() as s:
        row = s.query(bill_db.BillParticipant).filter_by(bill_id=bill['id']).one()
    assert row.username is None


def test_a_hand_typed_name_is_linked_when_the_account_arrives(client):
    """The manual input may already hold the name; linking it beats a second
    row that would split one person's balance in two."""
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Bob Smith')
    add_friend(client, bill['id'], 'bob')

    rows = view(bill['id'])
    assert [r['kind'] for r in rows] == ['account', 'account']
    assert next(r for r in rows if r['username'] == 'bob')['participant_name'] == 'Bob Smith'
    assert bill_db.get_bill(bill['id'])['participants'] == ['Bob Smith']


def test_a_legacy_row_is_linked_to_the_account_it_already_stood_for(client):
    """Bills written before the column: the backfill links a name only when
    exactly one account *on that bill* renders as it. The migration is
    re-entrant, so this is also what a restart does."""
    bill = make_bill(client)
    add_friend(client, bill['id'], 'bob')
    with bill_db.Session() as s:
        s.query(bill_db.BillParticipant).filter_by(bill_id=bill['id']).one().username = None
        s.commit()

    bill_db.init_bill_db()
    with bill_db.Session() as s:
        assert s.query(bill_db.BillParticipant).filter_by(bill_id=bill['id']).one().username == 'bob'


def test_a_guest_named_after_a_real_person_does_not_hand_them_the_ledger(client):
    """The legacy migration links a bare name to the account that answers to
    it, which is right for a bill written before member rows existed and
    wrong for a guest somebody typed today. A ledger that already has member
    rows is today's, so its names stay names: typing a friend's display name
    into the guest field must not grant that friend access on the next
    restart, and must not promote the row to an account."""
    bill = make_bill(client)
    add_friend(client, bill['id'], 'bob')          # makes this a modern ledger
    add_guest(client, bill['id'], 'Carol Tan')     # a real account's name

    bill_db.init_bill_db()
    assert members_of(bill['id']) == ['bob']
    assert [(r['kind'], r['display_name']) for r in view(bill['id'])] == [
        ('account', 'Alice Wang'), ('account', 'Bob Smith'), ('guest', 'Carol Tan')]


def test_a_legacy_ledger_still_gets_its_member_rows_back(client):
    """The other side of that guard: a bill with no member row at all really
    does predate them, and its people must keep the bill in their list."""
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Bob Smith')

    bill_db.init_bill_db()
    assert members_of(bill['id']) == ['bob']
    assert [r['kind'] for r in view(bill['id'])] == ['account', 'account']


def test_a_shared_display_name_is_too_ambiguous_to_link(client):
    """A name two accounts answer to is proof of neither."""
    with market_db.Session() as s:
        s.add(market_db.User(username='carol2', password='x', role='user',
                             email='', display_name='Carol Tan'))
        s.commit()
    bill = make_bill(client)
    add_guest(client, bill['id'], 'Carol Tan')

    bill_db.init_bill_db()
    assert members_of(bill['id']) == []
    assert [r['kind'] for r in view(bill['id'])] == ['account', 'guest']


def test_the_migration_is_additive_on_a_database_that_predates_the_column(client):
    """The column is added to a live table, not created with it."""
    with bill_db.engine.connect() as c:
        c.execute(text('ALTER TABLE bill_participants RENAME TO old_participants'))
        c.execute(text('CREATE TABLE bill_participants ('
                       'id VARCHAR(36) PRIMARY KEY, bill_id VARCHAR(10), name VARCHAR(64))'))
        c.commit()
        bill_db.init_bill_db()
        cols = [r[1] for r in c.execute(text('PRAGMA table_info(bill_participants)')).fetchall()]
    assert 'username' in cols
    bill = make_bill(client)
    assert add_guest(client, bill['id'], 'Ann').status_code == 200
    assert bill_db.get_bill(bill['id'])['participants'] == ['Ann']


def test_delete_guest_matching_renamed_account_preserves_access(client):
    bill_id = make_bill(client)['id']
    add_friend(client, bill_id, 'bob')
    add_guest(client, bill_id, 'Jamie')
    with market_db.Session() as s:
        s.query(market_db.User).filter_by(username='bob').one().display_name = 'Jamie'
        s.commit()

    assert drop(client, bill_id, 'Jamie').status_code == 200
    assert members_of(bill_id) == ['bob']
    assert bill_db.get_bill(bill_id)['participants'] == ['Bob Smith']
