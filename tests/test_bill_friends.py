"""Bill members picked from the friend list.

Adding a friend to a bill does two things at once: it writes a participant
(the name the ledger splits on) and a member (the account that may open the
ledger). This file pins what may be handed out that way and what may not.

Run:  python -m pytest tests/test_bill_friends.py -q
The database is a temp SQLite file; the session check and the friend graph
are faked.
"""

import os
import sys
from datetime import datetime

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, bill_controller, bill_db, market_db  # noqa: E402


# alice and bob are friends; carol is a real account nobody is friends with;
# dave does not exist at all. Display names are deliberately unlike the
# usernames so a leak is visible in an assertion.
ACCOUNTS = {
    'alice': {'username': 'alice', 'display_name': 'Alice Wang'},
    'bob':   {'username': 'bob',   'display_name': 'Bob Smith'},
    'carol': {'username': 'carol', 'display_name': 'Carol Tan'},
    'mute':  {'username': 'mute',  'display_name': ''},
}
FRIENDS = {('alice', 'bob'), ('alice', 'mute')}


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')
    monkeypatch.setattr(bill_db, 'engine', engine)
    monkeypatch.setattr(bill_db, 'Session', sessionmaker(bind=engine))
    bill_db.init_bill_db()
    # bill_members reads display names with a raw join on the user table,
    # which market_db owns; the temp file needs that table to exist.
    market_db.User.__table__.create(engine)

    users = {'tok-a': {'username': 'alice', 'role': 'user'},
             'tok-b': {'username': 'bob', 'role': 'user'}}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    monkeypatch.setattr('Backend.Controller.market_db.db_get_user', ACCOUNTS.get)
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


def members_of(bill_id):
    with bill_db.Session() as s:
        return [m.username for m in
                s.query(bill_db.BillMember).filter_by(bill_id=bill_id).all()]


def add_friend(c, bill_id, username):
    return c.post(f'/api/bill/bills/{bill_id}/participants/friend',
                  json={'username': username})


# ── The happy path ────────────────────────────────────────────────────────────

def test_a_friend_becomes_both_a_participant_and_a_member(client):
    bill = make_bill(client)

    r = add_friend(client, bill['id'], 'bob')
    assert r.status_code == 200
    d = r.get_json()
    assert d['ok'], d

    # The ledger splits on the display name, not the login.
    assert d['participant'] == 'Bob Smith'
    assert d['bill']['participants'] == ['Bob Smith']
    # And the account may now open the ledger from its own list.
    assert members_of(bill['id']) == ['bob']


def test_the_added_friend_sees_the_bill_in_their_own_list(client):
    """The whole point of writing bill_members: access, not just a name."""
    bill = make_bill(client)
    assert add_friend(client, bill['id'], 'bob').status_code == 200

    with client.session_transaction() as s:
        s['session_token'] = 'tok-b'          # now browsing as bob
    d = client.get('/api/bill/my').get_json()
    assert [b['id'] for b in d['bills']] == [bill['id']]


def test_a_friend_without_a_display_name_gets_a_neutral_label(client):
    """A blank display name is not an excuse to publish the login: the ledger
    is rendered to everyone on the bill, so the participant reads as the
    neutral fallback and the account appears only in the member list."""
    bill = make_bill(client)
    d = add_friend(client, bill['id'], 'mute').get_json()
    assert d['ok'], d
    assert d['participant'] == bill_controller.PARTICIPANT_FALLBACK_NAME
    assert d['participant'] == 'Member'      # matches i18n common.member
    assert d['bill']['participants'] == ['Member']
    assert 'mute' not in d['bill']['participants']
    # Access is still granted; only the rendered name changed.
    assert members_of(bill['id']) == ['mute']


# ── Rejections ────────────────────────────────────────────────────────────────

def test_a_non_friend_is_rejected_and_nothing_is_written(client):
    bill = make_bill(client)

    r = add_friend(client, bill['id'], 'carol')      # a real account, not a friend
    assert r.status_code == 400
    assert bill_db.get_bill(bill['id'])['participants'] == []
    assert members_of(bill['id']) == []


def test_an_unknown_account_is_rejected(client):
    bill = make_bill(client)
    assert add_friend(client, bill['id'], 'dave').status_code == 400
    assert members_of(bill['id']) == []


def test_a_blank_or_missing_username_is_rejected(client):
    bill = make_bill(client)
    assert add_friend(client, bill['id'], '   ').status_code == 400
    assert client.post(f"/api/bill/bills/{bill['id']}/participants/friend",
                       json={}).status_code == 400
    assert members_of(bill['id']) == []


def test_the_caller_cannot_add_themselves_this_way(client):
    """Joining is the self path; this route only ever adds somebody else."""
    bill = make_bill(client)
    assert add_friend(client, bill['id'], 'alice').status_code == 400
    assert members_of(bill['id']) == []


def test_a_missing_bill_is_a_404(client):
    assert add_friend(client, 'NOPE12', 'bob').status_code == 404


def test_a_closed_ledger_rejects_new_friends(client):
    bill = make_bill(client)
    with bill_db.Session() as s:
        row = s.get(bill_db.Bill, bill['id'])
        row.closed_at = datetime.utcnow()
        row.closed_by = 'alice'
        s.commit()

    r = add_friend(client, bill['id'], 'bob')
    assert r.status_code == 409
    assert members_of(bill['id']) == []
    assert bill_db.get_bill(bill['id'])['participants'] == []


# ── Idempotency ───────────────────────────────────────────────────────────────

def test_adding_the_same_friend_twice_changes_nothing(client):
    bill = make_bill(client)
    first  = add_friend(client, bill['id'], 'bob').get_json()
    second = add_friend(client, bill['id'], 'bob').get_json()
    assert first['ok'] and second['ok']
    assert second['bill']['participants'] == ['Bob Smith']
    assert members_of(bill['id']) == ['bob']


def test_a_friend_already_entered_by_hand_is_linked_not_duplicated(client):
    """The manual input may already hold the same name; linking must not
    produce a second participant and split the person's balance in two."""
    bill = make_bill(client)
    client.post(f"/api/bill/bills/{bill['id']}/participants", json={'name': 'Bob Smith'})

    d = add_friend(client, bill['id'], 'bob').get_json()
    assert d['bill']['participants'] == ['Bob Smith']
    assert members_of(bill['id']) == ['bob'], 'the hand-typed name gained account access'


# ── Privacy ───────────────────────────────────────────────────────────────────

def test_the_participant_list_never_carries_a_username(client):
    """`members` carries usernames on purpose (profile links need them);
    the participant list, which is what the ledger renders everywhere, must
    only ever carry display names — including for the account that has none,
    which is the case that used to publish the login."""
    bill = make_bill(client)
    add_friend(client, bill['id'], 'bob')
    add_friend(client, bill['id'], 'mute')

    participants = bill_db.get_bill(bill['id'])['participants']
    assert sorted(participants) == ['Bob Smith', 'Member']
    for account in ACCOUNTS:
        assert not any(account in p for p in participants), f'{account} leaked'
    # The accounts themselves are still linked, just not named in the ledger.
    assert sorted(members_of(bill['id'])) == ['bob', 'mute']


def test_the_route_does_not_read_an_account_from_the_path(client):
    """The username arrives in the body. A path segment is only ever a name
    to delete, so a traversal-shaped id cannot reach the friend check."""
    bill = make_bill(client)
    r = client.post(f"/api/bill/bills/{bill['id']}/participants/friend",
                    json={'username': '../../bob'})
    assert r.status_code == 400
    assert members_of(bill['id']) == []
