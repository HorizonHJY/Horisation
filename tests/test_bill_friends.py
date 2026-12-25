"""Bill members picked from the friend list.

Adding a friend to a bill does two things at once: it writes a participant
(the name the ledger splits on) and a member (the account that may open the
ledger). This file pins what may be handed out that way and what may not.

Run:  python -m pytest tests/test_bill_friends.py -q
The database is a temp SQLite file holding both the bill tables and the real
`user` table, with real rows read through the real `market_db` accessors. Only
the session check and the friend graph are faked — stubbing out `db_get_user`
is what hid the fact that its serializer substitutes the username for a blank
display name, so the fallback under test never fired in production.
"""

import os
import sys
from datetime import datetime

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import (auth_controller, bill_controller, bill_db,  # noqa: E402
                                friends_controller, market_db)


# alice and bob are friends; carol is a real account nobody is friends with;
# dave does not exist at all. Display names are deliberately unlike the
# usernames so a leak is visible in an assertion. `mute` and `silent` have
# never set one, which is the case this file exists for.
ACCOUNTS = {
    'alice':  {'username': 'alice',  'display_name': 'Alice Wang'},
    'bob':    {'username': 'bob',    'display_name': 'Bob Smith'},
    'carol':  {'username': 'carol',  'display_name': 'Carol Tan'},
    'mute':   {'username': 'mute',   'display_name': ''},
    'silent': {'username': 'silent', 'display_name': ''},
}
FRIENDS = {('alice', 'bob'), ('alice', 'mute'), ('alice', 'silent')}


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')
    monkeypatch.setattr(bill_db, 'engine', engine)
    monkeypatch.setattr(bill_db, 'Session', sessionmaker(bind=engine))
    bill_db.init_bill_db()
    # The accounts are real rows in market_db's own `user` table, pointed at
    # the same temp file: bill_members reads display names with a raw join on
    # it, and the route's name lookup must go through the real accessors or
    # the test proves nothing about what production stores.
    market_db.User.__table__.create(engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    with market_db.Session() as s:
        for account in ACCOUNTS.values():
            s.add(market_db.User(username=account['username'], password='x',
                                 role='user', email='',
                                 display_name=account['display_name']))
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
    assert d['bill']['participants'] == ['Alice Wang', 'Bob Smith']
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
    neutral fallback and the account appears only in the member list.

    This runs against a real `user` row whose display_name is really blank,
    which is the only way to catch the serializer substitution below."""
    bill = make_bill(client)
    d = add_friend(client, bill['id'], 'mute').get_json()
    assert d['ok'], d
    assert d['participant'] == bill_controller.PARTICIPANT_FALLBACK_NAME
    assert d['participant'] == 'Member'      # matches i18n common.member
    assert d['bill']['participants'] == ['Alice Wang', 'Member']
    assert 'mute' not in d['bill']['participants']
    # Access is still granted; only the rendered name changed.
    assert members_of(bill['id']) == ['mute']


def test_the_name_is_read_from_the_accessor_that_has_no_login_fallback(client):
    """Pins the reason the route may not take the name off `db_get_user`.

    `_user_to_dict` serialises `display_name` as `display_name or username`,
    so the dict says 'mute' for an account whose stored name is empty. Any
    fallback written against that dict is dead code. `db_display_name` reads
    the column, which is what makes the neutral label above reachable."""
    assert market_db.db_get_user('mute')['display_name'] == 'mute'   # the trap
    assert market_db.db_display_name('mute') == ''                   # the truth
    assert market_db.db_display_name('bob') == 'Bob Smith'


# ── Rejections ────────────────────────────────────────────────────────────────

def test_a_non_friend_is_rejected_and_nothing_is_written(client):
    bill = make_bill(client)

    r = add_friend(client, bill['id'], 'carol')      # a real account, not a friend
    assert r.status_code == 400
    assert bill_db.get_bill(bill['id'])['participants'] == ['Alice Wang']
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
    assert bill_db.get_bill(bill['id'])['participants'] == ['Alice Wang']


# ── Idempotency ───────────────────────────────────────────────────────────────

def test_adding_the_same_friend_twice_changes_nothing(client):
    bill = make_bill(client)
    first  = add_friend(client, bill['id'], 'bob').get_json()
    second = add_friend(client, bill['id'], 'bob').get_json()
    assert first['ok'] and second['ok']
    assert second['bill']['participants'] == ['Alice Wang', 'Bob Smith']
    assert members_of(bill['id']) == ['bob']


def test_re_adding_a_nameless_friend_is_still_a_no_op(client):
    """The collision guard below must not turn R6 into a 409 for the person
    who is already on the ledger under the neutral label."""
    bill = make_bill(client)
    assert add_friend(client, bill['id'], 'mute').status_code == 200
    second = add_friend(client, bill['id'], 'mute')
    assert second.status_code == 200
    assert second.get_json()['bill']['participants'] == ['Alice Wang', 'Member']
    assert members_of(bill['id']) == ['mute']


# ── Collisions ────────────────────────────────────────────────────────

def test_a_second_nameless_friend_is_refused_rather_than_merged(client):
    """Participants are keyed by name, so a second blank-name account would
    land on the same 'Member' row and pool two people's balances. Money is
    worth a 409: the ledger stays as it was and nothing is written."""
    bill = make_bill(client)
    assert add_friend(client, bill['id'], 'mute').status_code == 200

    r = add_friend(client, bill['id'], 'silent')
    assert r.status_code == 409
    assert r.get_json()['code'] == 'PARTICIPANT_NAME_TAKEN'
    # Neither the participant row nor the access grant moved.
    assert bill_db.get_bill(bill['id'])['participants'] == ['Alice Wang', 'Member']
    assert members_of(bill['id']) == ['mute']


def test_a_nameless_friend_is_fine_once_the_other_has_a_name(client):
    """The 409 is about the one shared label, not about blank names: give
    either account a display name and both fit on the ledger."""
    bill = make_bill(client)
    assert add_friend(client, bill['id'], 'mute').status_code == 200
    with market_db.Session() as s:
        s.query(market_db.User).filter_by(username='silent').first().display_name = 'Sil'
        s.commit()

    assert add_friend(client, bill['id'], 'silent').status_code == 200
    assert sorted(bill_db.get_bill(bill['id'])['participants']) == ['Alice Wang', 'Member', 'Sil']
    assert sorted(members_of(bill['id'])) == ['mute', 'silent']


def test_a_hand_typed_member_row_also_blocks_the_neutral_label(client):
    """A participant typed by hand carries no account, so the route cannot
    tell it apart from the nameless friend's row; refusing is the safe read."""
    bill = make_bill(client)
    client.post(f"/api/bill/bills/{bill['id']}/participants", json={'name': 'Member'})

    assert add_friend(client, bill['id'], 'mute').status_code == 409
    assert members_of(bill['id']) == []


def test_a_friend_already_entered_by_hand_is_linked_not_duplicated(client):
    """The manual input may already hold the same name; linking must not
    produce a second participant and split the person's balance in two."""
    bill = make_bill(client)
    client.post(f"/api/bill/bills/{bill['id']}/participants", json={'name': 'Bob Smith'})

    d = add_friend(client, bill['id'], 'bob').get_json()
    assert d['bill']['participants'] == ['Alice Wang', 'Bob Smith']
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
    assert sorted(participants) == ['Alice Wang', 'Bob Smith', 'Member']
    for account in ACCOUNTS:
        assert not any(account in p for p in participants), f'{account} leaked'
    # The accounts themselves are still linked, just not named in the ledger.
    assert sorted(members_of(bill['id'])) == ['bob', 'mute']


def test_the_picker_payload_carries_the_stored_name_not_the_login(client, monkeypatch):
    """The list the picker renders is the other half of the same leak.

    `/api/friends/list` still ships `display_name` through the legacy
    serializer, which substitutes the username, because the Friends and
    Profile screens render it with no fallback of their own. `display_name_raw`
    is the stored name — blank when there is none — so the picker can show the
    neutral label instead of a login. Both fields are asserted here: the
    legacy one on purpose, so a future change to it is a deliberate one.
    """
    market_db.Base.metadata.create_all(bill_db.engine)
    monkeypatch.setattr(market_db, 'get_friends', lambda me: ['bob', 'mute'])
    monkeypatch.setattr(market_db, 'has_contact_access', lambda me, other: False)
    client.application.register_blueprint(friends_controller.friends_bp)

    friends = {f['username']: f for f in
               client.get('/api/friends/list').get_json()['friends']}
    assert friends['bob']['display_name_raw'] == 'Bob Smith'
    assert friends['mute']['display_name_raw'] == ''        # what the picker reads
    assert friends['mute']['display_name'] == 'mute'        # the legacy fallback


def test_the_route_does_not_read_an_account_from_the_path(client):
    """The username arrives in the body. A path segment is only ever a name
    to delete, so a traversal-shaped id cannot reach the friend check."""
    bill = make_bill(client)
    r = client.post(f"/api/bill/bills/{bill['id']}/participants/friend",
                    json={'username': '../../bob'})
    assert r.status_code == 400
    assert members_of(bill['id']) == []


# ── Several at once ───────────────────────────────────────────────────────────

def add_friends(c, bill_id, *usernames):
    return c.post(f'/api/bill/bills/{bill_id}/participants/friend',
                  json={'usernames': list(usernames)})


def rename_account(username, display_name):
    with market_db.Session() as s:
        s.query(market_db.User).filter_by(username=username).one().display_name = display_name
        s.commit()


def test_several_friends_go_in_with_one_request(client):
    bill = make_bill(client)
    r = add_friends(client, bill['id'], 'bob', 'mute')
    assert r.status_code == 200
    d = r.get_json()
    assert d['ok'] and d['failed'] == []
    assert d['added'] == [{'username': 'bob', 'participant': 'Bob Smith'},
                          {'username': 'mute', 'participant': 'Member'}]
    assert d['bill']['participants'] == ['Alice Wang', 'Bob Smith', 'Member']
    assert sorted(members_of(bill['id'])) == ['bob', 'mute']


def test_one_taken_name_is_reported_and_the_others_still_go_in(client):
    """silent and mute both read as the neutral label, so the second one
    cannot be added; bob, after them in the list, still is."""
    bill = make_bill(client)
    d = add_friends(client, bill['id'], 'mute', 'silent', 'bob').get_json()
    assert d['ok'], d
    assert [a['username'] for a in d['added']] == ['mute', 'bob']
    assert d['failed'] == [{'username': 'silent', 'name': 'Member',
                            'code': 'PARTICIPANT_NAME_TAKEN'}]
    assert sorted(members_of(bill['id'])) == ['bob', 'mute'], 'refused means no access either'


def test_a_friend_named_like_the_creator_is_not_pooled_into_them(client):
    """The creator is always on the ledger now, so a friend with the same
    display name would otherwise land on the creator's balance."""
    rename_account('bob', 'Alice Wang')
    bill = make_bill(client)
    d = add_friends(client, bill['id'], 'bob', 'mute').get_json()
    assert [f['username'] for f in d['failed']] == ['bob']
    assert [a['username'] for a in d['added']] == ['mute']
    assert members_of(bill['id']) == ['mute']
    assert add_friend(client, bill['id'], 'bob').status_code == 409


def test_a_non_friend_in_the_batch_is_refused_without_naming_them(client):
    bill = make_bill(client)
    d = add_friends(client, bill['id'], 'carol', 'dave', 'alice', 'bob').get_json()
    assert [a['username'] for a in d['added']] == ['bob']
    assert d['failed'] == [{'username': u, 'name': None, 'code': 'NOT_A_FRIEND'}
                           for u in ('carol', 'dave', 'alice')]
    assert members_of(bill['id']) == ['bob']


def test_a_repeated_or_already_added_friend_is_added_once(client):
    bill = make_bill(client)
    add_friends(client, bill['id'], 'bob', 'bob')
    rename_account('bob', 'Robert')            # still the same person
    d = add_friends(client, bill['id'], 'bob').get_json()
    assert d['added'] == [{'username': 'bob', 'participant': 'Bob Smith'}]
    assert d['bill']['participants'] == ['Alice Wang', 'Bob Smith']
    assert members_of(bill['id']) == ['bob']


@pytest.mark.parametrize('usernames', [[], ['  '], 'bob', [1], None, ['x'] * 1 + [str(i) for i in range(100)]])
def test_a_malformed_batch_is_rejected(client, usernames):
    bill = make_bill(client)
    r = client.post(f"/api/bill/bills/{bill['id']}/participants/friend",
                    json={'usernames': usernames})
    assert r.status_code == 400
    assert members_of(bill['id']) == []


def test_a_batch_on_a_missing_or_closed_ledger_writes_nothing(client):
    assert add_friends(client, 'NOPE12', 'bob').status_code == 404
    bill = make_bill(client)
    with bill_db.Session() as s:
        s.get(bill_db.Bill, bill['id']).closed_at = datetime.utcnow()
        s.commit()
    assert add_friends(client, bill['id'], 'bob').status_code == 409
    assert members_of(bill['id']) == []
