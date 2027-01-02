"""Inviting friends onto a bill: who may send, what the card tells, and what
saying yes does.

Run:  python -m pytest tests/test_bill_invites.py -q
Real bills and a real friend graph in a temp SQLite file; only the session
check and the socket are faked.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Controller import (auth_controller, bill_controller, bill_db, friends_socket, market_db,   # noqa: E402
                                moderation_db)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """ann is friends with bob and cat (who never set a name); eve is a stranger.
    site(user) is a signed-in browser."""
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    for db in (market_db, moderation_db, bill_db):
        monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    monkeypatch.setattr(bill_db, 'engine', engine)
    for base in (market_db.Base, moderation_db.Base):
        base.metadata.create_all(engine)
    bill_db.init_bill_db()
    with market_db.Session() as s:
        s.add_all(market_db.User(username=u, password='x', role='user', display_name=name, lang=lang)
                  for u, name, lang in (('ann', 'Ann', 'en'), ('bob', 'Bob', 'zh'), ('cat', '', 'en'), ('eve', 'Eve', 'en')))
        s.add_all(market_db.Friendship(user_a='ann', user_b=u) for u in ('bob', 'cat'))
        s.commit()
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda tok: {'username': tok, 'display_name': tok.title()})
    pushed = []
    monkeypatch.setattr(friends_socket.socketio, 'emit', lambda *a, **kw: None)
    monkeypatch.setattr(friends_socket, '_push_if_offline', lambda to, p, **kw: pushed.append((to, p['body'])))
    app = Flask(__name__)
    app.secret_key = 't'
    app.register_blueprint(bill_controller.bill_bp)

    def browser(user):
        http = app.test_client()
        with http.session_transaction() as session:
            session['session_token'] = user
        return http
    browser.pushed = pushed
    yield browser
    engine.dispose()


@pytest.fixture
def bill(site):
    """Ann's bill, with one 120.50 hotpot on it."""
    made = site('ann').post('/api/bill/bills', json={'name': 'Chicago 火锅'}).get_json()['bill']
    bill_db.add_expense(made['id'], 'Hotpot', 120.5, 'Ann', ['Ann'])
    return made['id']


def ask(site, who, bill, *to):
    r = site(who).post(f'/api/bill/bills/{bill}/invites', json={'to': list(to)})
    return r.status_code, r.get_json().get('code')


def cards():
    with market_db.Session() as s:
        return [(m.sender, *{*m.room_key.split(':')} - {m.sender}, m.content) for m in s.query(market_db.PrivateChatMessage)]


def join(site, who, bill, **body):
    return site(who).post(f'/api/bill/bills/{bill}/join', json=body)


def names(bill):
    return bill_db.get_bill(bill)['participants']


def test_the_card_has_the_bills_name_and_no_money(site, bill):
    assert ask(site, 'ann', bill, 'bob', 'cat') == (200, None)
    sent = cards()
    assert [(a, b) for a, b, _ in sent] == [('ann', 'bob'), ('ann', 'cat')]
    for _, _, text in sent:
        assert text.startswith('[sys:bill_invite]')
        assert json.loads(text[len('[sys:bill_invite]'):]) == {'bill': bill, 'name': 'Chicago 火锅'}
    assert site.pushed == [('bob', '邀你加入账单「Chicago 火锅」'), ('cat', 'Invited you to the bill Chicago 火锅')]


def test_what_a_card_can_read(site, bill):
    def state(who):
        return site(who).get(f'/api/bill/bills/{bill}/invites').get_json()
    assert state('ann') == {'ok': True, 'closed': False, 'joined': True}
    assert state('bob') == {'ok': True, 'closed': False, 'joined': False}
    join(site, 'bob', bill, split=True)
    assert state('bob')['joined'] is True
    bill_db.close_bill(bill, 'ann')
    assert state('cat') == {'ok': True, 'closed': True, 'joined': False}
    r = site('bob').get('/api/bill/bills/NOPE00/invites')
    assert (r.status_code, r.get_json()['code']) == (404, 'BILL_NOT_FOUND')


def test_who_may_ask_whom(site, bill):
    assert ask(site, 'ann', 'NOPE00', 'bob') == (404, 'BILL_NOT_FOUND')
    assert ask(site, 'bob', bill, 'ann') == (403, 'NOT_ON_BILL')
    assert ask(site, 'ann', bill, 'bob', 'eve') == (403, 'NOT_FRIENDS')       # one stranger and nobody is asked
    bill_db.close_bill(bill, 'ann')
    assert ask(site, 'ann', bill, 'bob') == (409, 'BILL_CLOSED')
    assert cards() == []


@pytest.mark.parametrize('body', [None, [], {}, {'to': []}, {'to': 'bob'}, {'to': [1]}, {'to': ['bob'] * 13}])
def test_a_body_that_makes_no_sense(site, bill, body):
    r = site('ann').post(f'/api/bill/bills/{bill}/invites', json=body)
    assert (r.status_code, r.get_json()['code']) == (400, 'INVALID_FIELDS')


def test_a_friend_already_on_it_or_just_asked_gets_no_card(site, bill):
    join(site, 'cat', bill, split=True)
    for _ in range(2):
        assert ask(site, 'ann', bill, 'bob', 'cat') == (200, None)
    assert [to for _, to, _ in cards()] == ['bob']


def test_a_block_is_not_told(site, bill):
    moderation_db.block('bob', 'ann')
    assert ask(site, 'ann', bill, 'bob') == (200, None)
    assert cards() == []


def test_saying_yes_puts_me_on_the_split(site, bill):
    for _ in range(2):                                                       # a second tap changes nothing
        r = join(site, 'bob', bill, split=True)
        assert r.status_code == 200 and r.get_json()['bill']['id'] == bill
    assert names(bill) == ['Ann', 'Bob']
    assert join(site, 'cat', bill, split=True).status_code == 200
    assert len(names(bill)) == 3 and 'cat' not in names(bill)                 # a login is never a name on the bill
    assert bill in [b['id'] for b in site('bob').get('/api/bill/my').get_json()['bills']]
    assert bill_db.get_bill(bill)['expenses'][0]['splitAmong'] == ['Ann']    # what was there is not shared out again


def test_two_taps_at_once_put_me_on_the_split_once(site, bill):
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda _: join(site, 'bob', bill, split=True).status_code, range(8)))
    assert set(answers) == {200}
    assert bill_db.get_bill(bill)['participants'] == ['Ann', 'Bob']


def test_a_shared_link_still_gives_access_only(site, bill):
    assert join(site, 'bob', bill).status_code == 200
    assert names(bill) == ['Ann'] and bill_db.bill_gate(bill, 'bob')['joined']


def test_someone_elses_name_or_a_closed_bill_gives_access_only(site, bill):
    with market_db.Session() as s:
        s.query(market_db.User).filter_by(username='eve').update({'display_name': 'Ann'})
        s.commit()
    assert join(site, 'eve', bill, split=True).status_code == 200
    bill_db.close_bill(bill, 'ann')
    assert join(site, 'bob', bill, split=True).status_code == 200
    assert names(bill) == ['Ann']
    assert all(bill_db.bill_gate(bill, u)['joined'] for u in ('eve', 'bob'))


def test_a_bill_that_is_gone(site, bill):
    assert join(site, 'bob', 'NOPE00', split=True).status_code == 404
