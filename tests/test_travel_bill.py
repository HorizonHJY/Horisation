"""Travel plan expenses: a plan carries a bill, and the two die together.

Run:  python -m pytest tests/test_travel_bill.py -q
The database is a temp SQLite file; the session check is faked.
"""

import os
import sys

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, bill_controller, bill_db, market_db, travel_db, travel_controller   # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')

    # Two modules share one SQLite file in production (each opens its own
    # engine on _data/market.db). Point both at the same temp file here.
    for mod in (travel_db, bill_db):
        monkeypatch.setattr(mod, 'engine', engine)
        monkeypatch.setattr(mod, 'Session', sessionmaker(bind=engine))

    travel_db.init_travel_db()
    bill_db.init_bill_db()
    # bill_members / plan members read display names with a raw join on the
    # user table, which lives in market_db; give the temp file that table
    # too (empty is fine: the code falls back to the username).
    market_db.User.__table__.create(engine)

    users = {'tok-a': {'username': 'alice', 'role': 'user'},
             'tok-b': {'username': 'bob', 'role': 'user'}}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    # alice and bob are friends here; nobody else exists.
    accounts = {u['username']: {'username': u['username'], 'display_name': u['username'].title()}
                for u in users.values()}
    monkeypatch.setattr('Backend.Controller.market_db.are_friends', lambda a, b: a != b)
    monkeypatch.setattr('Backend.Controller.market_db.db_display_name', lambda u: accounts[u]['display_name'])
    monkeypatch.setattr('Backend.Controller.market_db.db_get_user', accounts.get)

    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(travel_controller.travel_bp)
    app.register_blueprint(bill_controller.bill_bp)
    c = app.test_client()
    with c.session_transaction() as s:
        s['session_token'] = 'tok-a'
    return c


def make_plan(c, name='Kyoto'):
    d = c.post('/api/travel/plans', json={'name': name}).get_json()
    assert d['ok'], d
    return d['plan']


def test_a_new_plan_comes_with_a_bill_that_opens_on_the_same_id(client):
    plan = make_plan(client)
    assert plan['bill_id'] == plan['id'], 'one code should open both'

    d = client.get(f"/api/travel/plans/{plan['id']}/bill").get_json()
    assert d['ok'], d
    # The creator was put on the trip by default.
    assert d['bill']['participants'] == ['alice']
    assert d['bill']['expenses'] == []


def test_expenses_and_participants_are_reachable_through_the_plan(client):
    plan = make_plan(client)
    pid = plan['id']

    d = client.post(f'/api/bill/bills/{pid}/participants/friend', json={'usernames': ['bob']}).get_json()
    assert d['ok'] and 'Bob' in d['bill']['participants']

    d = client.post(f'/api/travel/plans/{pid}/bill/expenses', json={
        'desc': '拉面', 'amount': 30, 'paidBy': 'alice', 'splitAmong': ['alice', 'Bob'],
    }).get_json()
    assert d['ok'], d
    assert d['expense']['amount'] == 30
    assert len(d['bill']['expenses']) == 1

    # The same bill is visible through the bill API too — one row, two doors.
    d2 = client.get(f'/api/travel/plans/{pid}/bill').get_json()
    assert len(d2['bill']['expenses']) == 1


def test_deleting_the_plan_takes_the_bill_with_it(client):
    plan = make_plan(client)
    pid = plan['id']
    client.post(f'/api/travel/plans/{pid}/bill/expenses', json={
        'desc': 'taxi', 'amount': 12, 'paidBy': 'alice', 'splitAmong': ['alice'],
    })

    d = client.delete(f'/api/travel/plans/{pid}').get_json()
    assert d['ok'], d

    assert travel_db.get_plan(pid) is None
    assert bill_db.get_bill(pid) is None, 'no orphan bill should survive the plan'


def test_a_plan_from_before_the_feature_gets_its_bill_on_first_visit(client):
    """An old plan has bill_id = NULL; opening Expenses mints one and records it."""
    with travel_db.Session() as s:
        s.add(travel_db.TravelPlan(id='OLD123', name='Old Trip', created_by='alice', num_days=2))
        s.commit()

    d = client.get('/api/travel/plans/OLD123/bill').get_json()
    assert d['ok'], d
    assert d['bill']['id'] == 'OLD123'
    assert d['bill']['participants'] == ['alice']

    # The backfill is written down, so the next read is a plain lookup.
    assert travel_db.bill_id_for('OLD123') == 'OLD123'


def test_the_creator_default_is_not_duplicated(client):
    plan = make_plan(client)
    pid = plan['id']
    client.get(f'/api/travel/plans/{pid}/bill')
    d = client.get(f'/api/travel/plans/{pid}/bill').get_json()
    assert d['bill']['participants'].count('alice') == 1


def test_a_bad_expense_is_rejected(client):
    pid = make_plan(client)['id']
    d = client.post(f'/api/travel/plans/{pid}/bill/expenses', json={
        'desc': '', 'amount': 5, 'paidBy': 'alice', 'splitAmong': ['alice'],
    })
    assert d.status_code == 400
    d = client.post(f'/api/travel/plans/{pid}/bill/expenses', json={
        'desc': 'x', 'amount': 0, 'paidBy': 'alice', 'splitAmong': ['alice'],
    })
    assert d.status_code == 400


# ── One list of people for a trip and its bill ───────────────────────────────

def as_user(c, token):
    with c.session_transaction() as s:
        s['session_token'] = token


def rows(c, pid):
    return {r['username'] or r['display_name']: r for r in
            c.get(f'/api/travel/plans/{pid}/bill').get_json()['bill']['members_view']}


def my_trips(c):
    return [p['id'] for p in c.get('/api/travel/my').get_json()['plans']]


def test_a_friend_added_to_the_members_has_the_trip_at_once(client):
    pid = make_plan(client)['id']
    client.post(f'/api/bill/bills/{pid}/participants/friend', json={'usernames': ['bob']})
    as_user(client, 'tok-b')
    assert my_trips(client) == [pid]
    # Not the creator: may not rename or remove anybody else, may leave.
    assert client.delete(f'/api/bill/bills/{pid}/members/alice').status_code == 403
    assert client.delete(f'/api/bill/bills/{pid}/members/bob').status_code == 200
    assert my_trips(client) == []
    assert set(rows(client, pid)) == {'alice'}


def test_somebody_who_saved_the_trip_is_a_member_and_can_be_split_with(client):
    pid = make_plan(client)['id']
    as_user(client, 'tok-b')
    client.post(f'/api/travel/plans/{pid}/save', json={})
    assert rows(client, pid)['bob']['participant_name'] is None
    as_user(client, 'tok-a')
    d = client.post(f'/api/bill/bills/{pid}/participants/friend', json={'usernames': ['bob']}).get_json()
    assert [a['username'] for a in d['added']] == ['bob']
    assert rows(client, pid)['bob']['participant_name'] == 'Bob'
    # The creator removes them from the trip as well.
    assert client.delete(f'/api/bill/bills/{pid}/members/bob').status_code == 200
    as_user(client, 'tok-b')
    assert my_trips(client) == []


def test_removing_people_the_old_way_is_gone(client):
    """It asked nobody whether they may."""
    pid = make_plan(client)['id']
    as_user(client, 'tok-b')
    client.delete(f'/api/travel/plans/{pid}/bill/participants/alice')
    assert 'alice' in client.get(f'/api/travel/plans/{pid}/bill').get_json()['bill']['participants']
    assert client.delete(f'/api/bill/bills/{pid}/participants/alice').status_code == 403


# ── Where a trip goes ────────────────────────────────────────────────────────

def test_a_trip_says_where_it_goes_and_can_be_changed(client):
    d = client.post('/api/travel/plans', json={'name': 'Fujian', 'country': 'CN', 'city': ' 福建 '}).get_json()
    pid = d['plan']['id']
    where = lambda: tuple(client.get(f'/api/travel/plans/{pid}').get_json()['plan'][k]   # noqa: E731
                          for k in ('name', 'country', 'city'))
    assert where() == ('Fujian', 'CN', '福建')
    put = lambda **body: client.put(f'/api/travel/plans/{pid}', json=body)   # noqa: E731
    assert put(name='Texas', country='US', city='Texas').status_code == 200
    assert where() == ('Texas', 'US', 'Texas')
    assert put(num_days=2).status_code == 200
    assert where() == ('Texas', 'US', 'Texas'), 'left alone when not mentioned'
    for body, code in (({'country': 'US', 'city': 'Chicago'}, 'GUIDE_STATE_REQUIRED'),
                       ({'country': 'EG', 'city': 'Cairo'}, 'GUIDE_COUNTRY_REQUIRED'),
                       ({'country': '', 'city': 'Cairo'}, 'GUIDE_COUNTRY_REQUIRED'),
                       ({'country': 'JP', 'city': 'x' * 61}, 'GUIDE_TEXT_TOO_LONG')):
        r = put(name='no', **body)
        assert (r.status_code, r.get_json()['code']) == (400, code)
    assert where() == ('Texas', 'US', 'Texas')
    put(country='', city='')
    assert where() == ('Texas', '', '')
    assert put(country='', city='Cairo').status_code == 400, 'a city needs its country'


def test_an_older_database_gains_the_place_once(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/old.db')
    monkeypatch.setattr(travel_db, 'engine', engine)
    monkeypatch.setattr(travel_db, 'Session', sessionmaker(bind=engine))
    with engine.begin() as c:
        c.exec_driver_sql('create table travel_plans (id varchar(10) primary key, name text not null, '
                          'created_by varchar(64) not null, num_days integer not null, created_at datetime, bill_id varchar(10))')
        c.exec_driver_sql("insert into travel_plans values ('AAA', 'Hot springs', 'alice', 4, null, 'AAA'), "
                          "('BBB', 'Other', 'alice', 1, null, 'BBB')")
    from Backend.Controller import travel_guide_db
    travel_guide_db.init_guides()
    with travel_db.Session() as s:
        s.add(travel_guide_db.TravelGuide(id='g' * 16, plan_id='AAA', author='alice', title='t', country='US',
                                          city='Arkansas', city_key='arkansas', num_days=4, entries='[]'))
        s.commit()
    travel_db.init_travel_db()
    place = lambda pid: tuple(travel_db.get_plan(pid)[k] for k in ('country', 'city'))   # noqa: E731
    with engine.begin() as c:
        c.exec_driver_sql('create table user (username text, display_name text, avatar_url text)')
    assert (place('AAA'), place('BBB')) == (('US', 'Arkansas'), ('', ''))
    travel_db.update_plan('AAA', place=('', ''))
    travel_db.init_travel_db()
    assert place('AAA') == ('', ''), 'a cleared place does not come back at the next start'
