"""Public trip link: who may turn it on, what a stranger can read, and what a
copy carries along.

Run:  python -m pytest tests/test_travel_share.py -q
Temp SQLite file; the session check is faked.
"""

import json
import os
import sqlite3
import sys

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, bill_db, market_db, travel_controller, travel_db   # noqa: E402
from Backend.Service.share_page import trip_page, with_preview   # noqa: E402

NAMES = ('alice', 'bob', 'carol')


@pytest.fixture
def app(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')
    for mod in (travel_db, bill_db):
        monkeypatch.setattr(mod, 'engine', engine)
        monkeypatch.setattr(mod, 'Session', sessionmaker(bind=engine))
    travel_db.init_travel_db()
    bill_db.init_bill_db()
    market_db.User.__table__.create(engine)
    users = {f'tok-{n}': {'username': n, 'role': 'user'} for n in NAMES}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(travel_controller.travel_bp)
    return app


def sign_in(app, name=None):
    c = app.test_client()
    if name:
        with c.session_transaction() as s:
            s['session_token'] = f'tok-{name}'
    return c


@pytest.fixture
def alice(app):
    return sign_in(app, 'alice')


@pytest.fixture
def bob(app):
    return sign_in(app, 'bob')


@pytest.fixture
def stranger(app):
    return sign_in(app)


@pytest.fixture
def trip(alice, bob):
    """Alice's two-day trip: carol-free, bob on it, one expense, one note."""
    pid = alice.post('/api/travel/plans', json={'name': 'Kyoto'}).get_json()['plan']['id']
    alice.put(f'/api/travel/plans/{pid}', json={'num_days': 2})
    for body in (
        {'day_number': 1, 'name': 'Lunch', 'type': 'lunch', 'time_start': '12:00', 'notes': 'booking SECRET-77'},
        {'day_number': 1, 'name': 'Temple', 'type': 'attraction', 'time_start': '09:00', 'time_end': '10:30',
         'address': '1 Temple Rd'},
        {'day_number': 1, 'name': 'Walk'},
        {'day_number': 2, 'name': 'Train', 'type': 'transport'},
        {'day_number': 5, 'name': 'Left over from a removed day'},
    ):
        assert alice.post(f'/api/travel/plans/{pid}/entries', json=body).status_code == 201
    assert bob.post(f'/api/travel/plans/{pid}/save').status_code == 200
    r = alice.post(f'/api/travel/plans/{pid}/bill/expenses', json={
        'desc': 'EXPENSE-ramen', 'amount': 4321, 'paidBy': 'alice', 'splitAmong': ['alice']})
    assert r.status_code == 201
    return pid


def share(c, pid, **body):
    r = c.put(f'/api/travel/plans/{pid}/share', json={'enabled': True, **body})
    assert r.status_code == 200, r.get_json()
    return r.get_json()['share']['code']


# ── Turning it on and off ─────────────────────────────────────────────────────

def test_a_plan_is_private_until_its_owner_shares_it(alice, stranger, trip):
    plan = alice.get(f'/api/travel/plans/{trip}').get_json()['plan']
    assert plan['share'] == {'code': None, 'show_notes': False} and plan['is_public'] is False
    assert stranger.get(f'/api/travel/shared/{trip}').status_code == 404, 'the plan id is not a share code'
    assert stranger.get('/api/travel/shared/None').status_code == 404

    code = share(alice, trip)
    assert len(code) == 20 and code != trip
    assert share(alice, trip) == code, 'turning it on twice keeps the link'
    assert stranger.get(f'/api/travel/shared/{code}').status_code == 200


def test_turning_it_off_kills_the_old_link_for_good(alice, stranger, bob, trip):
    old = share(alice, trip, show_notes=True)
    r = alice.put(f'/api/travel/plans/{trip}/share', json={'enabled': False})
    assert r.get_json()['share'] == {'code': None, 'show_notes': False}

    entry = alice.get(f'/api/travel/plans/{trip}').get_json()['plan']['entries'][0]['id']
    gone = stranger.get(f'/api/travel/shared/{old}')
    assert gone.status_code == 404 and gone.get_json()['code'] == 'SHARE_NOT_FOUND'
    assert bob.post(f'/api/travel/shared/{old}/copy').status_code == 404
    assert bob.post(f'/api/travel/shared/{old}/entries/{entry}/copy',
                    json={'plan_id': trip, 'day_number': 1}).status_code == 404

    new = share(alice, trip)
    assert new != old and stranger.get(f'/api/travel/shared/{old}').status_code == 404
    assert 'notes' not in stranger.get(f'/api/travel/shared/{new}').get_json()['plan']['entries'][0], \
        'notes start hidden again'


def test_deleting_the_plan_ends_the_link(alice, stranger, trip):
    code = share(alice, trip)
    assert alice.delete(f'/api/travel/plans/{trip}').status_code == 200
    assert stranger.get(f'/api/travel/shared/{code}').status_code == 404


def test_only_the_owner_can_share_and_only_the_owner_sees_the_code(app, alice, bob, stranger, trip):
    url = f'/api/travel/plans/{trip}/share'
    assert stranger.put(url, json={'enabled': True}).status_code == 401
    for c in (bob, sign_in(app, 'carol')):   # a member, and somebody who only knows the id
        r = c.put(url, json={'enabled': True})
        assert (r.status_code, r.get_json()['code']) == (403, 'NOT_PLAN_OWNER')
    code = share(alice, trip)
    assert bob.put(url, json={'enabled': False}).status_code == 403

    seen = bob.get(f'/api/travel/plans/{trip}').get_json()['plan']
    assert seen['is_public'] is True and 'share' not in seen
    assert code not in bob.get('/api/travel/my').get_data(as_text=True)


@pytest.mark.parametrize('body, code', [
    ([], 'INVALID_JSON'), ({}, 'BAD_SHARE_SETTING'), ({'enabled': 'yes'}, 'BAD_SHARE_SETTING'),
    ({'enabled': True, 'show_notes': 1}, 'BAD_SHARE_SETTING'),
])
def test_bad_share_requests_change_nothing(alice, trip, body, code):
    r = alice.put(f'/api/travel/plans/{trip}/share', json=body)
    assert (r.status_code, r.get_json()['code']) == (400, code)
    assert travel_db.share_state(trip)['code'] is None


# ── What a stranger can read ──────────────────────────────────────────────────

def test_the_public_view_is_an_allowlist_in_reading_order(alice, stranger, trip):
    r = stranger.get(f"/api/travel/shared/{share(alice, trip)}")
    assert r.headers['Cache-Control'] == 'no-store'
    body = r.get_json()
    assert set(body) == {'ok', 'plan'} and set(body['plan']) == {'name', 'num_days', 'shared_by', 'entries'}
    entries = body['plan']['entries']
    assert [(e['day_number'], e['name']) for e in entries] == \
        [(1, 'Temple'), (1, 'Lunch'), (1, 'Walk'), (2, 'Train')], 'by time, untimed last, no hidden days'
    for e in entries:
        assert set(e) == {'id', 'day_number', 'type', 'time_start', 'time_end', 'name', 'address'}

    text = r.get_data(as_text=True)
    for secret in (trip, 'alice', 'bob', 'SECRET-77', 'EXPENSE-ramen', '4321', 'bill', 'member', 'Left over'):
        assert secret not in text, secret


@pytest.mark.parametrize('stored, shown', [
    ('Mia Chen', 'Mia Chen'), ('  Mia  ', 'Mia'),
    # Signing up without one stores the username; that is not a display name.
    ('alice', None), (' ALICE ', None), ('', None), (None, None),
])
def test_the_sharer_shows_by_display_name_and_never_by_username(alice, stranger, trip, stored, shown):
    with travel_db.Session() as s:
        s.add(market_db.User(username='alice', password='x', role='user', display_name=stored))
        s.commit()
        s.execute(market_db.User.__table__.update().values(display_name=stored))
        s.commit()
    r = stranger.get(f'/api/travel/shared/{share(alice, trip)}')
    assert r.get_json()['plan']['shared_by'] == shown
    assert 'alice' not in r.get_data(as_text=True).lower()


def test_notes_follow_the_owners_switch(alice, stranger, trip):
    code = share(alice, trip, show_notes=True)
    notes = lambda: [e.get('notes', 'absent') for e in   # noqa: E731
                     stranger.get(f'/api/travel/shared/{code}').get_json()['plan']['entries']]
    assert notes() == [None, 'booking SECRET-77', None, None]
    assert share(alice, trip) == code and notes()[1] == 'booking SECRET-77', 'an unset switch stays as it was'
    assert share(alice, trip, show_notes=False) == code
    assert notes() == ['absent'] * 4


def test_the_share_code_cannot_edit_anything(alice, bob, trip):
    code = share(alice, trip)
    entry = alice.get(f'/api/travel/plans/{trip}').get_json()['plan']['entries'][0]['id']
    before = travel_db.get_plan(trip)
    for method, path, body in (
        ('get', f'plans/{code}', None), ('put', f'plans/{code}', {'name': 'x'}), ('delete', f'plans/{code}', None),
        ('post', f'plans/{code}/save', {}), ('post', f'plans/{code}/entries', {'name': 'x'}),
        ('put', f'plans/{code}/entries/{entry}', {'name': 'x'}), ('delete', f'plans/{code}/entries/{entry}', None),
        ('put', f'plans/{code}/entries/reorder', {'orders': [{'id': entry, 'display_order': 9}]}),
        ('get', f'plans/{code}/bill', None), ('put', f'plans/{code}/share', {'enabled': False}),
    ):
        assert getattr(bob, method)(f'/api/travel/{path}', json=body).status_code == 404, (method, path)
    for method in ('put', 'post', 'delete', 'patch'):
        assert getattr(bob, method)(f'/api/travel/shared/{code}', json={}).status_code == 405
    assert travel_db.get_plan(trip) == before


# ── Copying ───────────────────────────────────────────────────────────────────

def test_copying_needs_an_account(alice, stranger, trip):
    code = share(alice, trip)
    entry = stranger.get(f'/api/travel/shared/{code}').get_json()['plan']['entries'][0]['id']
    for path in ('copy', f'entries/{entry}/copy'):
        r = stranger.post(f'/api/travel/shared/{code}/{path}', json={'plan_id': trip, 'day_number': 1})
        assert (r.status_code, r.get_json()['code']) == (401, 'LOGIN_REQUIRED')


@pytest.mark.parametrize('show_notes', [False, True])
def test_a_whole_copy_is_the_readers_own_and_carries_only_the_itinerary(app, alice, trip, show_notes):
    code = share(alice, trip, show_notes=show_notes)
    before = travel_db.get_plan(trip)
    carol = sign_in(app, 'carol')
    r = carol.post(f'/api/travel/shared/{code}/copy')
    assert r.status_code == 201
    pid = r.get_json()['plan']['id']
    assert pid != trip

    plan = carol.get(f'/api/travel/plans/{pid}').get_json()['plan']
    assert (plan['name'], plan['num_days'], plan['created_by'], plan['is_owner']) == ('Kyoto', 2, 'carol', True)
    assert plan['is_public'] is False and [m['username'] for m in plan['members']] == ['carol']
    assert sorted(e['name'] for e in plan['entries']) == ['Lunch', 'Temple', 'Train', 'Walk']
    temple = next(e for e in plan['entries'] if e['name'] == 'Temple')
    assert (temple['type'], temple['time_start'], temple['time_end'], temple['address']) == \
        ('attraction', '09:00', '10:30', '1 Temple Rd')
    assert ('SECRET-77' in json.dumps(plan)) is show_notes
    assert not {e['id'] for e in plan['entries']} & {e['id'] for e in before['entries']}

    bill = carol.get(f'/api/travel/plans/{pid}/bill').get_json()['bill']
    assert bill['id'] == pid and bill['expenses'] == [] and bill['participants'] == ['carol']

    # Two separate trips from here on.
    carol.put(f"/api/travel/plans/{pid}/entries/{temple['id']}", json={'name': 'Changed'})
    assert travel_db.get_plan(trip) == before


def test_one_entry_goes_into_a_day_of_my_plan(app, alice, trip):
    code = share(alice, trip)
    carol = sign_in(app, 'carol')
    mine = carol.post('/api/travel/plans', json={'name': 'Mine'}).get_json()['plan']['id']
    lunch = next(e for e in carol.get(f'/api/travel/shared/{code}').get_json()['plan']['entries']
                 if e['name'] == 'Lunch')
    url = f"/api/travel/shared/{code}/entries/{lunch['id']}/copy"

    r = carol.post(url, json={'plan_id': mine, 'day_number': 1})
    assert r.status_code == 201
    got = r.get_json()['entry']
    assert (got['plan_id'], got['day_number'], got['name'], got['time_start']) == (mine, 1, 'Lunch', '12:00')
    assert got['notes'] is None and got['id'] != lunch['id']

    # One past the last day adds the day; further away does not.
    assert carol.post(url, json={'plan_id': mine, 'day_number': 3}).get_json()['code'] == 'BAD_DAY'
    assert carol.post(url, json={'plan_id': mine, 'day_number': 2}).status_code == 201
    assert travel_db.get_plan(mine)['num_days'] == 2
    for day in (0, -1, '1', True, None):
        assert carol.post(url, json={'plan_id': mine, 'day_number': day}).status_code == 400

    share(alice, trip, show_notes=True)
    assert carol.post(url, json={'plan_id': mine, 'day_number': 1}).get_json()['entry']['notes'] == 'booking SECRET-77'


def test_the_day_limit_holds(app, alice, trip):
    code = share(alice, trip)
    carol = sign_in(app, 'carol')
    mine = carol.post('/api/travel/plans', json={'name': 'Long'}).get_json()['plan']['id']
    carol.put(f'/api/travel/plans/{mine}', json={'num_days': travel_db.MAX_DAYS})
    entry = carol.get(f'/api/travel/shared/{code}').get_json()['plan']['entries'][0]['id']
    r = carol.post(f'/api/travel/shared/{code}/entries/{entry}/copy',
                   json={'plan_id': mine, 'day_number': travel_db.MAX_DAYS + 1})
    assert r.get_json()['code'] == 'BAD_DAY'


def test_an_added_entry_lands_after_a_dragged_day(alice, trip):
    code = share(alice, trip)
    mine = alice.post('/api/travel/plans', json={'name': 'Mine'}).get_json()['plan']['id']
    for i, name in enumerate(('First', 'Second')):
        alice.post(f'/api/travel/plans/{mine}/entries', json={'day_number': 1, 'name': name, 'display_order': i})
    entry = alice.get(f'/api/travel/shared/{code}').get_json()['plan']['entries'][0]['id']
    alice.post(f'/api/travel/shared/{code}/entries/{entry}/copy', json={'plan_id': mine, 'day_number': 1})
    assert [e['name'] for e in travel_db.get_plan(mine)['entries']] == ['First', 'Second', 'Temple']


def test_an_entry_cannot_be_pushed_into_somebody_elses_plan(app, alice, trip):
    code = share(alice, trip)
    carol = sign_in(app, 'carol')
    entries = alice.get(f'/api/travel/plans/{trip}').get_json()['plan']['entries']
    before = travel_db.get_plan(trip)
    for pid in (trip, 'NOPE22', ''):
        r = carol.post(f"/api/travel/shared/{code}/entries/{entries[0]['id']}/copy",
                       json={'plan_id': pid, 'day_number': 1})
        assert (r.status_code, r.get_json()['code']) == (404, 'PLAN_NOT_FOUND')
    assert travel_db.get_plan(trip) == before

    # Entries that are not in the public view cannot be fetched by id either.
    mine = carol.post('/api/travel/plans', json={'name': 'Mine'}).get_json()['plan']['id']
    hidden = next(e['id'] for e in entries if e['day_number'] == 5)
    r = carol.post(f'/api/travel/shared/{code}/entries/{hidden}/copy', json={'plan_id': mine, 'day_number': 1})
    assert (r.status_code, r.get_json()['code']) == (404, 'ENTRY_NOT_FOUND')


# ── Old databases, link preview ───────────────────────────────────────────────

def test_an_old_table_gains_the_columns_and_its_plans_stay_private(tmp_path, monkeypatch):
    path = tmp_path / 'old.db'
    with sqlite3.connect(path) as c:
        c.execute('CREATE TABLE travel_plans (id VARCHAR(10) PRIMARY KEY, name TEXT NOT NULL, '
                  'created_by VARCHAR(64) NOT NULL, num_days INTEGER NOT NULL, created_at DATETIME)')
        c.executemany('INSERT INTO travel_plans VALUES (?, ?, ?, 2, NULL)',
                      [('OLD222', 'Old', 'alice'), ('OLD333', 'Older', 'bob')])
    engine = create_engine(f'sqlite:///{path}')
    market_db.User.__table__.create(engine)
    monkeypatch.setattr(travel_db, 'engine', engine)
    monkeypatch.setattr(travel_db, 'Session', sessionmaker(bind=engine))
    travel_db.init_travel_db()
    travel_db.init_travel_db()   # every boot runs it again
    assert travel_db.share_state('OLD222') == {'code': None, 'show_notes': False}
    assert {p['name'] for p in travel_db.get_my_plans('alice')} == {'Old'}
    code = travel_db.set_share('OLD222', True)['code']
    assert travel_db.get_shared_plan(code) == {'name': 'Old', 'num_days': 2, 'shared_by': None, 'entries': []}


def test_link_preview_names_the_trip_and_escapes_it():
    shell = open(os.path.join(os.path.dirname(__file__), '../frontend/index.html'), encoding='utf-8').read()
    page = with_preview(shell, title='A "x" <script>\\1', description='2 天行程', image='https://e.x/og.png')
    safe = 'A &quot;x&quot; &lt;script&gt;\\1'
    assert f'<title>{safe}</title>' in page
    for tag in ('property="og:title"', 'name="twitter:title"'):
        assert f'<meta {tag} content="{safe}"' in page
    assert page.count('content="https://e.x/og.png"') == 2 and page.count('content="2 天行程"') == 2
    assert '<div id="root">' in page


def test_the_page_is_never_stored_or_indexed_and_a_dead_link_names_nothing():
    index = os.path.join(os.path.dirname(__file__), '../frontend/index.html')
    live = trip_page(index, {'name': 'Kyoto', 'num_days': 3, 'entries': []}, 'https://e.x/')
    dead = trip_page(index, None, 'https://e.x/')
    for resp in (live, dead):
        assert resp.status_code == 200
        assert resp.headers['Cache-Control'] == 'no-store'
        assert resp.headers['X-Robots-Tag'] == 'noindex'
    page = live.get_data(as_text=True)
    assert '<title>Kyoto · Arch Bay</title>' in page and 'content="https://e.x/travel-og.png"' in page
    assert dead.get_data(as_text=True) == open(index, encoding='utf-8').read()


def test_a_trip_cannot_be_made_endless(alice, trip):
    plan = alice.put(f"/api/travel/plans/{trip}", json={"num_days": 5_000_000}).get_json()['plan']
    assert plan['num_days'] == travel_db.MAX_DAYS
