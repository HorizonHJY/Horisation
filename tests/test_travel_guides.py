"""Public travel guides: who may publish, what a visitor can read, that a guide
is a snapshot, and what each kind of copy does to the reader's own plans.

Run:  python -m pytest tests/test_travel_guides.py -q
Temp SQLite file; the session check and R2 are faked.
"""

import io
import json
import os
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import (   # noqa: E402
    auth_controller, bill_db, market_db, travel_controller, travel_db, travel_guide_db)

ROLES = {'alice': 'user', 'bob': 'user', 'carol': 'user', 'root': 'admin'}


@pytest.fixture
def r2(monkeypatch):
    """Uploaded and deleted keys, in order."""
    log = {'up': [], 'down': []}

    def upload(stream, filename, prefix):
        key = f"{prefix}/{len(log['up'])}.jpg"
        log['up'].append(key)
        return key, f'https://img.x/{key}'
    monkeypatch.setattr(travel_controller.r2_manager, 'upload_image', upload)
    monkeypatch.setattr(travel_controller.r2_manager, 'delete_image', lambda k: log['down'].append(k) or True)
    return log


@pytest.fixture
def app(tmp_path, monkeypatch, r2):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')
    for mod in (travel_db, bill_db):
        monkeypatch.setattr(mod, 'engine', engine)
        monkeypatch.setattr(mod, 'Session', sessionmaker(bind=engine))
    travel_db.init_travel_db()
    bill_db.init_bill_db()
    market_db.User.__table__.create(engine)
    users = {f'tok-{n}': {'username': n, 'role': r} for n, r in ROLES.items()}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    monkeypatch.setattr(auth_controller.user_manager, 'check_permission', lambda u, p: ROLES[u] == 'admin')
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


alice, bob, carol, root = (pytest.fixture(lambda app, n=n: sign_in(app, n), name=n) for n in ROLES)


@pytest.fixture
def visitor(app):
    return sign_in(app)


@pytest.fixture
def trip(alice, bob):
    """Alice's two-day trip: bob is on it, one expense, one note."""
    pid = new_plan(alice, 'Kyoto', 2)
    for body in (
        {'day_number': 1, 'name': 'Lunch', 'type': 'lunch', 'time_start': '12:00', 'notes': 'booking SECRET-77'},
        {'day_number': 1, 'name': 'Temple', 'type': 'attraction', 'time_start': '09:00', 'time_end': '10:30',
         'address': '1 Temple Rd'},
        {'day_number': 1, 'name': 'Walk'},
        {'day_number': 2, 'name': 'Train', 'type': 'transport'},
        {'day_number': 5, 'name': 'Left over from a removed day'},
    ):
        add_entry(alice, pid, **body)
    assert bob.post(f'/api/travel/plans/{pid}/save').status_code == 200
    r = alice.post(f'/api/travel/plans/{pid}/bill/expenses', json={
        'desc': 'EXPENSE-ramen', 'amount': 4321, 'paidBy': 'alice', 'splitAmong': ['alice']})
    assert r.status_code == 201
    return pid


def new_plan(c, name, days=1):
    pid = c.post('/api/travel/plans', json={'name': name}).get_json()['plan']['id']
    c.put(f'/api/travel/plans/{pid}', json={'num_days': days})
    return pid


def add_entry(c, pid, **body):
    assert c.post(f'/api/travel/plans/{pid}/entries', json=body).status_code == 201


def post_guide(c, pid, **form):
    return c.post(f'/api/travel/plans/{pid}/guide', data={'country': 'JP', 'city': 'Kyoto', **form})


def publish(c, pid, **form):
    r = post_guide(c, pid, **form)
    assert r.status_code == 200, r.get_json()
    return r.get_json()['guide']['id']


def read(c, gid):
    return c.get(f'/api/travel/guides/{gid}').get_json()['guide']


def copy(c, gid, **body):
    return c.post(f'/api/travel/guides/{gid}/copy', json=body)


def layout(pid):
    """{day: [names in the planner's order]}"""
    plan = travel_db.get_plan(pid)
    days = {n: [] for n in range(1, plan['num_days'] + 1)}
    for e in sorted(plan['entries'], key=lambda e: (e['display_order'], e['time_start'] is None, e['time_start'] or '')):
        days.setdefault(e['day_number'], []).append(e['name'])
    return days


def refused(r, status, code):
    assert (r.status_code, r.get_json()['code']) == (status, code)


# ── Publishing ────────────────────────────────────────────────────────────────

def test_only_the_owner_publishes_and_nothing_is_public_before_that(alice, bob, carol, visitor, trip):
    assert visitor.get('/api/travel/guides').get_json()['guides'] == []
    refused(visitor.post(f'/api/travel/plans/{trip}/guide', data={'city': 'x'}), 401, 'LOGIN_REQUIRED')
    for c in (bob, carol):   # a member, and somebody who only knows the id
        refused(post_guide(c, trip), 403, 'NOT_PLAN_OWNER')
        refused(c.get(f'/api/travel/plans/{trip}/guide'), 403, 'NOT_PLAN_OWNER')
    assert alice.get(f'/api/travel/plans/{trip}/guide').get_json()['guide'] is None

    gid = publish(alice, trip)
    assert gid != trip and publish(alice, trip) == gid, 'updating keeps the same guide'
    refused(bob.delete(f'/api/travel/plans/{trip}/guide'), 403, 'NOT_PLAN_OWNER')
    assert bob.get(f'/api/travel/plans/{trip}').get_json()['plan']['is_public'] is True


def test_publishing_needs_a_city_and_something_to_show(alice, trip):
    for bad in ('', 'jp', 'ZZ', 'Japan', 'EG'):
        refused(post_guide(alice, trip, country=bad), 400, 'GUIDE_COUNTRY_REQUIRED')
    refused(post_guide(alice, trip, city='  '), 400, 'GUIDE_CITY_REQUIRED')
    refused(post_guide(alice, trip, city='x' * 61), 400, 'GUIDE_TEXT_TOO_LONG')
    refused(post_guide(alice, trip, intro='x' * 201), 400, 'GUIDE_TEXT_TOO_LONG')
    refused(post_guide(alice, new_plan(alice, 'Empty')), 400, 'GUIDE_EMPTY')
    refused(post_guide(alice, 'NOPE22'), 404, 'PLAN_NOT_FOUND')
    assert travel_guide_db.list_guides() == ([], False)


def test_a_guide_is_a_snapshot_until_it_is_updated(alice, visitor, trip):
    state = lambda: alice.get(f'/api/travel/plans/{trip}/guide').get_json()['guide']   # noqa: E731
    gid = publish(alice, trip, intro='Slow days')
    before = read(visitor, gid)
    assert state()['outdated'] is False
    add_entry(alice, trip, day_number=2, name='Dinner')
    alice.put(f'/api/travel/plans/{trip}', json={'name': 'Kyoto again', 'num_days': 3})
    assert read(visitor, gid) == before and state()['outdated'] is True

    publish(alice, trip, city='Nara')
    after = read(visitor, gid)
    assert (after['title'], after['num_days'], after['city'], after['intro']) == ('Kyoto again', 3, 'Nara', '')
    assert 'Dinner' in [e['name'] for e in after['entries']] and state()['outdated'] is False


def test_unpublishing_and_deleting_the_plan_remove_the_guide(alice, bob, visitor, trip):
    gid = publish(alice, trip)
    assert alice.delete(f'/api/travel/plans/{trip}/guide').status_code == 200
    refused(visitor.get(f'/api/travel/guides/{gid}'), 404, 'GUIDE_NOT_FOUND')
    refused(copy(bob, gid), 404, 'GUIDE_NOT_FOUND')
    assert alice.delete(f'/api/travel/plans/{trip}/guide').status_code == 200, 'twice is fine'

    gid = publish(alice, trip)
    assert alice.delete(f'/api/travel/plans/{trip}').status_code == 200
    refused(visitor.get(f'/api/travel/guides/{gid}'), 404, 'GUIDE_NOT_FOUND')


def test_the_cover_is_optional_and_old_ones_are_cleaned_up(alice, visitor, trip, r2, monkeypatch):
    pic = lambda name='c.jpg': (io.BytesIO(b'x'), name)   # noqa: E731
    gid = publish(alice, trip)
    assert read(visitor, gid)['cover_url'] is None
    publish(alice, trip, cover=pic())
    publish(alice, trip)
    assert read(visitor, gid)['cover_url'] == 'https://img.x/guides/0.jpg', 'an update keeps the cover'
    publish(alice, trip, cover=pic())
    assert r2['down'] == ['guides/0.jpg']
    publish(alice, trip, remove_cover='1')
    assert read(visitor, gid)['cover_url'] is None and r2['down'][-1] == 'guides/1.jpg'

    refused(post_guide(alice, trip, cover=pic('c.gif')), 400, 'IMAGE_TYPE')
    refused(post_guide(alice, trip, city='', cover=pic()), 400, 'GUIDE_CITY_REQUIRED')
    assert len(r2['up']) == 2, 'nothing is uploaded for a refused publish'
    publish(alice, trip, cover=pic())
    alice.delete(f'/api/travel/plans/{trip}')
    assert r2['down'][-1] == 'guides/2.jpg'

    def down(*a, **k):
        raise RuntimeError('r2 is down')
    monkeypatch.setattr(travel_controller.r2_manager, 'upload_image', down)
    other = new_plan(alice, 'Other')
    add_entry(alice, other, day_number=1, name='x')
    refused(post_guide(alice, other, cover=pic()), 502, 'COVER_UPLOAD_FAILED')
    assert travel_guide_db.list_guides() == ([], False)


def test_an_admin_takes_a_guide_down_and_the_owner_cannot_work_around_it(alice, root, visitor, trip):
    gid = publish(alice, trip)
    url = f'/api/travel/guides/{gid}/taken-down'
    refused(alice.put(url, json={'taken_down': True}), 403, 'ADMIN_REQUIRED')
    refused(root.put(url, json={'taken_down': 'yes'}), 400, 'INVALID_JSON')
    assert root.put(url, json={'taken_down': True}).status_code == 200

    refused(visitor.get(f'/api/travel/guides/{gid}'), 404, 'GUIDE_NOT_FOUND')
    refused(copy(alice, gid), 404, 'GUIDE_NOT_FOUND')
    assert visitor.get('/api/travel/guides').get_json()['guides'] == []
    refused(post_guide(alice, trip), 403, 'GUIDE_TAKEN_DOWN')
    refused(alice.delete(f'/api/travel/plans/{trip}/guide'), 403, 'GUIDE_TAKEN_DOWN')
    assert alice.get(f'/api/travel/plans/{trip}/guide').get_json()['guide']['taken_down'] is True

    assert [g['taken_down'] for g in root.get('/api/travel/guides').get_json()['guides']] == [True]
    assert root.put(url, json={'taken_down': False}).status_code == 200
    assert 'taken_down' not in read(visitor, gid)


# ── What a visitor can read ───────────────────────────────────────────────────

CARD = {'id', 'title', 'country', 'city', 'intro', 'cover_url', 'num_days', 'shared_by', 'updated_at', 'mine'}


def test_the_public_view_is_an_allowlist_in_reading_order(alice, visitor, trip):
    gid = publish(alice, trip)
    lst, one = visitor.get('/api/travel/guides'), visitor.get(f'/api/travel/guides/{gid}')
    assert set(lst.get_json()['guides'][0]) == CARD and set(one.get_json()['guide']) == CARD | {'entries'}
    entries = one.get_json()['guide']['entries']
    assert [(e['day_number'], e['name']) for e in entries] == \
        [(1, 'Temple'), (1, 'Lunch'), (1, 'Walk'), (2, 'Train')], 'by time, untimed last, no hidden days'
    for e in entries:
        assert set(e) == {'id', 'day_number', 'type', 'time_start', 'time_end', 'name', 'address'}
    text = lst.get_data(as_text=True) + one.get_data(as_text=True)
    for secret in (trip, 'alice', 'bob', 'SECRET-77', 'EXPENSE-ramen', '4321', 'bill', 'member', 'Left over'):
        assert secret not in text, secret


def test_notes_are_stored_and_shown_only_with_the_switch(alice, visitor, trip):
    gid = publish(alice, trip)
    with travel_db.Session() as s:
        assert 'SECRET' not in s.get(travel_guide_db.TravelGuide, gid).entries
    publish(alice, trip, show_notes='1')
    assert [e['notes'] for e in read(visitor, gid)['entries']] == [None, 'booking SECRET-77', None, None]
    publish(alice, trip)
    assert 'notes' not in read(visitor, gid)['entries'][1]


@pytest.mark.parametrize('stored, shown', [
    ('Mia Chen', 'Mia Chen'), ('  Mia  ', 'Mia'),
    # Signing up without one stores the username; that is not a display name.
    ('alice', None), (' ALICE ', None), ('', None), (None, None),
])
def test_the_author_shows_by_display_name_and_never_by_username(alice, visitor, trip, stored, shown):
    with travel_db.Session() as s:
        s.add(market_db.User(username='alice', password='x', role='user'))
        s.commit()
        s.execute(market_db.User.__table__.update().values(display_name=stored))
        s.commit()
    r = visitor.get(f'/api/travel/guides/{publish(alice, trip)}')
    assert r.get_json()['guide']['shared_by'] == shown
    assert 'alice' not in r.get_data(as_text=True).lower()


def test_a_us_guide_names_its_state(alice, trip):
    for bad in ('', 'Chicago', 'texas'):
        refused(post_guide(alice, trip, country='US', city=bad), 400, 'GUIDE_STATE_REQUIRED')
    publish(alice, trip, country='US', city='Texas')
    # The publish dialog offers its own copy of the list.
    js = (Path(__file__).parent.parent / 'frontend/src/lib/countries.js').read_text(encoding='utf-8')
    listed = re.findall(r"'([^']+)'", js.split('US_STATES = [')[1].split(']')[0])
    assert tuple(listed) == travel_guide_db.US_STATES and len(listed) == 51


def test_a_trip_and_its_guide_share_one_place(alice, bob, trip):
    gid = publish(alice, trip, country='JP', city='Kyoto')
    plan = lambda c, p: c.get(f'/api/travel/plans/{p}').get_json()['plan']   # noqa: E731
    state = lambda: alice.get(f'/api/travel/plans/{trip}/guide').get_json()['guide']   # noqa: E731
    assert (plan(alice, trip)['country'], plan(alice, trip)['city']) == ('JP', 'Kyoto')
    assert state()['outdated'] is False
    alice.put(f'/api/travel/plans/{trip}', json={'country': 'CN', 'city': '福建'})
    assert state()['outdated'] is True and read(alice, gid)['city'] == 'Kyoto', 'private until updated'
    copy = bob.post(f'/api/travel/guides/{gid}/copy', json={}).get_json()['plan']['id']
    assert (plan(bob, copy)['country'], plan(bob, copy)['city']) == ('JP', 'Kyoto')


def test_a_trip_has_an_optional_intro_that_a_guide_never_reads(alice, bob, visitor, trip):
    intro = lambda c=alice: c.get(f'/api/travel/plans/{trip}').get_json()['plan']['intro']   # noqa: E731
    put = lambda **body: alice.put(f'/api/travel/plans/{trip}', json=body)   # noqa: E731
    assert intro() == ''
    gid = publish(alice, trip, intro='for everybody')
    assert put(intro='  just\n\nus  two ').get_json()['plan']['intro'] == 'just us two'
    assert put(name='New name').get_json()['plan']['intro'] == 'just us two', 'left alone when not sent'
    assert intro(bob) == 'just us two'
    assert 'us two' in str(alice.get('/api/travel/my').get_json())
    state = alice.get(f'/api/travel/plans/{trip}/guide').get_json()['guide']
    assert state['intro'] == 'for everybody'
    for url in ('/api/travel/guides', f'/api/travel/guides/{gid}'):
        assert 'us two' not in visitor.get(url).get_data(as_text=True)
    refused(put(intro='x' * 201, name='Not saved'), 400, 'GUIDE_TEXT_TOO_LONG')
    assert intro() == 'just us two' and alice.get(f'/api/travel/plans/{trip}').get_json()['plan']['name'] == 'New name'
    assert put(intro='简' * 200).get_json()['plan']['intro'] == '简' * 200
    assert put(intro='').get_json()['plan']['intro'] == ''
    made = alice.post('/api/travel/plans', json={'name': 'T', 'intro': 'hello'}).get_json()['plan']
    assert (made['intro'], made['country']) == ('hello', '')
    refused(alice.post('/api/travel/plans', json={'name': 'T', 'intro': 'x' * 201}), 400, 'GUIDE_TEXT_TOO_LONG')


@pytest.mark.parametrize('country,city', [('EG', 'Cairo'), ('US', 'Chicago')])
def test_a_guide_from_before_the_lists_still_works(alice, visitor, trip, country, city):
    gid = publish(alice, trip)
    with travel_db.Session() as s:
        g = s.get(travel_guide_db.TravelGuide, gid)
        g.country, g.city, g.city_key = country, city, city.casefold()
        s.commit()
    assert visitor.get('/api/travel/guides/places').get_json()['places'] == [{'country': country, 'cities': [city]}]
    assert visitor.get(f'/api/travel/guides/{gid}').get_json()['guide']['city'] == city
    publish(alice, trip, country=country, city=city, intro='updated')
    assert visitor.get(f'/api/travel/guides/{gid}').get_json()['guide']['intro'] == 'updated'
    if country == 'US':
        refused(post_guide(alice, trip, country='US', city='Boston'), 400, 'GUIDE_STATE_REQUIRED')


def test_search_by_place_and_paging(alice, root, visitor, monkeypatch):
    places = lambda c: c.get('/api/travel/guides/places').get_json()['places']   # noqa: E731
    assert places(visitor) == []
    ids = {}
    for name, country, city in (('A', 'JP', 'KYOTO'), ('B', 'JP', '东京'), ('C', 'JP', 'Kyoto'), ('D', 'PT', 'Évora')):
        pid = new_plan(alice, name)
        add_entry(alice, pid, day_number=1, name='x')
        ids[name] = publish(alice, pid, country=country, city=city)
    assert places(visitor) == [{'country': 'JP', 'cities': ['Kyoto', '东京']}, {'country': 'PT', 'cities': ['Évora']}], \
        'only places with a guide; one entry for two spellings'
    find = lambda **q: [g['title'] for g in visitor.get('/api/travel/guides', query_string=q)   # noqa: E731
                        .get_json()['guides']]
    assert find() == ['D', 'C', 'B', 'A'], 'newest first'
    assert find(country='JP') == ['C', 'B', 'A'] and find(country='JP', city='Kyoto') == ['C', 'A']
    assert find(country='JP', city=['Tokyo', 'kyoto', '东京', '']) == ['C', 'B', 'A'], 'every spelling of a place at once'
    assert find(country='JP', city=['Tokyo', '东京']) == ['B'] and find(country='JP', city='') == ['C', 'B', 'A']
    assert find(country='PT', city='Évora') == ['D'] and find(country='PT', city='Kyoto') == []

    # What cannot be read is not offered either.
    root.put(f"/api/travel/guides/{ids['D']}/taken-down", json={'taken_down': True})
    assert [p['country'] for p in places(visitor)] == ['JP'] and [p['country'] for p in places(root)] == ['JP', 'PT']
    root.put(f"/api/travel/guides/{ids['D']}/taken-down", json={'taken_down': False})

    monkeypatch.setattr(travel_guide_db, 'PAGE_SIZE', 2)
    page = lambda o: visitor.get(f'/api/travel/guides?offset={o}').get_json()   # noqa: E731
    assert ([g['title'] for g in page(0)['guides']], page(0)['has_more']) == (['D', 'C'], True)
    assert ([g['title'] for g in page(2)['guides']], page(2)['has_more']) == (['B', 'A'], False)
    assert page(-5)['guides'] == page(0)['guides']


# ── Copying ───────────────────────────────────────────────────────────────────

def test_copying_needs_an_account(alice, visitor, trip):
    refused(copy(visitor, publish(alice, trip)), 401, 'LOGIN_REQUIRED')


@pytest.mark.parametrize('notes', ['0', '1'])
def test_a_whole_copy_is_a_new_plan_with_only_the_itinerary(alice, carol, trip, notes):
    gid, before = publish(alice, trip, show_notes=notes), travel_db.get_plan(trip)
    r = copy(carol, gid)
    assert r.status_code == 201
    pid = r.get_json()['plan']['id']
    plan = carol.get(f'/api/travel/plans/{pid}').get_json()['plan']
    assert (plan['name'], plan['num_days'], plan['created_by'], plan['is_owner']) == ('Kyoto', 2, 'carol', True)
    assert plan['is_public'] is False and [m['username'] for m in plan['members']] == ['carol']
    assert layout(pid) == {1: ['Temple', 'Lunch', 'Walk'], 2: ['Train']}
    temple = next(e for e in plan['entries'] if e['name'] == 'Temple')
    assert (temple['type'], temple['time_start'], temple['time_end'], temple['address']) == \
        ('attraction', '09:00', '10:30', '1 Temple Rd')
    assert ('SECRET-77' in json.dumps(plan)) is (notes == '1')
    bill = carol.get(f'/api/travel/plans/{pid}/bill').get_json()['bill']
    assert bill['id'] == pid and bill['expenses'] == [] and bill['participants'] == ['carol']
    assert travel_db.get_plan(trip) == before


def test_merging_a_guide_adds_its_days_after_mine(alice, carol, trip):
    gid = publish(alice, trip)
    mine = new_plan(carol, 'Mine', 2)
    add_entry(carol, mine, day_number=2, name='Keep')
    r = copy(carol, gid, plan_id=mine)
    assert r.get_json()['plan'] == {'id': mine, 'name': 'Mine', 'num_days': 4, 'day': 3}
    assert layout(mine) == {1: [], 2: ['Keep'], 3: ['Temple', 'Lunch', 'Walk'], 4: ['Train']}


def test_a_day_is_always_a_new_day(alice, carol, trip):
    gid = publish(alice, trip)
    mine = new_plan(carol, 'Mine')
    assert copy(carol, gid, plan_id=mine, day=2).get_json()['plan']['day'] == 2
    assert copy(carol, gid, plan_id=mine, day=1).status_code == 201
    assert layout(mine) == {1: [], 2: ['Train'], 3: ['Temple', 'Lunch', 'Walk']}
    new = copy(carol, gid, day=2, name='Just the train').get_json()['plan']
    assert new['name'] == 'Just the train' and layout(new['id']) == {1: ['Train']}
    for day in (0, 3, -1, True, '1'):
        refused(copy(carol, gid, plan_id=mine, day=day), 400, 'BAD_DAY')


def test_one_entry_goes_on_an_existing_day(alice, carol, trip):
    gid = publish(alice, trip)
    lunch = next(e['id'] for e in read(carol, gid)['entries'] if e['name'] == 'Lunch')
    mine = new_plan(carol, 'Mine', 2)
    add_entry(carol, mine, day_number=1, name='Late', time_start='20:00')
    assert copy(carol, gid, plan_id=mine, entry_id=lunch, to_day=1).status_code == 201
    assert layout(mine) == {1: ['Lunch', 'Late'], 2: []}, 'by time on a day nobody has dragged'
    for day in (0, 3, None, '1'):
        refused(copy(carol, gid, plan_id=mine, entry_id=lunch, to_day=day), 400, 'BAD_DAY')
    refused(copy(carol, gid, plan_id=mine, entry_id=99, to_day=1), 404, 'ENTRY_NOT_FOUND')
    assert travel_db.get_plan(mine)['num_days'] == 2
    assert layout(copy(carol, gid, entry_id=lunch).get_json()['plan']['id']) == {1: ['Lunch']}


def test_a_dragged_order_survives(alice, carol):
    pid = new_plan(alice, 'Dragged')
    for i, (name, at) in enumerate((('Late', '20:00'), ('Early', '08:00'))):
        add_entry(alice, pid, day_number=1, name=name, time_start=at, display_order=i)
    gid = publish(alice, pid)
    mine = copy(carol, gid).get_json()['plan']['id']
    assert layout(mine) == {1: ['Late', 'Early']}
    assert copy(carol, gid, plan_id=mine, entry_id=2, to_day=1).status_code == 201
    assert layout(mine) == {1: ['Late', 'Early', 'Early']}, 'last on a day that has been dragged'


def test_the_day_limit_refuses_the_whole_copy(alice, carol, trip):
    gid = publish(alice, trip)
    mine = new_plan(carol, 'Long', travel_db.MAX_DAYS - 1)
    r = copy(carol, gid, plan_id=mine)
    refused(r, 409, 'PLAN_FULL')
    assert r.get_json()['params'] == {'max': travel_db.MAX_DAYS}
    plan = travel_db.get_plan(mine)
    assert plan['num_days'] == travel_db.MAX_DAYS - 1 and plan['entries'] == []
    assert copy(carol, gid, plan_id=mine, day=1).status_code == 201


def test_a_trip_from_before_the_limit_is_copied_day_by_day(alice, carol, trip):
    with travel_db.Session() as s:
        s.get(travel_db.TravelPlan, trip).num_days = 45
        s.commit()
    gid = publish(alice, trip)
    refused(copy(carol, gid), 409, 'PLAN_FULL')
    assert carol.get('/api/travel/my').get_json()['plans'] == []
    assert copy(carol, gid, day=1).status_code == 201


def test_a_trip_cannot_be_made_endless(alice, trip):
    plan = alice.put(f'/api/travel/plans/{trip}', json={'num_days': 5_000_000}).get_json()['plan']
    assert plan['num_days'] == travel_db.MAX_DAYS


def test_nothing_can_be_pushed_into_somebody_elses_plan(alice, bob, carol, trip):
    gid, before = publish(alice, trip), travel_db.get_plan(trip)
    for pid in (trip, 'NOPE22', ''):
        for body in ({}, {'day': 1}, {'entry_id': 1, 'to_day': 1}):
            refused(copy(carol, gid, plan_id=pid, **body), 404, 'PLAN_NOT_FOUND')
    refused(copy(carol, gid, plan_id=7), 400, 'INVALID_JSON')
    assert travel_db.get_plan(trip) == before
    assert copy(bob, gid, plan_id=trip, day=2).status_code == 201, 'bob is on this trip'


def test_a_guide_id_opens_no_plan(alice, carol, trip):
    gid = publish(alice, trip)
    for method, path in (('get', ''), ('put', ''), ('delete', ''), ('post', '/save'), ('post', '/entries'),
                         ('get', '/bill'), ('post', '/guide'), ('delete', '/guide')):
        assert getattr(carol, method)(f'/api/travel/plans/{gid}{path}',
                                      **({'data': {'country': 'JP', 'city': 'x'}} if path == '/guide' else {'json': {'name': 'x'}})
                                      ).status_code == 404, (method, path)


# ── Old databases ─────────────────────────────────────────────────────────────

def test_two_workers_starting_at_once_add_the_intro_once_and_change_no_trip(tmp_path, monkeypatch):
    path = tmp_path / 'live.db'
    engine = create_engine(f'sqlite:///{path}')
    monkeypatch.setattr(travel_db, 'engine', engine)
    monkeypatch.setattr(travel_db, 'Session', sessionmaker(bind=engine))
    travel_db.init_travel_db()
    with sqlite3.connect(path) as c:      # as it is before this version, with a trip in it
        c.execute('ALTER TABLE travel_plans DROP COLUMN intro')
        c.execute("INSERT INTO travel_plans (id, name, created_by, num_days, country, city) VALUES ('T1', '老', 'alice', 2, 'CN', '福建')")
        before = c.execute('SELECT * FROM travel_plans').fetchall()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: travel_db.init_travel_db(), range(4)))
    with sqlite3.connect(path) as c:
        assert [r[:-1] for r in c.execute('SELECT * FROM travel_plans')] == before
        assert [r[1] for r in c.execute('PRAGMA table_info(travel_plans)')].count('intro') == 1


def test_an_old_database_gains_the_table_and_its_plans_stay_private(tmp_path, monkeypatch):
    path = tmp_path / 'old.db'
    with sqlite3.connect(path) as c:
        c.execute('CREATE TABLE travel_plans (id VARCHAR(10) PRIMARY KEY, name TEXT NOT NULL, '
                  'created_by VARCHAR(64) NOT NULL, num_days INTEGER NOT NULL, created_at DATETIME)')
        c.execute("INSERT INTO travel_plans VALUES ('OLD222', 'Old', 'alice', 2, NULL)")
    engine = create_engine(f'sqlite:///{path}')
    monkeypatch.setattr(travel_db, 'engine', engine)
    monkeypatch.setattr(travel_db, 'Session', sessionmaker(bind=engine))
    travel_db.init_travel_db()
    travel_db.init_travel_db()   # every boot runs it again
    assert travel_guide_db.is_public('OLD222') is False and travel_guide_db.list_guides() == ([], False)
