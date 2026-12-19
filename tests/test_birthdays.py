"""Owner-only API tests in a disposable SQLite database, without UserManager init."""
import ast
from datetime import date, datetime, timezone
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import pytest
from flask import Blueprint, Flask, Response, jsonify, request, session
from lunar_python import LunarYear
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

from Backend.Controller import birthdays_db as db
from Backend.Service import ics
from Backend.Service.lunar import lunar_label_zh, solar_to_lunar


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path / "birthdays.db"}')
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    monkeypatch.setattr(db, 'chicago_today', lambda: date(2026, 1, 10))
    db.init_birthdays_db()
    users = {'a': {'username': 'alice'}, 'b': {'username': 'bob'}}
    scope = dict(__name__='Backend.Controller.test_birthday_routes', wraps=wraps,
                 session=session, request=request, jsonify=jsonify, Blueprint=Blueprint,
                 Response=Response, date=date, LunarYear=LunarYear, db=db, ics=ics,
                 lunar_label_zh=lunar_label_zh,
                 user_manager=SimpleNamespace(validate_session=users.get))
    root = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
    auth = ast.parse((root / 'auth_controller.py').read_text())
    node = next(n for n in auth.body if isinstance(n, ast.FunctionDef) and n.name == 'login_required')
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'auth_controller.py', 'exec'), scope)
    tree = ast.parse((root / 'birthdays_controller.py').read_text())
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, 'birthdays_controller.py', 'exec'), scope)
    from Backend.Service import activity
    monkeypatch.setattr(activity, 'touch_last_seen', lambda _: None)
    app = Flask(__name__)
    app.secret_key = 'test-only'
    app.config['TESTING'] = True
    app.register_blueprint(scope['birthdays_bp'])
    c = app.test_client()
    c.routes_scope = scope
    def as_user(token='a'):
        with c.session_transaction() as sess:
            sess.clear()
            if token:
                sess['session_token'] = token
    c.as_user = as_user
    c.as_user()
    yield c
    engine.dispose()


def create(c, **fields):
    response = c.post('/api/birthdays', json={'name': 'Birthday person', 'calendar': 'solar',
                      'solar_month': 1, 'solar_day': 10, **fields})
    assert response.status_code == 201, response.json
    return response.json['birthday']


def test_crud(client):
    row = create(client, solar_year=2000, owner='bob', id='spoof', note=' Tea ')
    assert row['owner'] == 'alice' and row['id'] != 'spoof' and row['note'] == 'Tea'
    assert row['days_until'] == 0 and row['turning_age'] == 26
    assert row['lunar_month'] is not None
    assert client.get('/api/birthdays/').json['birthdays'][0] == row
    changed = client.put(f"/api/birthdays/{row['id']}", json={'name': 'New', 'owner': 'bob'})
    assert changed.json['birthday']['name'] == 'New'
    assert changed.json['birthday']['owner'] == 'alice'
    assert client.delete(f"/api/birthdays/{row['id']}").status_code == 200
    assert client.get(f"/api/birthdays/{row['id']}").json['code'] == 'BIRTHDAY_NOT_FOUND'


@pytest.mark.parametrize('method,suffix', [('GET', ''), ('PUT', ''), ('DELETE', ''), ('GET', '.ics')])
def test_cross_user_404(client, method, suffix):
    row = create(client)
    client.as_user('b')
    assert client.get('/api/birthdays').json['birthdays'] == []
    r = client.open(f"/api/birthdays/{row['id']}{suffix}", method=method, json={'name': 'stolen'})
    assert r.status_code == 404 and r.json['code'] == 'BIRTHDAY_NOT_FOUND'
    client.as_user('a')
    assert client.get(f"/api/birthdays/{row['id']}").json['birthday']['name'] == row['name']


@pytest.mark.parametrize('method,path', [('GET', '/birthdays'), ('POST', '/birthdays'),
    ('GET', '/birthdays/nope'), ('PUT', '/birthdays/nope'), ('DELETE', '/birthdays/nope'),
    ('GET', '/birthdays/nope.ics'), ('GET', '/birthdays.ics'), ('GET', '/birthdays/.ics'),
    ('GET', '/birthdays/lunar-year/2025')])
def test_login_required(client, method, path):
    client.as_user(None)
    assert client.open('/api' + path, method=method, json={}).status_code == 401


@pytest.mark.parametrize('payload,code', [
    ({'solar_month': 2, 'solar_day': 30}, 'BAD_BIRTHDAY'),
    ({'solar_month': 4, 'solar_day': 31}, 'BAD_BIRTHDAY'),
    ({'solar_month': None}, 'BAD_BIRTHDAY'), ({'solar_day': True}, 'BAD_BIRTHDAY'),
    ({'solar_year': 2001, 'solar_month': 2, 'solar_day': 29}, 'BAD_BIRTHDAY'),
    ({'solar_year': '2000'}, 'BAD_BIRTHDAY'), ({'name': ' '}, 'BAD_BIRTHDAY'),
    ({'name': 'x' * 81}, 'BAD_BIRTHDAY'), ({'note': 'x' * 201}, 'BAD_BIRTHDAY'),
    ({'calendar': 'bad'}, 'BAD_BIRTHDAY'),
    ({'calendar': 'lunar'}, 'BAD_LUNAR_DATE'),
    ({'calendar': 'lunar', 'lunar_month': 2, 'lunar_day': 31}, 'BAD_LUNAR_DATE'),
    ({'calendar': 'lunar', 'lunar_month': 6, 'lunar_day': 15, 'lunar_leap': 1, 'solar_year': 2026}, 'BAD_LUNAR_DATE'),
    ({'calendar': 'lunar', 'lunar_month': 2, 'lunar_day': 30, 'solar_year': 2026}, 'BAD_LUNAR_DATE'),
    ({'calendar': 'lunar', 'lunar_month': 2, 'lunar_day': 20, 'lunar_leap': 'yes'}, 'BAD_LUNAR_DATE'),
])
def test_validation_branches(client, payload, code):
    response = client.post('/api/birthdays', json={
        'name': 'Person', 'solar_month': 1, 'solar_day': 10, **payload})
    assert response.status_code == 400 and response.json['code'] == code


def test_lunar_birth_year_derivation_and_partial_update(client):
    response = client.post('/api/birthdays', json=dict(name='Lunar', calendar='lunar', lunar_month=12,
                           lunar_day=29, lunar_leap=0, solar_year=2025))
    row = response.json['birthday']
    assert row['solar_year'] == 2026 and row['lunar_year'] == 2025
    assert (row['solar_month'], row['solar_day']) == (2, 16)
    assert row['turning_age'] == 0
    row = client.put(f"/api/birthdays/{row['id']}", json={'note': 'Update'}).json['birthday']
    assert row['lunar_year'] == 2025 and row['solar_year'] == 2026
    row = client.put(f"/api/birthdays/{row['id']}", json={'lunar_year': None}).json['birthday']
    assert row['solar_year'] is None and row['solar_month'] is None and row['turning_age'] is None


def test_no_year_stores_only_known_calendar(client):
    row = create(client)
    assert row['lunar_month'] is None and row['lunar_label_zh'] is None
    response = client.post('/api/birthdays', json=dict(name='Lunar', calendar='lunar', lunar_month=6,
                           lunar_day=30, lunar_leap=1))
    row = response.json['birthday']
    assert row['solar_month'] is None and row['solar_year'] is None
    assert row['convertible'] is True and row['lunar_label_zh'] is not None


def test_lunar_age_uses_lunar_year(client):
    r = client.post('/api/birthdays', json=dict(name='Lunar', calendar='lunar', lunar_month=1,
                     lunar_day=1, lunar_year=2000))
    assert r.json['birthday']['turning_age'] == 26


def test_sort_by_actual_next_date_and_labels(client, monkeypatch):
    monkeypatch.setattr(db, 'chicago_today', lambda: date(2026, 9, 1))
    solar = create(client, solar_month=10, solar_day=5, solar_year=2000)
    lunar = client.post('/api/birthdays', json=dict(name='Moon', calendar='lunar', lunar_month=8,
                        lunar_day=15, lunar_year=2000)).json['birthday']
    rows = client.get('/api/birthdays').json['birthdays']
    assert [r['id'] for r in rows] == [lunar['id'], solar['id']]
    for row in rows:
        next_day = date.fromisoformat(row['next_date'])
        _, month, day, leap = solar_to_lunar(next_day)
        assert row['solar_label'] == next_day.strftime('%m-%d')
        assert row['lunar_label_zh'] == lunar_label_zh(month, day, leap)


def test_rollover_and_read_recomputation(client, monkeypatch):
    monkeypatch.setattr(db, 'chicago_today', lambda: date(2026, 12, 31))
    row = create(client, solar_month=1, solar_day=1)
    assert row['next_date'] == '2027-01-01' and row['days_until'] == 1
    monkeypatch.setattr(db, 'chicago_today', lambda: date(2027, 1, 1))
    assert client.get('/api/birthdays').json['birthdays'][0]['days_until'] == 0


def test_chicago_today_uses_zone(monkeypatch):
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 11, 1, 30, tzinfo=timezone.utc).astimezone(tz)
    monkeypatch.setattr(db, 'datetime', Frozen)
    assert db.chicago_today() == date(2026, 1, 10)


def test_unconvertible_lasts_and_is_safe(client, monkeypatch):
    create(client)
    client.post('/api/birthdays', json=dict(name='Moon', calendar='lunar', lunar_month=8, lunar_day=15))
    monkeypatch.setattr(db, 'lunar_to_solar', lambda *args: None)
    rows = client.get('/api/birthdays').json['birthdays']
    assert rows[-1]['convertible'] is False and rows[-1]['days_until'] is None
    assert rows[-1]['solar_label'] is None


def test_leap_metadata_and_init_idempotent(client):
    assert client.get('/api/birthdays/lunar-year/2025').json['leap_month'] == 6
    assert client.get('/api/birthdays/lunar-year/2026').json['leap_month'] == 0
    assert client.get('/api/birthdays/lunar-year/10000').status_code == 400
    db.init_birthdays_db()
    assert inspect(db.engine).get_indexes('birthdays') == [
        {'name': 'ix_birthdays_owner', 'column_names': ['owner'], 'unique': 0, 'dialect_options': {}}]


def test_invalid_json_and_failed_update_atomic(client):
    assert client.post('/api/birthdays', json=[]).json['code'] == 'INVALID_JSON'
    row = create(client)
    assert client.put(f"/api/birthdays/{row['id']}", json={'solar_month': 2, 'solar_day': 30}).status_code == 400
    assert client.get(f"/api/birthdays/{row['id']}").json['birthday']['solar_month'] == 1


def test_read_conversion_budget_and_birth_year_boundary(client, monkeypatch):
    # A known birth date plus a birthday that has passed requires two candidates.
    monkeypatch.setattr(db, 'chicago_today', lambda: date(2026, 9, 1))
    row = client.post('/api/birthdays', json=dict(name='Moon', calendar='lunar', lunar_month=1,
                     lunar_day=1, lunar_year=2000)).json['birthday']
    calls = []
    for name in ('lunar_year_of', 'lunar_to_solar', 'solar_to_lunar'):
        original = getattr(db, name)
        def counted(*args, _name=name, _original=original):
            calls.append(_name)
            return _original(*args)
        monkeypatch.setattr(db, name, counted)
    result = client.get(f"/api/birthdays/{row['id']}").json['birthday']
    assert result['lunar_year'] == 2000 and result['turning_age'] == 27
    assert len(calls) <= 4


@pytest.mark.parametrize('birth', [date(1999, 1, 1), date(2000, 2, 1), date(2025, 1, 28),
    date(2025, 1, 29), date(2026, 2, 16), date(2026, 2, 17), date(2033, 1, 1)])
def test_stored_birth_year_matches_calendar_library(client, birth):
    row = create(client, solar_year=birth.year, solar_month=birth.month, solar_day=birth.day)
    assert row['lunar_year'] == solar_to_lunar(birth)[0]
