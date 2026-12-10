"""Memos: optional time of day (due_time 'HH:MM') beside the date-only due_date.

Run:  /opt/homebrew/bin/python3.11 -m pytest tests/test_memos.py -q
The database is a temp SQLite file; the session check is faked.

due_date stays a YYYY-MM-DD string because the today / tomorrow / week /
planned views compare it to a date string. due_time is its own nullable
column, validated at the route as exactly HH:MM (00:00–23:59) or null/empty.
"""

import os
import sys
from datetime import date, timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import market_db as db   # noqa: E402

# Importing auth_controller builds the global UserManager, which reads the
# on-disk dev database (_data/market.db) for the default users. On a fresh
# checkout that file has no tables yet, so give it the schema first — the
# same thing app startup does. The tests themselves run on a temp engine.
db.Base.metadata.create_all(db.engine)

from Backend.Controller import auth_controller, memos_controller   # noqa: E402


@pytest.fixture
def engine(tmp_path, monkeypatch):
    eng = create_engine(f'sqlite:///{tmp_path}/memos.db')
    monkeypatch.setattr(db, 'engine', eng)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=eng))
    db.Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def client(engine, monkeypatch):
    users = {'tok-a': {'username': 'a', 'role': 'user'}, 'tok-b': {'username': 'b', 'role': 'user'}}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(memos_controller.memos_bp)
    c = app.test_client()
    with c.session_transaction() as s:
        s['session_token'] = 'tok-a'
    return c


def _iso(days):
    return (date.today() + timedelta(days=days)).isoformat()


def _create(client, **payload):
    r = client.post('/api/memos/', json={'content': 'x', **payload})
    assert r.status_code == 200, r.get_json()
    return r.get_json()['memo_id']


def _get(client, memo_id):
    r = client.get(f'/api/memos/{memo_id}')
    assert r.status_code == 200
    return r.get_json()['memo']


def _ids(client, view):
    r = client.get(f'/api/memos/?view={view}')
    assert r.status_code == 200
    return [m['id'] for m in r.get_json()['memos']]


# ── create / read ─────────────────────────────────────────────────────────────

def test_create_with_date_and_time(client):
    mid = _create(client, due_date='2026-12-10', due_time='15:30')
    m = _get(client, mid)
    assert m['due_date'] == '2026-12-10'
    assert m['due_time'] == '15:30'


def test_create_without_time_stores_null(client):
    mid = _create(client, due_date='2026-12-10')
    assert _get(client, mid)['due_time'] is None
    mid2 = _create(client, due_date='2026-12-10', due_time='')
    assert _get(client, mid2)['due_time'] is None


def test_create_time_is_in_list_payload(client):
    mid = _create(client, due_date=_iso(0), due_time='09:05')
    r = client.get('/api/memos/?view=today')
    m = next(x for x in r.get_json()['memos'] if x['id'] == mid)
    assert m['due_time'] == '09:05'


# ── update ───────────────────────────────────────────────────────────────────

def test_update_time(client):
    mid = _create(client, due_date='2026-12-10', due_time='15:30')
    r = client.put(f'/api/memos/{mid}', json={'due_time': '08:00'})
    assert r.status_code == 200
    m = _get(client, mid)
    assert m['due_time'] == '08:00'
    assert m['due_date'] == '2026-12-10'   # untouched


def test_clear_time_with_null_and_empty(client):
    mid = _create(client, due_date='2026-12-10', due_time='15:30')
    assert client.put(f'/api/memos/{mid}', json={'due_time': None}).status_code == 200
    assert _get(client, mid)['due_time'] is None
    assert client.put(f'/api/memos/{mid}', json={'due_time': '15:30'}).status_code == 200
    assert client.put(f'/api/memos/{mid}', json={'due_time': ''}).status_code == 200
    assert _get(client, mid)['due_time'] is None


def test_update_without_time_key_keeps_time(client):
    mid = _create(client, due_date='2026-12-10', due_time='15:30')
    assert client.put(f'/api/memos/{mid}', json={'content': 'renamed'}).status_code == 200
    m = _get(client, mid)
    assert m['content'] == 'renamed' and m['due_time'] == '15:30'


def test_update_other_users_memo_404(client):
    mid = _create(client, due_date='2026-12-10', due_time='15:30')
    with client.session_transaction() as s:
        s['session_token'] = 'tok-b'
    assert client.put(f'/api/memos/{mid}', json={'due_time': '08:00'}).status_code == 404


# ── validation ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize('bad', ['24:00', '9:30', '15:3', '15:60', '1530', '15:30:00',
                                 'abc', '15-30', ' 25:00', 123, ['15:30']])
def test_invalid_time_rejected_on_create(client, bad):
    r = client.post('/api/memos/', json={'content': 'x', 'due_date': '2026-12-10', 'due_time': bad})
    assert r.status_code == 400
    assert r.get_json()['code'] == 'BAD_DUE_TIME'
    assert client.get('/api/memos/').get_json()['total_count'] == 0


@pytest.mark.parametrize('bad', ['24:00', '9:30', 'noon', 7])
def test_invalid_time_rejected_on_update(client, bad):
    mid = _create(client, due_date='2026-12-10', due_time='15:30')
    r = client.put(f'/api/memos/{mid}', json={'due_time': bad})
    assert r.status_code == 400
    assert r.get_json()['code'] == 'BAD_DUE_TIME'
    assert _get(client, mid)['due_time'] == '15:30'


@pytest.mark.parametrize('good', ['00:00', '09:05', '12:00', '23:59'])
def test_valid_time_boundaries(client, good):
    mid = _create(client, due_date='2026-12-10', due_time=good)
    assert _get(client, mid)['due_time'] == good


def test_time_is_trimmed(client):
    mid = _create(client, due_date='2026-12-10', due_time=' 15:30 ')
    assert _get(client, mid)['due_time'] == '15:30'


# ── smart views still work with a time attached ──────────────────────────────

def test_smart_views_ignore_time(client):
    late_today  = _create(client, due_date=_iso(0),  due_time='23:59')
    early_today = _create(client, due_date=_iso(0),  due_time='06:00')
    today_none  = _create(client, due_date=_iso(0))
    overdue     = _create(client, due_date=_iso(-1), due_time='18:00')
    tomorrow    = _create(client, due_date=_iso(1),  due_time='00:00')
    in_week     = _create(client, due_date=_iso(6),  due_time='12:00')
    far         = _create(client, due_date=_iso(30), due_time='12:00')
    no_date     = _create(client, due_time='')

    today = _ids(client, 'today')
    assert set(today) == {late_today, early_today, today_none, overdue}
    assert _ids(client, 'tomorrow') == [tomorrow]
    assert set(_ids(client, 'week')) == {late_today, early_today, today_none, overdue, tomorrow, in_week}
    assert set(_ids(client, 'planned')) == {late_today, early_today, today_none, overdue, tomorrow, in_week, far}
    assert set(_ids(client, 'inbox')) == {late_today, early_today, today_none, overdue, tomorrow, in_week, far, no_date}

    # Ordering: by date, then by time within the day, untimed last.
    assert today == [overdue, early_today, late_today, today_none]


def test_completed_memo_leaves_time_views(client):
    mid = _create(client, due_date=_iso(0), due_time='10:00')
    assert client.post(f'/api/memos/{mid}/complete', json={}).status_code == 200
    assert mid not in _ids(client, 'today')
    assert _ids(client, 'completed') == [mid]
    assert _get(client, mid)['due_time'] == '10:00'


# ── startup migration ────────────────────────────────────────────────────────

def test_migration_adds_due_time_once(tmp_path, monkeypatch):
    eng = create_engine(f'sqlite:///{tmp_path}/legacy.db')
    monkeypatch.setattr(db, 'engine', eng)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=eng))
    # A pre-feature table: every column but due_time.
    with eng.begin() as conn:
        conn.execute(text(
            "CREATE TABLE memos (id VARCHAR(36) PRIMARY KEY, username VARCHAR(100) NOT NULL,"
            " content TEXT NOT NULL, type VARCHAR(50) NOT NULL, priority VARCHAR(20) NOT NULL,"
            " status VARCHAR(20) NOT NULL, tags TEXT NOT NULL, due_date VARCHAR(50),"
            " list_id VARCHAR(36), list_name VARCHAR(120), completed_at DATETIME,"
            " created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL)"))
        conn.execute(text(
            "INSERT INTO memos VALUES ('m1','a','old','todo','normal','active','[]','2026-12-10',"
            " NULL, NULL, NULL, '2026-12-01 00:00:00', '2026-12-01 00:00:00')"))

    def cols():
        with eng.connect() as conn:
            return [r[1] for r in conn.exec_driver_sql('PRAGMA table_info(memos)').fetchall()]

    assert 'due_time' not in cols()
    db._migrate_memo_due_time()
    assert 'due_time' in cols()
    db._migrate_memo_due_time()          # second run is a no-op
    assert cols().count('due_time') == 1

    # The legacy row reads back with a null time and can now take one.
    m = db.get_memo_by_id('m1', 'a')
    assert m['due_date'] == '2026-12-10' and m['due_time'] is None
    assert db.update_memo('m1', 'a', due_time='15:30')
    assert db.get_memo_by_id('m1', 'a')['due_time'] == '15:30'


def test_migration_skips_missing_table(tmp_path, monkeypatch):
    eng = create_engine(f'sqlite:///{tmp_path}/empty.db')
    monkeypatch.setattr(db, 'engine', eng)
    db._migrate_memo_due_time()          # no memos table yet: nothing to do, no error
    with eng.connect() as conn:
        assert conn.exec_driver_sql('PRAGMA table_info(memos)').fetchall() == []
