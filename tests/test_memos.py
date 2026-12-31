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
    # Relative to the server's own notion of today (America/Chicago), so these
    # tests cannot fail on a UTC host between 18:00 and 24:00 Chicago time.
    return (db._chicago_today() + timedelta(days=days)).isoformat()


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
    db._migrate_memo_repeat()            # the ORM now reads repeat_* too

    # The legacy row reads back with a null time and can now take one.
    m = db.get_memo_by_id('m1', 'a')
    assert m['due_date'] == '2026-12-10' and m['due_time'] is None
    assert db.update_memo('m1', 'a', due_time='15:30')
    assert db.get_memo_by_id('m1', 'a')['due_time'] == '15:30'


def test_migration_adds_repeat_columns_once_and_folds_todo(tmp_path, monkeypatch):
    eng = create_engine(f'sqlite:///{tmp_path}/legacy2.db')
    monkeypatch.setattr(db, 'engine', eng)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=eng))
    with eng.begin() as conn:
        conn.execute(text(
            "CREATE TABLE memos (id VARCHAR(36) PRIMARY KEY, username VARCHAR(100) NOT NULL,"
            " content TEXT NOT NULL, type VARCHAR(50) NOT NULL, priority VARCHAR(20) NOT NULL,"
            " status VARCHAR(20) NOT NULL, tags TEXT NOT NULL, due_date VARCHAR(50), due_time VARCHAR(5),"
            " list_id VARCHAR(36), list_name VARCHAR(120), completed_at DATETIME,"
            " created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL)"))
        conn.execute(text(
            "INSERT INTO memos VALUES ('m1','a','old','todo','normal','active','[]','2026-12-10', NULL,"
            " NULL, NULL, NULL, '2026-12-01 00:00:00', '2026-12-01 00:00:00')"))
        conn.execute(text(
            "INSERT INTO memos VALUES ('m2','a','keep','reminder','normal','active','[]',NULL, NULL,"
            " NULL, NULL, NULL, '2026-12-01 00:00:00', '2026-12-01 00:00:00')"))

    def cols():
        with eng.connect() as conn:
            return [r[1] for r in conn.exec_driver_sql('PRAGMA table_info(memos)').fetchall()]

    assert not {'repeat_kind', 'repeat_interval', 'repeat_days'} & set(cols())
    db._migrate_memo_repeat()
    assert {'repeat_kind', 'repeat_interval', 'repeat_days'} <= set(cols())
    db._migrate_memo_repeat()            # second run: no duplicate columns, no error
    assert cols().count('repeat_kind') == 1

    m1 = db.get_memo_by_id('m1', 'a')
    assert m1['type'] == 'general'       # todo folded into general
    assert m1['repeat_kind'] == 'none' and m1['repeat_interval'] == 1 and m1['repeat_days'] is None
    assert db.get_memo_by_id('m2', 'a')['type'] == 'reminder'


def test_repeat_migration_skips_missing_table(tmp_path, monkeypatch):
    eng = create_engine(f'sqlite:///{tmp_path}/empty2.db')
    monkeypatch.setattr(db, 'engine', eng)
    db._migrate_memo_repeat()
    with eng.connect() as conn:
        assert conn.exec_driver_sql('PRAGMA table_info(memos)').fetchall() == []


# ── due_date shape ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('bad', ['2026-12-1', '12/10/2026', '2026-13-01', '2026-02-30', '2026-12-10T15:30',
                                 'tomorrow', 20261210, ['2026-12-10']])
def test_bad_due_date_rejected(client, bad):
    r = client.post('/api/memos/', json={'content': 'x', 'due_date': bad})
    assert r.status_code == 400 and r.get_json()['code'] == 'BAD_DUE_DATE'
    mid = _create(client, due_date='2026-12-10')
    r = client.put(f'/api/memos/{mid}', json={'due_date': bad})
    assert r.status_code == 400 and r.get_json()['code'] == 'BAD_DUE_DATE'
    assert _get(client, mid)['due_date'] == '2026-12-10'


def test_due_date_null_and_empty_clear(client):
    mid = _create(client, due_date=' 2026-12-10 ')
    assert _get(client, mid)['due_date'] == '2026-12-10'
    assert client.put(f'/api/memos/{mid}', json={'due_date': ''}).status_code == 200
    assert _get(client, mid)['due_date'] is None
    mid2 = _create(client, due_date=None)
    assert _get(client, mid2)['due_date'] is None


# ── type ────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('slug', list(db.MEMO_TYPES))
def test_every_memo_type_can_be_created(client, slug):
    mid = _create(client, type=slug)
    assert _get(client, mid)['type'] == slug


@pytest.mark.parametrize('bad', ['todo', 'Work', 'chores', 7])
def test_unknown_type_rejected(client, bad):
    r = client.post('/api/memos/', json={'content': 'x', 'type': bad})
    assert r.status_code == 400 and r.get_json()['code'] == 'BAD_TYPE'
    mid = _create(client)
    r = client.put(f'/api/memos/{mid}', json={'type': bad})
    assert r.status_code == 400 and r.get_json()['code'] == 'BAD_TYPE'


def test_type_defaults_to_general_and_is_updatable(client):
    mid = _create(client)
    assert _get(client, mid)['type'] == 'general'
    assert client.put(f'/api/memos/{mid}', json={'type': 'study'}).status_code == 200
    assert _get(client, mid)['type'] == 'study'


def test_type_filter_combines_with_view(client):
    a = _create(client, type='study', due_date=_iso(0))
    _create(client, type='work', due_date=_iso(0))
    _create(client, type='study')
    r = client.get('/api/memos/?view=today&type=study')
    assert [m['id'] for m in r.get_json()['memos']] == [a]


# ── shopping list (type 'grocery', view=grocery) ─────────────────────────────

def test_grocery_view_and_inbox_do_not_overlap(client):
    milk = _create(client, content='milk', type='grocery')
    plain = {_create(client, type=slug) for slug in db.MEMO_TYPES if slug != 'grocery'}
    assert _ids(client, 'grocery') == [milk]
    assert set(_ids(client, 'inbox')) == plain   # every older type, errand included, stays


def test_dated_grocery_still_shows_in_date_views(client):
    mid = _create(client, type='grocery', due_date=_iso(0))
    for view in ('grocery', 'today', 'week', 'planned'):
        assert _ids(client, view) == [mid], view


def test_grocery_in_a_project_shows_in_both(client):
    lst = client.post('/api/memos/lists', json={'name': 'Party'}).get_json()['list']['id']
    mid = _create(client, type='grocery', list_id=lst)
    assert _ids(client, 'grocery') == [mid]
    r = client.get(f'/api/memos/?list_id={lst}')
    assert [m['id'] for m in r.get_json()['memos']] == [mid]


def test_bought_item_moves_to_completed_and_can_come_back(client):
    mid = _create(client, type='grocery')
    assert client.post(f'/api/memos/{mid}/complete', json={}).status_code == 200
    assert _ids(client, 'grocery') == [] and _ids(client, 'completed') == [mid]
    assert client.put(f'/api/memos/{mid}', json={'status': 'active'}).status_code == 200
    assert _ids(client, 'grocery') == [mid]


def test_changing_type_moves_between_inbox_and_shopping(client):
    mid = _create(client, type='errand')
    assert _ids(client, 'inbox') == [mid] and _ids(client, 'grocery') == []
    assert client.put(f'/api/memos/{mid}', json={'type': 'grocery'}).status_code == 200
    assert _ids(client, 'inbox') == [] and _ids(client, 'grocery') == [mid]


# ── repeat: create / update validation ────────────────────────────────────────────────────────

MON = '2026-12-07'   # Monday
THU = '2026-12-10'   # Thursday


def test_create_default_repeat_is_none(client):
    m = _get(client, _create(client, due_date=THU))
    assert (m['repeat_kind'], m['repeat_interval'], m['repeat_days']) == ('none', 1, None)


def test_create_daily_and_every_n_days(client):
    m = _get(client, _create(client, due_date=THU, repeat_kind='days'))
    assert (m['repeat_kind'], m['repeat_interval'], m['repeat_days']) == ('days', 1, None)
    m = _get(client, _create(client, due_date=THU, repeat_kind='days', repeat_interval=3))
    assert (m['repeat_kind'], m['repeat_interval']) == ('days', 3)


def test_create_weekdays_returns_sorted_list(client):
    m = _get(client, _create(client, due_date=MON, repeat_kind='weekdays', repeat_days=[5, 1, 3]))
    assert (m['repeat_kind'], m['repeat_interval'], m['repeat_days']) == ('weekdays', 1, [1, 3, 5])
    m = _get(client, _create(client, due_date=MON, repeat_kind='weekdays', repeat_days='1,3'))
    assert m['repeat_days'] == [1, 3]


def test_none_normalises_interval_and_days(client):
    m = _get(client, _create(client, due_date=THU, repeat_kind='none', repeat_interval=9, repeat_days=[4]))
    assert (m['repeat_kind'], m['repeat_interval'], m['repeat_days']) == ('none', 1, None)


@pytest.mark.parametrize('payload, code', [
    ({'due_date': THU, 'repeat_kind': 'monthly'}, 'BAD_REPEAT'),
    ({'repeat_kind': 'days'}, 'REPEAT_NEEDS_DATE'),
    ({'due_date': THU, 'repeat_kind': 'days', 'repeat_interval': 0}, 'BAD_REPEAT_INTERVAL'),
    ({'due_date': THU, 'repeat_kind': 'days', 'repeat_interval': 366}, 'BAD_REPEAT_INTERVAL'),
    ({'due_date': THU, 'repeat_kind': 'weekdays', 'repeat_interval': 53, 'repeat_days': [4]}, 'BAD_REPEAT_INTERVAL'),
    ({'due_date': THU, 'repeat_kind': 'weekdays', 'repeat_days': []}, 'BAD_REPEAT_DAYS'),
    ({'due_date': THU, 'repeat_kind': 'weekdays', 'repeat_days': [0, 8]}, 'BAD_REPEAT_DAYS'),
    ({'due_date': THU, 'repeat_kind': 'weekdays', 'repeat_days': [4, 4]}, 'BAD_REPEAT_DAYS'),
    ({'due_date': THU, 'repeat_kind': 'weekdays', 'repeat_days': [1, 3, 5]}, 'REPEAT_DATE_NOT_IN_DAYS'),
])
def test_repeat_rejected_on_create(client, payload, code):
    r = client.post('/api/memos/', json={'content': 'x', **payload})
    assert r.status_code == 400, r.get_json()
    assert r.get_json()['code'] == code
    assert client.get('/api/memos/').get_json()['total_count'] == 0


def test_update_repeat_validates_against_stored_date(client):
    mid = _create(client, due_date=THU)
    # Thursday row, Mon/Wed/Fri rule: the stored date is not in the set.
    r = client.put(f'/api/memos/{mid}', json={'repeat_kind': 'weekdays', 'repeat_days': [1, 3, 5]})
    assert r.status_code == 400 and r.get_json()['code'] == 'REPEAT_DATE_NOT_IN_DAYS'
    r = client.put(f'/api/memos/{mid}', json={'repeat_kind': 'weekdays', 'repeat_days': [4]})
    assert r.status_code == 200
    assert _get(client, mid)['repeat_days'] == [4]


def test_update_clearing_date_of_repeating_memo_is_rejected(client):
    mid = _create(client, due_date=THU, repeat_kind='days', repeat_interval=2)
    r = client.put(f'/api/memos/{mid}', json={'due_date': None})
    assert r.status_code == 400 and r.get_json()['code'] == 'REPEAT_NEEDS_DATE'
    assert _get(client, mid)['due_date'] == THU
    # Clearing the date together with the repeat is fine.
    assert client.put(f'/api/memos/{mid}', json={'due_date': None, 'repeat_kind': 'none'}).status_code == 200
    m = _get(client, mid)
    assert m['due_date'] is None and m['repeat_kind'] == 'none' and m['repeat_interval'] == 1


def test_update_unrelated_field_does_not_touch_repeat(client):
    mid = _create(client, due_date=MON, repeat_kind='weekdays', repeat_days=[1, 3])
    assert client.put(f'/api/memos/{mid}', json={'content': 'renamed'}).status_code == 200
    m = _get(client, mid)
    assert m['content'] == 'renamed' and m['repeat_kind'] == 'weekdays' and m['repeat_days'] == [1, 3]


def test_update_repeat_needs_a_date_when_row_has_none(client):
    mid = _create(client)
    r = client.put(f'/api/memos/{mid}', json={'repeat_kind': 'days'})
    assert r.status_code == 400 and r.get_json()['code'] == 'REPEAT_NEEDS_DATE'
    # Sending the date in the same request works.
    assert client.put(f'/api/memos/{mid}', json={'repeat_kind': 'days', 'due_date': THU}).status_code == 200
    assert _get(client, mid)['repeat_kind'] == 'days'


# ── repeat: /complete creates the next occurrence ─────────────────────────────────────────────────

@pytest.fixture
def today(monkeypatch):
    """Pin Chicago 'today'. Returns a setter taking a date."""
    from datetime import datetime, timezone

    def pin(d):
        # Noon Chicago on that day, expressed in UTC (CST = UTC-6).
        monkeypatch.setattr(db, '_utc_now', lambda: datetime(d.year, d.month, d.day, 18, 0, tzinfo=timezone.utc))
    return pin


def _complete(client, mid):
    r = client.post(f'/api/memos/{mid}/complete', json={})
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def test_complete_plain_memo_has_no_next(client):
    mid = _create(client, due_date=THU)
    d = _complete(client, mid)
    assert d['next_memo'] is None
    assert client.get('/api/memos/').get_json()['total_count'] == 1


def test_complete_daily_creates_tomorrow_and_copies_fields(client, today):
    today(date(2026, 12, 10))
    r = client.post('/api/memos/lists', json={'name': 'Home'})
    lid = r.get_json()['list']['id']
    mid = _create(client, content='water plants', type='errand', priority='high', tags=['a', 'b'],
                  due_date=THU, due_time='08:30', list_id=lid, repeat_kind='days')
    d = _complete(client, mid)
    nxt = d['next_memo']
    assert nxt and nxt['id'] != mid
    assert nxt['due_date'] == '2026-12-11'
    assert nxt['status'] == 'active' and nxt['completed_at'] is None
    for k in ('content', 'type', 'priority', 'tags', 'due_time', 'list_id', 'list_name',
              'repeat_kind', 'repeat_interval', 'repeat_days'):
        assert nxt[k] == _get(client, mid)[k], k
    assert nxt['list_name'] == 'Home' and nxt['due_time'] == '08:30'
    done = _get(client, mid)
    assert done['status'] == 'completed' and done['completed_at']
    assert done['due_date'] == THU                         # history keeps its own date
    assert _ids(client, 'completed') == [mid]
    assert _ids(client, 'tomorrow') == [nxt['id']]


def test_complete_every_n_days(client, today):
    today(date(2026, 12, 10))
    mid = _create(client, due_date=THU, repeat_kind='days', repeat_interval=3)
    assert _complete(client, mid)['next_memo']['due_date'] == '2026-12-13'


def test_complete_month_end_and_leap_day(client, today):
    today(date(2026, 1, 30))
    mid = _create(client, due_date='2026-01-30', repeat_kind='days', repeat_interval=3)
    assert _complete(client, mid)['next_memo']['due_date'] == '2026-02-02'
    today(date(2028, 2, 28))
    mid = _create(client, due_date='2028-02-28', repeat_kind='days')
    assert _complete(client, mid)['next_memo']['due_date'] == '2028-02-29'


def test_complete_monthly_goes_back_to_the_31st_even_after_an_edit(client, today):
    today(date(2027, 1, 31))
    mid = _create(client, due_date='2027-01-31', repeat_kind='months')
    feb = _complete(client, mid)['next_memo']
    assert (feb['due_date'], feb['repeat_kind'], feb['repeat_days']) == ('2027-02-28', 'months', [31])
    # The editor sends the whole row back, the date unchanged.
    sent = {k: feb[k] for k in ('due_date', 'repeat_kind', 'repeat_interval', 'repeat_days')}
    assert client.put(f"/api/memos/{feb['id']}", json={'content': 'rent', **sent}).status_code == 200
    today(date(2027, 2, 28))
    assert _complete(client, feb['id'])['next_memo']['due_date'] == '2027-03-31'


def test_complete_weekday_set_walks_mon_wed_fri(client, today):
    today(date(2026, 12, 7))
    mid = _create(client, due_date=MON, repeat_kind='weekdays', repeat_days=[1, 3, 5])
    n1 = _complete(client, mid)['next_memo']
    assert n1['due_date'] == '2026-12-09' and n1['repeat_days'] == [1, 3, 5]
    today(date(2026, 12, 9))
    n2 = _complete(client, n1['id'])['next_memo']
    assert n2['due_date'] == '2026-12-11'
    today(date(2026, 12, 11))
    n3 = _complete(client, n2['id'])['next_memo']
    assert n3['due_date'] == '2026-12-14'


def test_complete_overdue_daily_yields_one_row_today(client, today):
    today(date(2026, 12, 15))
    mid = _create(client, due_date='2026-12-01', repeat_kind='days')
    assert _complete(client, mid)['next_memo']['due_date'] == '2026-12-15'
    assert client.get('/api/memos/?status=active').get_json()['total_count'] == 1


def test_complete_overdue_weekdays_skips_to_today_or_later(client, today):
    today(date(2026, 12, 17))   # Thursday
    mid = _create(client, due_date=MON, repeat_kind='weekdays', repeat_days=[1, 3, 5])
    assert _complete(client, mid)['next_memo']['due_date'] == '2026-12-18'


def test_complete_is_idempotent(client, today):
    today(date(2026, 12, 10))
    mid = _create(client, due_date=THU, repeat_kind='days')
    first = _complete(client, mid)
    assert first['next_memo']
    second = _complete(client, mid)
    assert second['next_memo'] is None
    assert client.get('/api/memos/?status=active').get_json()['total_count'] == 1


def test_complete_twice_at_db_level_creates_one_successor(engine, today):
    today(date(2026, 12, 10))
    mid = db.create_memo('a', 'daily', due_date=THU, repeat_kind='days', repeat_interval=1)
    found1, next1 = db.complete_memo(mid, 'a')
    found2, next2 = db.complete_memo(mid, 'a')
    assert found1 and next1 and next1['due_date'] == '2026-12-11'
    assert found2 and next2 is None
    rows, total = db.get_memos('a')
    assert total == 2
    assert sorted(r['status'] for r in rows) == ['active', 'completed']


def test_complete_skips_successor_when_row_flips_underneath(engine, today, monkeypatch):
    """Another request completes the row between our read and our UPDATE: the
    conditional UPDATE matches nothing, so no successor is inserted."""
    from datetime import datetime as real_datetime
    today(date(2026, 12, 10))
    mid = db.create_memo('a', 'daily', due_date=THU, repeat_kind='days', repeat_interval=1)

    fired = []

    class Clock:
        # complete_memo reads `datetime.now()` right after loading the row and
        # right before the UPDATE; flip the row on a second connection there.
        # Fires once (column defaults call datetime.now too) and uses raw SQL
        # so no ORM default re-enters this hook.
        @staticmethod
        def now(tz=None):
            if not fired:
                fired.append(True)
                with engine.begin() as conn:
                    conn.execute(text("UPDATE memos SET status = 'completed' WHERE id = :id"), {'id': mid})
            return real_datetime.now(tz)

    monkeypatch.setattr(db, 'datetime', Clock)
    found, nxt = db.complete_memo(mid, 'a')
    assert found and nxt is None
    assert db.get_memos('a')[1] == 1
    assert db.get_memo_by_id(mid, 'a')['status'] == 'completed'


def test_uncomplete_keeps_the_generated_next_row(client, today):
    today(date(2026, 12, 10))
    mid = _create(client, due_date=THU, repeat_kind='days')
    nxt = _complete(client, mid)['next_memo']
    assert client.put(f'/api/memos/{mid}', json={'status': 'active'}).status_code == 200
    ids = {m['id'] for m in client.get('/api/memos/?status=active').get_json()['memos']}
    assert ids == {mid, nxt['id']}


def test_delete_removes_only_that_row(client, today):
    today(date(2026, 12, 10))
    mid = _create(client, due_date=THU, repeat_kind='days')
    nxt = _complete(client, mid)['next_memo']
    assert client.delete(f'/api/memos/{nxt["id"]}').status_code == 200
    assert _get(client, mid)['status'] == 'completed'
    assert client.get('/api/memos/').get_json()['total_count'] == 1


def test_complete_other_users_memo_404(client):
    mid = _create(client, due_date=THU, repeat_kind='days')
    with client.session_transaction() as s:
        s['session_token'] = 'tok-b'
    assert client.post(f'/api/memos/{mid}/complete', json={}).status_code == 404


# ── Chicago day boundary ─────────────────────────────────────────────────────────────────────────

def test_views_use_chicago_date_at_2330(client, monkeypatch):
    """At 23:30 Chicago on Dec 10 the UTC clock already says Dec 11 05:30.
    The today / tomorrow / week views must still treat Dec 10 as today."""
    from datetime import datetime, timezone
    monkeypatch.setattr(db, '_utc_now', lambda: datetime(2026, 12, 11, 5, 30, tzinfo=timezone.utc))
    assert db._chicago_today() == date(2026, 12, 10)
    d10 = _create(client, due_date='2026-12-10')
    d11 = _create(client, due_date='2026-12-11')
    d17 = _create(client, due_date='2026-12-17')
    d18 = _create(client, due_date='2026-12-18')
    assert _ids(client, 'today') == [d10]
    assert _ids(client, 'tomorrow') == [d11]
    assert set(_ids(client, 'week')) == {d10, d11, d17}
    assert d18 not in _ids(client, 'week')


def test_complete_uses_chicago_today_as_floor(client, monkeypatch):
    """Same clock: a daily memo due Dec 9 completed at 23:30 Chicago Dec 10 moves
    to Dec 10 (today), not Dec 11 as a UTC-based today would force."""
    from datetime import datetime, timezone
    monkeypatch.setattr(db, '_utc_now', lambda: datetime(2026, 12, 11, 5, 30, tzinfo=timezone.utc))
    mid = _create(client, due_date='2026-12-09', repeat_kind='days')
    assert _complete(client, mid)['next_memo']['due_date'] == '2026-12-10'


def test_migration_skips_missing_table(tmp_path, monkeypatch):
    eng = create_engine(f'sqlite:///{tmp_path}/empty.db')
    monkeypatch.setattr(db, 'engine', eng)
    db._migrate_memo_due_time()          # no memos table yet: nothing to do, no error
    with eng.connect() as conn:
        assert conn.exec_driver_sql('PRAGMA table_info(memos)').fetchall() == []
