"""Task board: requests ("need help") and offers ("I can help").

Run:  python -m pytest tests/test_tasks_kind.py -q
Real routes and real SQLite in a temp file; the session is a real row.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from Backend.Controller import (market_db, market_task_controller, market_task_db,
                                moderation_db)

BASE = '/api/market/tasks/'

# The table as it stood before `kind`, copied from the previous model's DDL.
OLD_DDL = '''CREATE TABLE tasks (
    id VARCHAR(36) NOT NULL, poster_username VARCHAR(100) NOT NULL,
    title VARCHAR(200) NOT NULL, description TEXT NOT NULL,
    category VARCHAR(50) NOT NULL, bounty FLOAT NOT NULL,
    location VARCHAR(200), due_date VARCHAR(50), status VARCHAR(20) NOT NULL,
    claimed_by VARCHAR(100), created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL,
    PRIMARY KEY (id))'''
OLD_INDEX = 'CREATE INDEX ix_tasks_poster_username ON tasks (poster_username)'


@pytest.fixture
def engine(tmp_path, monkeypatch):
    eng = create_engine(f'sqlite:///{tmp_path}/tasks.db')
    for module in (market_db, market_task_db, moderation_db):
        monkeypatch.setattr(module, 'engine', eng)
        monkeypatch.setattr(module, 'Session', sessionmaker(bind=eng))
    yield eng
    eng.dispose()


@pytest.fixture
def api(engine):
    market_db.Base.metadata.create_all(engine)
    moderation_db.init_moderation_db()
    for name, display in (('alice', 'Alice Wang'), ('bob', 'Bob Smith')):
        market_db.db_create_user(name, 'TestPassword123', 'user', display_name=display)
        market_db.db_create_session(name, name, datetime.utcnow() + timedelta(days=1))
    app = Flask(__name__)
    app.secret_key = 'tasks-kind-test'
    app.register_blueprint(market_task_controller.task_bp)
    client = app.test_client()

    def call(method, path='', user='alice', **kwargs):
        with client.session_transaction() as state:
            state.clear()
            if user:
                state['session_token'] = user
        return client.open(BASE + path, method=method, **kwargs)
    return call


def post(api, user='alice', **extra):
    body = {'title': 'Airport ride', 'description': 'Any weekend', 'category': 'airport',
            'bounty': 30, **extra}
    return api('POST', user=user, json=body)


def ids(response):
    return {t['id'] for t in response.json['tasks']}


# ── Create ────────────────────────────────────────────────────────────────

def test_create_stores_the_kind_and_defaults_to_request(api):
    assert post(api, kind='offer').json['task']['kind'] == 'offer'
    assert post(api, kind='request').json['task']['kind'] == 'request'
    old_client = post(api)
    assert old_client.status_code == 201
    assert old_client.json['task']['kind'] == 'request'


@pytest.mark.parametrize('kind', ['', 'OFFER', 'both', None, 1, [], {}, True])
def test_create_refuses_an_unknown_kind_and_writes_nothing(api, kind):
    r = post(api, kind=kind)
    assert r.status_code == 400
    assert r.json['ok'] is False and r.json['code'] == 'BAD_KIND' and r.json['error']
    assert api('GET', 'my').json['tasks'] == []


def test_a_free_offer_is_allowed(api):
    assert post(api, kind='offer', bounty=0).json['task']['bounty'] == 0


# ── Limits, on create and on edit ─────────────────────────────────────────

def refused(api, tid, body, code, **kwargs):
    """Both write routes answer 400 with `code`, and nothing changes."""
    before = api('GET', 'my').json
    for method, path in (('POST', ''), ('PUT', tid)):
        r = api(method, path, **(kwargs or {'json': body}))
        assert (r.status_code, r.json['code']) == (400, code), method
    assert api('GET', 'my').json == before


FULL = {'title': 'Ride', 'description': 'Any day', 'category': 'airport', 'bounty': 5}


@pytest.mark.parametrize('raw', ['"inf"', '"-inf"', '"nan"', '1e999', '-1e999', 'NaN', 'Infinity',
                                 '1' + '0' * 400, '-1', '100000.01', '"abc"', '""', 'null', '[]', '{}'])
def test_an_amount_must_be_finite_and_in_range(api, raw):
    tid = post(api, kind='offer').json['task']['id']
    body = '{"title":"Ride","description":"Any day","category":"airport","bounty":%s}' % raw
    refused(api, tid, None, 'AMOUNT_INVALID', data=body, content_type='application/json')


def test_amount_limits_are_inclusive(api):
    for amount in (0, 100000, '25.5'):
        task = post(api, bounty=amount).json['task']
        assert task['bounty'] == float(amount)
        assert api('PUT', task['id'], json={'bounty': amount}).json['task']['bounty'] == float(amount)


@pytest.mark.parametrize('field,limit,code', [
    ('title', 200, 'TITLE_TOO_LONG'), ('description', 5000, 'DESCRIPTION_TOO_LONG'),
    ('location', 200, 'LOCATION_TOO_LONG'), ('due_date', 50, 'BAD_DUE_DATE')])
def test_text_limits(api, field, limit, code):
    tid = post(api).json['task']['id']
    assert post(api, **{field: '长' * limit}).status_code == 201
    assert api('PUT', tid, json={field: '长' * limit}).status_code == 200
    refused(api, tid, {**FULL, field: '长' * (limit + 1)}, code)


@pytest.mark.parametrize('raw', ['[]', '[1]', '"text"', '5', 'null', 'true', '{broken', ''])
def test_a_body_that_is_not_an_object_is_a_400(api, raw):
    tid = post(api).json['task']['id']
    refused(api, tid, None, 'INVALID_JSON', data=raw, content_type='application/json')


# ── Read ──────────────────────────────────────────────────────────────────

def test_list_filters_by_kind_and_combines_with_category_and_search(api):
    ride = post(api, kind='offer').json['task']['id']
    move = post(api, kind='offer', category='moving', title='Moving').json['task']['id']
    need = post(api, kind='request').json['task']['id']
    assert ids(api('GET')) == {ride, move, need}
    assert ids(api('GET', '?kind=offer')) == {ride, move}
    assert ids(api('GET', '?kind=request')) == {need}
    assert ids(api('GET', '?kind=')) == {ride, move, need}
    assert ids(api('GET', '?kind=offer&category=airport')) == {ride}
    assert ids(api('GET', '?kind=offer&search=moving')) == {move}
    assert ids(api('GET', '?kind=offer', user=None)) == {ride, move}
    bad = api('GET', '?kind=nope')
    assert bad.status_code == 400 and bad.json['code'] == 'BAD_KIND'


def test_every_payload_carries_the_kind(api):
    tid = post(api, kind='offer').json['task']['id']
    assert api('GET', tid).json['task']['kind'] == 'offer'
    for path in ('', 'my', 'user/alice'):
        assert [t['kind'] for t in api('GET', path).json['tasks']] == ['offer']
    edited = api('PUT', tid, json={'title': 'New title', 'kind': 'request'})
    assert edited.json['task']['title'] == 'New title'
    assert edited.json['task']['kind'] == 'offer', 'the kind is fixed once posted'


# ── Lifecycles ────────────────────────────────────────────────────────────

def test_offer_closes_and_reopens_and_only_for_its_poster(api):
    tid = post(api, kind='offer').json['task']['id']
    denied = api('POST', f'{tid}/close', user='bob')
    assert denied.status_code == 404 and denied.json['code'] == 'TASK_NOT_FOUND'
    assert api('POST', f'{tid}/close', user=None).status_code == 401
    already_open = api('POST', f'{tid}/reopen')
    assert already_open.status_code == 404 and already_open.json['code'] == 'TASK_NOT_FOUND'

    assert api('POST', f'{tid}/close').json == {'ok': True}
    assert ids(api('GET')) == set()
    assert api('GET', 'my').json['tasks'][0]['status'] == 'closed'
    assert api('GET', 'stats').json['stats']['closed'] == 1
    assert api('POST', f'{tid}/close').status_code == 404, 'already closed'
    assert api('POST', f'{tid}/reopen', user='bob').status_code == 404

    assert api('POST', f'{tid}/reopen').json == {'ok': True}
    assert ids(api('GET')) == {tid}


def test_offer_cannot_enter_the_request_flow(api):
    tid = post(api, kind='offer').json['task']['id']
    assert api('POST', f'{tid}/in-progress').status_code == 404
    assert api('POST', f'{tid}/complete').status_code == 404
    assert api('GET', tid).json['task']['status'] == 'open'


def test_request_flow_is_unchanged(api):
    tid = post(api).json['task']['id']
    assert api('POST', f'{tid}/close').status_code == 404
    assert api('POST', f'{tid}/reopen').status_code == 404
    assert api('POST', f'{tid}/in-progress', user='bob').status_code == 404
    assert api('POST', f'{tid}/in-progress').json == {'ok': True}
    assert ids(api('GET')) == set()
    assert api('POST', f'{tid}/complete').json == {'ok': True}
    assert api('POST', f'{tid}/complete').status_code == 404
    stats = api('GET', 'stats').json['stats']
    assert (stats['completed'], stats['total_paid']) == (1, 30)
    direct = post(api).json['task']['id']
    assert api('POST', f'{direct}/complete').json == {'ok': True}, 'open -> completed still allowed'
    assert api('DELETE', tid).json == {'ok': True}


# ── Migration ─────────────────────────────────────────────────────────────

def old_table(engine, ddl=OLD_DDL):
    now = '2026-11-02 10:00:00.000000'
    rows = [(f'old-{i}', 'alice', f'Task {i}', '描述', 'grocery', 5.5 * i, status, now, now)
            for i, status in enumerate(('open', 'in_progress', 'completed', 'cancelled'))]
    with engine.begin() as conn:
        conn.execute(text(ddl))
        conn.execute(text(OLD_INDEX))
        for r in rows:
            conn.exec_driver_sql(
                'INSERT INTO tasks (id, poster_username, title, description, category, bounty,'
                ' status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)', r)
    return snapshot(engine)


def snapshot(engine):
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(text('SELECT * FROM tasks ORDER BY id')).mappings()]


def test_migration_marks_old_rows_as_requests_and_keeps_their_data(engine):
    before = old_table(engine)
    market_task_db.init_task_db()

    column = {c['name']: c for c in inspect(engine).get_columns('tasks')}['kind']
    assert column['nullable'] is False and column['default'] == "'request'"
    after = snapshot(engine)
    assert [r.pop('kind') for r in after] == ['request'] * 4
    assert after == before

    market_db.User.__table__.create(engine)
    assert {t['kind'] for t in market_task_db.get_my_tasks('alice')} == {'request'}
    assert [t['id'] for t in market_task_db.get_all_tasks(kind='request')] == ['old-0']

    # A second start changes nothing, not even the schema text.
    with engine.connect() as conn:
        schema = conn.execute(text("SELECT sql FROM sqlite_master ORDER BY name")).all()
    rows = snapshot(engine)
    market_task_db.init_task_db()
    assert snapshot(engine) == rows
    with engine.connect() as conn:
        assert conn.execute(text("SELECT sql FROM sqlite_master ORDER BY name")).all() == schema


def test_a_normal_start_takes_no_write_lock(engine):
    seen = []
    event.listen(engine, 'before_cursor_execute',
                 lambda conn, cur, statement, *rest: seen.append(statement.upper()))

    def writes():
        return [s for s in seen if s.startswith(('BEGIN IMMEDIATE', 'ALTER'))]

    old_table(engine)
    market_task_db.init_task_db()
    assert [s.split()[0] for s in writes()] == ['BEGIN', 'ALTER']
    seen.clear()
    market_task_db.init_task_db()
    assert seen and writes() == []


def test_an_older_build_can_still_insert_after_the_migration(engine):
    """Rolling the code back leaves the column; its default covers the gap."""
    old_table(engine)
    market_task_db.init_task_db()
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO tasks (id, poster_username, title, description, category, bounty, status,"
            " created_at, updated_at) VALUES ('rb','alice','t','d','other',1,'open','x','x')"))
        assert conn.execute(text("SELECT kind FROM tasks WHERE id='rb'")).scalar() == 'request'


def test_migration_also_adds_the_columns_the_old_code_never_did(engine):
    ddl = OLD_DDL.replace('location VARCHAR(200), ', '').replace('claimed_by VARCHAR(100), ', '')
    old_table(engine, ddl)
    market_task_db.init_task_db()
    assert {'location', 'claimed_by', 'kind'} <= {c['name'] for c in inspect(engine).get_columns('tasks')}


def test_workers_starting_together_migrate_once(engine):
    old_table(engine)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: market_task_db.init_task_db(), range(4)))
    assert [r['kind'] for r in snapshot(engine)] == ['request'] * 4


def test_a_failed_migration_raises_instead_of_passing_silently(engine, monkeypatch):
    before = old_table(engine)
    monkeypatch.setattr(market_task_db, '_TASK_COLUMNS',
                        (('kind', "VARCHAR(20) NOT NULL DEFAULT 'request'"),
                         ('broken', 'TEXT NOT NULL')))
    with pytest.raises(OperationalError):
        market_task_db.init_task_db()
    assert snapshot(engine) == before, 'the whole migration rolls back'


def test_a_new_database_matches_a_migrated_one(engine):
    market_task_db.init_task_db()
    column = {c['name']: c for c in inspect(engine).get_columns('tasks')}['kind']
    assert column['nullable'] is False and column['default'] == "'request'"


# ── Search ────────────────────────────────────────────────────────────────

def test_search_finds_the_text_anywhere_and_takes_wildcards_literally(api):
    post(api, title='Airport ride', description='Any weekend')
    post(api, title='Split 50% off', description='plain')

    def found(q):
        return [t['title'] for t in api('GET', query_string={'search': q}).json['tasks']]

    assert found('PORT') == ['Airport ride']
    assert found('week') == ['Airport ride']
    assert found('%') == ['Split 50% off']
    assert found('_') == []
