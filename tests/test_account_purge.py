"""Account deletion: every table, on an isolated SQLite file.

The schema is whatever the db modules declare, so a table added later is in
these tests the day it is added: `test_every_table_is_classified` fails until
somebody decides what deleting an account does to it.
"""
import importlib
import pkgutil
from datetime import date, datetime, timedelta

import pytest
from flask import Flask
from sqlalchemy import Boolean, Date, DateTime, Float, Integer, create_engine, text
from sqlalchemy.orm import sessionmaker

import Backend.Controller as controllers
from Backend.Controller import auth_controller, friends_controller, market_db, moderation_db
from Backend.Controller.user_manager import user_manager
from Backend.Service import account_purge
from Backend.Service.account_purge import KEEP, NO_ACCOUNT, PURGE, SPECIAL, TOMBSTONE_NAME, purge_user

PASSWORD = 'TestPassword123'


def _bases():
    found = []
    names = [m.name for m in pkgutil.iter_modules(controllers.__path__, 'Backend.Controller.')]
    for name in names + ['Backend.Service.ai.usage']:
        module = importlib.import_module(name)
        base = getattr(module, 'Base', None)
        if base is not None and hasattr(base, 'metadata') and base not in found:
            found.append(base)
    return found


def _tables():
    return {name: table for base in _bases() for name, table in base.metadata.tables.items()}


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/purge.db', connect_args={'check_same_thread': False})
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    # moderation_db took its own references to both when it was imported;
    # without this the chat routes would read the machine's real database.
    monkeypatch.setattr(moderation_db, 'engine', engine)
    monkeypatch.setattr(moderation_db, 'Session', sessionmaker(bind=engine))
    monkeypatch.setattr(account_purge, 'BASE_DIR', str(tmp_path))
    for base in _bases():
        base.metadata.create_all(engine)
    for name, role in [('amy', 'user'), ('bob', 'user'), ('horizon', 'horizon')]:
        market_db.db_create_user(name, user_manager.hash_password(PASSWORD), role,
                                 email=f'{name}@example.com', display_name=name.title())
    yield engine
    engine.dispose()


_n = [0]


def _fill(table, **given):
    """One row with every NOT NULL column filled, distinct on every call."""
    _n[0] += 1
    n = _n[0]
    row = {}
    for col in table.columns:
        if col.name in given:
            row[col.name] = given[col.name]
        elif col.primary_key and isinstance(col.type, Integer) and len(table.primary_key.columns) == 1:
            continue
        elif col.nullable and not col.primary_key:
            continue
        elif isinstance(col.type, Boolean):
            row[col.name] = False
        elif isinstance(col.type, Integer):
            row[col.name] = n
        elif isinstance(col.type, Float):
            row[col.name] = float(n)
        elif isinstance(col.type, DateTime):
            row[col.name] = datetime.utcnow() + timedelta(seconds=n)
        elif isinstance(col.type, Date):
            row[col.name] = date(2026, 1, 1) + timedelta(days=n)
        else:
            row[col.name] = f'v{n}'
    return row


def _insert(conn, table, **given):
    conn.execute(table.insert().values(**_fill(table, **given)))


def _count(conn, table, where='1=1', **params):
    return conn.execute(text(f'SELECT COUNT(*) FROM "{table}" WHERE {where}'), params).scalar()


def test_every_table_is_classified():
    known = set(PURGE) | set(KEEP) | SPECIAL | NO_ACCOUNT
    assert set(_tables()) - known == set(), 'decide what deleting an account does to these tables'
    for table, columns in PURGE.items():
        assert table in _tables(), table
        for column in columns:
            assert column in _tables()[table].columns, f'{table}.{column}'


def test_purge_deletes_what_is_theirs_and_nothing_of_anyone_else(db):
    tables = _tables()
    with db.begin() as conn:
        for name, columns in PURGE.items():
            for column in columns:
                _insert(conn, tables[name], **{column: 'amy'})
            _insert(conn, tables[name], **{c: 'bob' for c in columns})
    report = purge_user('amy')
    assert report['ok']
    with db.connect() as conn:
        for name, columns in PURGE.items():
            mine = ' OR '.join(f'"{c}" = \'amy\'' for c in columns)
            assert _count(conn, name, mine) == 0, name
            assert _count(conn, name) == 1, f'{name}: the other member\'s row must stay'
            assert report['deleted'][name] == len(columns), name


def test_tombstone_keeps_the_name_and_nothing_else(db):
    with db.begin() as conn:
        conn.execute(text("UPDATE user SET phone='555', wechat='w', address='1 St', bio='hi', "
                          "avatar_url='https://cdn.example/avatars/amy.jpg' WHERE username='amy'"))
    report = purge_user('amy')
    assert report['ok'] and report['files']['r2_deleted'] + report['files']['r2_failed'] == 1
    user = market_db.db_get_user('amy')
    assert user['role'] == 'deleted' and user['is_active'] in (False, 0)
    assert user['display_name'] == TOMBSTONE_NAME and user['password'] == ''
    for field in ('email', 'phone', 'wechat', 'address', 'bio', 'contact_info', 'gender', 'birthday'):
        assert user[field] == '', field
    assert user['avatar_url'] is None
    assert user_manager.authenticate_user('amy', PASSWORD) == (False, None)
    assert user_manager.authenticate_user('amy', '') == (False, None)
    assert user_manager.check_permission('amy', 'read') is False
    ok, code, _ = user_manager.create_user_coded('amy', PASSWORD, 'user')
    assert (ok, code) == (False, 'USERNAME_TAKEN')
    ok, code, _ = user_manager.create_user_coded('AMY', PASSWORD, 'user')
    assert (ok, code) == (False, 'USERNAME_TAKEN')
    assert [u['username'] for u in market_db.db_search_users('amy')] == []


def test_second_run_root_and_unknown_touch_nothing(db):
    assert purge_user('amy')['ok']
    assert purge_user('amy')['code'] == 'ALREADY_DELETED'
    assert purge_user('horizon')['code'] == 'ROOT_ACCOUNT'
    assert purge_user('nobody')['code'] == 'USER_NOT_FOUND'
    assert market_db.db_get_user('horizon')['role'] == 'horizon'


def test_what_others_depend_on_stays(db):
    t = _tables()
    with db.begin() as conn:
        _insert(conn, t['messages'], id='m1', username='amy', display_name='Amy', content='hello')
        _insert(conn, t['private_chat_messages'], sender='amy', content='hi bob')
        _insert(conn, t['group_messages'], sender='amy', content='hi all')
        _insert(conn, t['reviews'], from_user='amy', to_user='bob')
        _insert(conn, t['deals'], seller='amy', buyer='bob')
        _insert(conn, t['profile_wall'], id='w-on-bob', profile_user='bob', author='amy')
        _insert(conn, t['profile_wall'], id='w-on-amy', profile_user='amy', author='bob')
        _insert(conn, t['reports'], reporter='bob', target_owner='amy')
        _insert(conn, t['market_meetups'], id='mt1', seller='amy', buyer='bob', status='accepted')
        _insert(conn, t['market_meetups'], id='mt2', seller='bob', buyer='amy', status='declined')
        _insert(conn, t['tasks'], id='t-bob', poster_username='bob', claimed_by='amy')
    purge_user('amy')
    with db.connect() as conn:
        assert conn.execute(text("SELECT display_name FROM messages WHERE id='m1'")).scalar() == TOMBSTONE_NAME
        for table in ('private_chat_messages', 'group_messages', 'reviews', 'deals', 'reports'):
            assert _count(conn, table) == 1, table
        assert [r[0] for r in conn.execute(text('SELECT id FROM profile_wall'))] == ['w-on-bob']
        assert dict(conn.execute(text('SELECT id, status FROM market_meetups')).all()) == {
            'mt1': 'cancelled', 'mt2': 'declined'}
        assert conn.execute(text("SELECT claimed_by FROM tasks WHERE id='t-bob'")).scalar() is None


def test_listings_go_with_their_photos(db, monkeypatch):
    t = _tables()
    deleted = []
    from Backend.Controller import r2_manager
    monkeypatch.setattr(r2_manager, 'delete_image', lambda key: deleted.append(key) or True)
    with db.begin() as conn:
        _insert(conn, t['listings'], id='L1', seller_username='amy', status='active')
        _insert(conn, t['listings'], id='L2', seller_username='bob', status='reserved', reserved_for='amy')
        _insert(conn, t['listing_images'], listing_id='L1', r2_key='listings/a.jpg')
        _insert(conn, t['listing_images'], listing_id='L2', r2_key='listings/b.jpg')
        _insert(conn, t['rail_impressions'], listing_id='L1')
        _insert(conn, t['listing_clicks'], listing_id='L1', username='bob')
        _insert(conn, t['listing_offers'], listing_id='L2', seller='bob', buyer='amy')
        _insert(conn, t['sublets'], id='S1', owner_username='amy')
        _insert(conn, t['sublet_images'], sublet_id='S1', r2_key='sublets/s.jpg')
    report = purge_user('amy')
    assert sorted(deleted) == ['listings/a.jpg', 'sublets/s.jpg']
    assert report['files']['r2_deleted'] == 2
    with db.connect() as conn:
        assert conn.execute(text('SELECT id, status, reserved_for FROM listings')).all() == [('L2', 'active', None)]
        assert _count(conn, 'listing_images') == 1
        for table in ('rail_impressions', 'listing_clicks', 'listing_offers', 'sublets', 'sublet_images'):
            assert _count(conn, table) == 0, table


def test_a_failing_r2_is_reported_not_raised(db, monkeypatch):
    t = _tables()
    from Backend.Controller import r2_manager
    def boom(key):
        raise RuntimeError('no bucket')
    monkeypatch.setattr(r2_manager, 'delete_image', boom)
    with db.begin() as conn:
        _insert(conn, t['listings'], id='L1', seller_username='amy')
        _insert(conn, t['listing_images'], listing_id='L1', r2_key='listings/a.jpg')
    report = purge_user('amy')
    assert report['ok'] and report['files']['r2_failed'] == 1
    assert market_db.db_get_user('amy')['role'] == 'deleted'


def test_groups_trips_and_bills_pass_to_a_member_or_close(db):
    t = _tables()
    now = datetime.utcnow()
    with db.begin() as conn:
        _insert(conn, t['groups'], id='g-shared', owner='amy')
        _insert(conn, t['group_members'], group_id='g-shared', username='amy', role='owner', joined_at=now)
        _insert(conn, t['group_members'], group_id='g-shared', username='bob', role='member',
                joined_at=now + timedelta(seconds=5))
        _insert(conn, t['group_messages'], group_id='g-shared', sender='amy')
        _insert(conn, t['groups'], id='g-solo', owner='amy')
        _insert(conn, t['group_members'], group_id='g-solo', username='amy', role='owner')
        _insert(conn, t['group_messages'], group_id='g-solo', sender='amy')

        _insert(conn, t['bill_splits'], id='BSHARE', created_by='amy')
        _insert(conn, t['bill_members'], bill_id='BSHARE', username='amy')
        _insert(conn, t['bill_members'], bill_id='BSHARE', username='bob')
        _insert(conn, t['bill_participants'], bill_id='BSHARE', name='Amy', username='amy')
        _insert(conn, t['bill_expenses'], bill_id='BSHARE', paid_by='Amy')
        _insert(conn, t['bill_splits'], id='BSOLO1', created_by='amy')
        _insert(conn, t['bill_participants'], bill_id='BSOLO1', name='Amy', username='amy')
        _insert(conn, t['bill_expenses'], bill_id='BSOLO1', paid_by='Amy')

        _insert(conn, t['bill_splits'], id='BTRIP1', created_by='amy')
        _insert(conn, t['travel_plans'], id='PSHARE', created_by='amy', bill_id='BTRIP1')
        _insert(conn, t['travel_plan_members'], plan_id='PSHARE', username='bob')
        _insert(conn, t['travel_entries'], plan_id='PSHARE')
        _insert(conn, t['bill_splits'], id='BTRIP2', created_by='amy')
        _insert(conn, t['travel_plans'], id='PSOLO1', created_by='amy', bill_id='BTRIP2')
        _insert(conn, t['travel_entries'], plan_id='PSOLO1')
        _insert(conn, t['travel_guides'], plan_id='PSOLO1', author='amy')
    report = purge_user('amy')
    assert {(x['kind'], x['id'], x['to']) for x in report['transferred']} == {
        ('group', 'g-shared', 'bob'), ('bill', 'BSHARE', 'bob'), ('trip', 'PSHARE', 'bob')}
    with db.connect() as conn:
        assert conn.execute(text('SELECT id, owner FROM groups')).all() == [('g-shared', 'bob')]
        assert conn.execute(text('SELECT username, role FROM group_members')).all() == [('bob', 'owner')]
        assert _count(conn, 'group_messages') == 1                      # the shared group keeps its talk
        assert dict(conn.execute(text('SELECT id, created_by FROM bill_splits')).all()) == {
            'BSHARE': 'bob', 'BTRIP1': 'bob'}
        assert conn.execute(text('SELECT bill_id, name, username FROM bill_participants')).all() == [
            ('BSHARE', 'Amy', None)]                                    # ledger line stays, unlinked
        assert conn.execute(text('SELECT bill_id FROM bill_expenses')).all() == [('BSHARE',)]
        assert conn.execute(text('SELECT id, created_by FROM travel_plans')).all() == [('PSHARE', 'bob')]
        assert conn.execute(text('SELECT plan_id FROM travel_entries')).all() == [('PSHARE',)]
        assert _count(conn, 'travel_guides') == 0


def test_notes_file_goes(db, tmp_path):
    notes = tmp_path / '_data' / 'notes'
    notes.mkdir(parents=True)
    (notes / 'amy_notes.json').write_text('[]')
    (notes / 'bob_notes.json').write_text('[]')
    assert purge_user('amy')['files']['notes'] is True
    assert [p.name for p in notes.iterdir()] == ['bob_notes.json']


# ── the routes ───────────────────────────────────────────────────────────

@pytest.fixture
def api(db, monkeypatch):
    for name in ('amy', 'bob', 'horizon'):
        market_db.db_create_session(name, name, datetime.utcnow() + timedelta(days=5))
    monkeypatch.setattr(auth_controller, '_delete_attempts', {})
    app = Flask(__name__)
    app.secret_key = 'purge-test'
    app.config['TESTING'] = True
    app.register_blueprint(auth_controller.auth_bp)
    app.register_blueprint(friends_controller.friends_bp)
    client = app.test_client()

    def call(method, path, user='amy', **kwargs):
        with client.session_transaction() as state:
            state.clear()
            if user:
                state['session_token'] = user
        return client.open(path, method=method, **kwargs)
    return call


def test_delete_account_needs_the_password(api):
    wrong = api('DELETE', '/api/auth/account', json={'password': 'nope'})
    assert (wrong.status_code, wrong.get_json()['code']) == (401, 'INVALID_PASSWORD')
    again = api('DELETE', '/api/auth/account', json={'password': PASSWORD})
    assert (again.status_code, again.get_json()['code']) == (429, 'TOO_MANY')
    assert market_db.db_get_user('amy')['role'] == 'user'


def test_delete_account_signs_out_and_closes_the_profile(api):
    done = api('DELETE', '/api/auth/account', json={'password': PASSWORD})
    assert done.status_code == 200 and done.get_json()['ok']
    assert market_db.db_get_user('amy')['role'] == 'deleted'
    assert api('GET', '/api/auth/profile').status_code == 401          # the old session is gone
    login = api('POST', '/api/auth/login', user=None, json={'username': 'amy', 'password': PASSWORD})
    assert login.status_code == 401
    public = api('GET', '/api/auth/users/amy/public', user='bob')
    assert (public.status_code, public.get_json()['code']) == (404, 'USER_DELETED')


def test_root_account_and_missing_body(api):
    root = api('DELETE', '/api/auth/account', user='horizon', json={'password': PASSWORD})
    assert (root.status_code, root.get_json()['code']) == (403, 'ROOT_ACCOUNT')
    empty = api('DELETE', '/api/auth/account', user='bob')
    assert (empty.status_code, empty.get_json()['code']) == (401, 'INVALID_PASSWORD')
    assert api('DELETE', '/api/auth/account', user=None).status_code == 401


def test_admin_delete_takes_the_same_path(api):
    assert api('DELETE', '/api/auth/users/amy', user='horizon').status_code == 200
    assert market_db.db_get_user('amy')['role'] == 'deleted'
    assert api('DELETE', '/api/auth/users/amy', user='horizon').status_code == 400
    assert api('DELETE', '/api/auth/users/horizon', user='horizon').status_code == 400


def test_chat_with_a_deleted_account_is_read_only(api, db):
    t = _tables()
    with db.begin() as conn:
        _insert(conn, t['private_chat_messages'], room_key='amy__bob', sender='amy', content='see you')
    purge_user('amy')
    history = api('GET', '/api/friends/amy/history', user='bob').get_json()
    assert history['ok'] and history['blocked'] is True and history['deleted'] is True
