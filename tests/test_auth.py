"""Password hashing, the removed password-reveal route, and the horizon-only
database download.

Run:  /opt/homebrew/bin/python3.11 -m pytest tests/test_auth.py -q
The database is a temp SQLite file; the session check is faked.
"""

import os
import sys
from datetime import datetime, timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, market_db  # noqa: E402
from Backend.Controller.user_manager import UserManager  # noqa: E402


USERS = {
    'tok-h': {'username': 'horizon', 'role': 'horizon'},
    'tok-admin': {'username': 'boss', 'role': 'admin'},
    'tok-user': {'username': 'alice', 'role': 'user'},
}

GOOD_PW = 'Str0ngPassword'
NEW_PW = 'An0therPassword'


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    market_db.Base.metadata.create_all(engine)
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    yield engine
    engine.dispose()


@pytest.fixture
def manager(db):
    """A UserManager that talks to the temp DB. __init__ seeds horizon and
    fanfan0315, which is exactly what production does."""
    return UserManager(data_dir=str(db.url.database).rsplit('/', 1)[0])


@pytest.fixture
def client(db, monkeypatch):
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', USERS.get)
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(auth_controller.auth_bp)
    c = app.test_client()

    def as_user(tok):
        with c.session_transaction() as s:
            s['session_token'] = tok
    c.as_user = as_user
    return c


def _stored(username):
    return (market_db.db_get_user(username) or {}).get('password')


# ── Hashing on write ─────────────────────────────────────────────────────────

def test_create_user_stores_a_hash_not_the_password(manager):
    ok, _ = manager.create_user('alice', GOOD_PW, 'user')
    assert ok
    stored = _stored('alice')
    assert stored != GOOD_PW
    assert UserManager.is_password_hashed(stored)
    # scrypt output must fit the existing String(255) password column.
    assert len(stored) <= 255


def test_default_seed_users_are_hashed(manager):
    for name in ('horizon', 'fanfan0315'):
        assert UserManager.is_password_hashed(_stored(name)), name


def test_reset_password_stores_a_hash(manager):
    manager.create_user('alice', GOOD_PW, 'user')
    ok, _ = manager.reset_user_password('alice', NEW_PW)
    assert ok
    stored = _stored('alice')
    assert stored != NEW_PW
    assert UserManager.is_password_hashed(stored)
    assert manager.authenticate_user('alice', NEW_PW)[0]
    assert not manager.authenticate_user('alice', GOOD_PW)[0]


# ── Authentication ───────────────────────────────────────────────────────────

def test_hashed_login_succeeds_and_wrong_password_fails(manager):
    manager.create_user('alice', GOOD_PW, 'user')
    ok, info = manager.authenticate_user('alice', GOOD_PW)
    assert ok and info['username'] == 'alice'
    assert manager.authenticate_user('alice', GOOD_PW + 'x') == (False, None)
    assert manager.authenticate_user('alice', '') == (False, None)
    assert manager.authenticate_user('nobody', GOOD_PW) == (False, None)


def test_legacy_plaintext_login_succeeds_and_migrates_to_a_hash(manager):
    # A row written before hashing: plaintext straight into the column.
    market_db.db_create_user('legacy', 'oldsecret', 'user', '', 'Legacy')
    assert _stored('legacy') == 'oldsecret'

    ok, info = manager.authenticate_user('legacy', 'oldsecret')
    assert ok and info['username'] == 'legacy'

    migrated = _stored('legacy')
    assert migrated != 'oldsecret'
    assert UserManager.is_password_hashed(migrated)
    # Still works on the next login, now through the hash path.
    assert manager.authenticate_user('legacy', 'oldsecret')[0]
    assert _stored('legacy') == migrated


def test_legacy_plaintext_wrong_password_fails_and_does_not_migrate(manager):
    market_db.db_create_user('legacy', 'oldsecret', 'user', '', 'Legacy')
    assert manager.authenticate_user('legacy', 'guess') == (False, None)
    assert _stored('legacy') == 'oldsecret'


def test_legacy_plaintext_tolerates_a_non_ascii_attempt(manager):
    # compare_digest raises TypeError on non-ASCII str, so the comparison runs
    # on bytes. A wrong non-ASCII guess must fail, not blow up.
    market_db.db_create_user('legacy', 'oldsecret', 'user', '', 'Legacy')
    assert manager.authenticate_user('legacy', '密码') == (False, None)
    assert _stored('legacy') == 'oldsecret'

    market_db.db_create_user('cn', '密码密码', 'user', '', 'CN')
    assert manager.authenticate_user('cn', '密码密码')[0]
    assert UserManager.is_password_hashed(_stored('cn'))


def test_inactive_user_cannot_log_in(manager):
    manager.create_user('alice', GOOD_PW, 'user')
    manager.deactivate_user('alice')
    assert manager.authenticate_user('alice', GOOD_PW) == (False, None)


# ── The reveal route is gone ──────────────────────────────────────────────────

def test_password_reveal_returns_410_without_a_password(client, manager):
    manager.create_user('alice', GOOD_PW, 'user')
    client.as_user('tok-h')
    r = client.get('/api/auth/users/alice/password')
    assert r.status_code == 410
    body = r.get_json()
    assert body['ok'] is False
    assert 'password' not in body
    assert GOOD_PW not in r.get_data(as_text=True)
    assert _stored('alice') not in r.get_data(as_text=True)


def test_password_reveal_is_gone_for_admin_too(client, manager):
    manager.create_user('alice', GOOD_PW, 'user')
    client.as_user('tok-admin')
    r = client.get('/api/auth/users/alice/password')
    assert r.status_code == 410
    assert 'password' not in r.get_json()


def test_password_reveal_still_needs_a_login(client):
    r = client.get('/api/auth/users/alice/password')
    assert r.status_code == 401


# ── download-db is horizon-only ──────────────────────────────────────────────

def test_download_db_rejects_a_non_horizon_admin(client, manager):
    manager.create_user('boss', GOOD_PW, 'admin')
    client.as_user('tok-admin')
    r = client.get('/api/auth/download-db')
    assert r.status_code == 403
    assert r.get_json()['code'] == 'HORIZON_REQUIRED'


def test_download_db_rejects_an_ordinary_user(client, manager):
    manager.create_user('alice', GOOD_PW, 'user')
    client.as_user('tok-user')
    r = client.get('/api/auth/download-db')
    # admin_required rejects before the role check gets a turn.
    assert r.status_code == 403


def test_download_db_rejects_a_guest(client):
    r = client.get('/api/auth/download-db')
    assert r.status_code == 401


def test_download_db_allows_horizon(client, manager, tmp_path, monkeypatch):
    client.as_user('tok-h')
    r = client.get('/api/auth/download-db')
    # The zip is built from the repo's real _data dir; either it is there and
    # we get an archive, or it is missing and we get the explicit 500. What
    # must not happen is a 403 for horizon.
    assert r.status_code in (200, 500)
    if r.status_code == 200:
        assert r.mimetype == 'application/zip'


# ── Display names: an account id must never be what people see ──────────────
# Every creation path stores display_name = display_name or username, so the
# UI can rely on display_name without ever falling back to the username.

def test_create_user_without_display_name_uses_the_username(manager):
    manager.create_user('alice', GOOD_PW, 'user')
    assert market_db.db_get_user('alice')['display_name'] == 'alice'


def test_admin_register_defaults_display_name_to_username(client, manager):
    manager.create_user('boss', GOOD_PW, 'admin')
    client.as_user('tok-admin')
    r = client.post('/api/auth/register', json={'username': 'newbie', 'password': GOOD_PW,
                                                'display_name': '   '})
    assert r.status_code == 200, r.get_json()
    assert market_db.db_get_user('newbie')['display_name'] == 'newbie'


def test_admin_register_keeps_a_given_display_name(client, manager):
    manager.create_user('boss', GOOD_PW, 'admin')
    client.as_user('tok-admin')
    r = client.post('/api/auth/register', json={'username': 'newbie', 'password': GOOD_PW,
                                                'display_name': 'New Bee'})
    assert r.status_code == 200, r.get_json()
    assert market_db.db_get_user('newbie')['display_name'] == 'New Bee'


def test_signup_defaults_display_name_to_username(client, monkeypatch):
    monkeypatch.setattr(market_db, 'validate_invite_code', lambda code: True)
    r = client.post('/api/auth/signup', json={'username': 'joiner', 'password': GOOD_PW,
                                              'invite_code': 'any', 'accepted_terms': True})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()['user']['display_name'] == 'joiner'
    assert market_db.db_get_user('joiner')['display_name'] == 'joiner'


# ── /login error codes (the login page translates these) ────────────────────

def test_login_wrong_password_answers_401_with_a_code(client, manager):
    manager.create_user('alice', GOOD_PW, 'user')
    r = client.post('/api/auth/login', json={'username': 'alice', 'password': 'nope'})
    assert r.status_code == 401
    assert r.get_json() == {'ok': False, 'code': 'INVALID_CREDENTIALS',
                            'error': 'Invalid username or password'}


def test_login_unknown_user_looks_the_same_as_a_wrong_password(client, manager):
    r = client.post('/api/auth/login', json={'username': 'ghost', 'password': 'nope'})
    assert r.status_code == 401
    assert r.get_json()['code'] == 'INVALID_CREDENTIALS'


@pytest.mark.parametrize('body', [
    {'username': 'alice', 'password': ''},
    {'username': '   ', 'password': 'x'},
    {'username': 'alice'},
    {'username': None, 'password': None},
    {'username': 'alice', 'password': 123},
])
def test_login_missing_fields_answer_400_credentials_required(client, body):
    r = client.post('/api/auth/login', json=body)
    assert r.status_code == 400
    assert r.get_json()['code'] == 'CREDENTIALS_REQUIRED'


@pytest.mark.parametrize('kwargs', [
    {'data': 'not json', 'content_type': 'application/json'},
    {'json': ['alice', 'pw']},
])
def test_login_bad_body_answers_400_invalid_json(client, kwargs):
    r = client.post('/api/auth/login', **kwargs)
    assert r.status_code == 400
    assert r.get_json()['code'] == 'INVALID_JSON'


def test_login_server_error_hides_the_exception_text(client, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError('no such table: users at /secret/path')
    monkeypatch.setattr(auth_controller.user_manager, 'authenticate_user', boom)
    r = client.post('/api/auth/login', json={'username': 'alice', 'password': 'x'})
    assert r.status_code == 500
    body = r.get_json()
    assert body['code'] == 'LOGIN_FAILED'
    assert 'secret' not in body['error'] and 'table' not in body['error']


def test_login_success_still_returns_the_user(client, manager):
    manager.create_user('alice', GOOD_PW, 'user')
    r = client.post('/api/auth/login', json={'username': 'alice', 'password': GOOD_PW})
    assert r.status_code == 200
    body = r.get_json()
    assert body['ok'] is True and body['user']['username'] == 'alice'


# ── Persistent, sliding sessions ─────────────────────────────────────────────

@pytest.fixture
def session_clock(monkeypatch):
    from Backend.Controller import user_manager as module

    class Clock(datetime):
        now = datetime(2026, 12, 16, 12)

        @classmethod
        def utcnow(cls):
            return cls.now

    monkeypatch.setattr(module, 'datetime', Clock)
    return Clock


def test_session_defaults_to_30_days(manager, session_clock):
    token = manager.create_session('horizon')
    assert market_db.db_get_session(token)['expires_at'] == session_clock.now + timedelta(days=30)


def test_session_ttl_can_be_configured(db, monkeypatch, session_clock):
    monkeypatch.setenv('SESSION_TTL_DAYS', '45')
    manager = UserManager(data_dir=str(db.url.database).rsplit('/', 1)[0])
    token = manager.create_session('horizon')
    assert market_db.db_get_session(token)['expires_at'] == session_clock.now + timedelta(days=45)
    session_clock.now += timedelta(hours=25)
    assert manager.validate_session(token)['username'] == 'horizon'
    assert market_db.db_get_session(token)['expires_at'] == session_clock.now + timedelta(days=45)


@pytest.mark.parametrize('value', ['', '30d', '1.5', '0', '-1', '1000000000'])
def test_invalid_session_ttl_fails_during_startup(tmp_path, monkeypatch, value):
    monkeypatch.setenv('SESSION_TTL_DAYS', value)
    data_dir = tmp_path / 'not-created'
    with pytest.raises(ValueError, match='SESSION_TTL_DAYS must be a positive integer'):
        UserManager(data_dir=str(data_dir))
    assert not data_dir.exists()


def test_session_ttl_is_loaded_once_at_startup(manager, monkeypatch, session_clock):
    monkeypatch.setenv('SESSION_TTL_DAYS', 'invalid-after-startup')
    token = manager.create_session('horizon')
    session_clock.now += timedelta(hours=25)
    assert manager.validate_session(token)['username'] == 'horizon'
    assert market_db.db_get_session(token)['expires_at'] == session_clock.now + timedelta(days=30)


def test_deactivation_revokes_all_sessions_even_after_reactivation(manager):
    manager.create_user('alice', GOOD_PW, 'user')
    tokens = [manager.create_session('alice') for _ in range(2)]
    unaffected = manager.create_session('horizon')
    assert manager.deactivate_user('alice')[0]
    for token in tokens:
        assert manager.validate_session(token) is None
        assert market_db.db_get_session(token) is None
    assert manager.activate_user('alice')[0]
    assert all(manager.validate_session(token) is None for token in tokens)
    assert manager.validate_session(unaffected)['username'] == 'horizon'


def test_inactive_user_legacy_session_is_deleted_without_renewal(manager, session_clock, monkeypatch):
    manager.create_user('alice', GOOD_PW, 'user')
    token = manager.create_session('alice')
    # Simulate an older ban/direct DB update that left a live session behind.
    market_db.db_update_user('alice', is_active=False)
    session_clock.now += timedelta(hours=25)

    def unexpected_renewal(*args):
        pytest.fail('An inactive user must never renew a session')

    monkeypatch.setattr(market_db, 'db_renew_session', unexpected_renewal)
    assert manager.validate_session(token) is None
    assert market_db.db_get_session(token) is None


def test_admin_password_reset_revokes_all_old_sessions(real_session_client, manager):
    manager.create_user('alice', GOOD_PW, 'user')
    tokens = [manager.create_session('alice') for _ in range(2)]
    client = real_session_client
    login = client.post('/api/auth/login', json={'username': 'horizon', 'password': 'horizon'})
    response = client.put('/api/auth/users/alice/password', json={'password': NEW_PW})
    assert response.status_code == 200
    for token in tokens:
        assert manager.validate_session(token) is None
        assert market_db.db_get_session(token) is None
    assert manager.validate_session(login.get_json()['session_token'])['username'] == 'horizon'
    assert manager.authenticate_user('alice', NEW_PW)[0]
    assert not manager.authenticate_user('alice', GOOD_PW)[0]
    assert manager.validate_session(manager.create_session('alice'))['username'] == 'alice'


def test_session_renews_after_a_day_but_not_on_every_request(manager, session_clock, monkeypatch):
    token = manager.create_session('horizon')
    original = market_db.db_get_session(token)['expires_at']
    renewals = []
    renew = market_db.db_renew_session

    def tracked(*args):
        renewals.append(args)
        return renew(*args)

    monkeypatch.setattr(market_db, 'db_renew_session', tracked)
    session_clock.now += timedelta(hours=24)
    assert manager.validate_session(token)['username'] == 'horizon'
    assert market_db.db_get_session(token)['expires_at'] == original
    assert renewals == []
    session_clock.now += timedelta(hours=1)
    assert manager.validate_session(token)['username'] == 'horizon'
    renewed = market_db.db_get_session(token)['expires_at']
    assert renewed == session_clock.now + timedelta(days=30)
    assert renewed > original
    assert len(renewals) == 1
    session_clock.now += timedelta(hours=23)
    assert manager.validate_session(token)['username'] == 'horizon'
    assert market_db.db_get_session(token)['expires_at'] == renewed
    assert len(renewals) == 1


def test_stale_concurrent_renewal_cannot_overwrite_new_expiry(manager, session_clock):
    token = manager.create_session('horizon')
    session_clock.now += timedelta(hours=25)
    expires_at = session_clock.now + timedelta(days=30)
    cutoff = expires_at - timedelta(days=1)
    market_db.db_renew_session(token, expires_at, cutoff)
    market_db.db_renew_session(token, expires_at - timedelta(seconds=1), cutoff)
    assert market_db.db_get_session(token)['expires_at'] == expires_at


@pytest.mark.parametrize('age', [timedelta(days=30), timedelta(days=31)])
def test_expired_session_is_rejected_and_deleted(manager, session_clock, age):
    token = manager.create_session('horizon')
    session_clock.now += age
    assert manager.validate_session(token) is None
    assert market_db.db_get_session(token) is None


def test_logout_invalidates_session_and_renewal_does_not_recreate_it(manager, session_clock):
    token = manager.create_session('horizon')
    assert manager.logout_user(token)
    market_db.db_renew_session(token, session_clock.now + timedelta(days=30),
                              session_clock.now + timedelta(days=29))
    assert manager.validate_session(token) is None
    assert market_db.db_get_session(token) is None
    assert not manager.logout_user(token)


@pytest.fixture
def real_session_client(manager, monkeypatch):
    monkeypatch.setattr(auth_controller, 'user_manager', manager)
    app = Flask(__name__)
    app.secret_key = 'test'
    app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=30)
    app.register_blueprint(auth_controller.auth_bp)
    return app.test_client()


def test_login_sets_a_persistent_cookie_and_authenticated_request_renews(
        real_session_client, session_clock):
    client = real_session_client
    response = client.post('/api/auth/login', json={'username': 'horizon', 'password': 'horizon'})
    assert response.status_code == 200
    assert 'Expires=' in response.headers['Set-Cookie']
    token = response.get_json()['session_token']
    with client.session_transaction() as s:
        assert s.permanent
    session_clock.now += timedelta(hours=25)
    response = client.get('/api/auth/profile')
    assert response.status_code == 200
    assert 'Expires=' in response.headers['Set-Cookie']
    assert market_db.db_get_session(token)['expires_at'] == session_clock.now + timedelta(days=30)
    response = client.post('/api/auth/logout')
    assert response.status_code == 200
    assert market_db.db_get_session(token) is None
    with client.session_transaction() as s:
        assert 'session_token' not in s
    assert client.get('/api/auth/profile').status_code == 401


def test_signup_sets_a_persistent_cookie(real_session_client, monkeypatch):
    monkeypatch.setattr(market_db, 'validate_invite_code', lambda code: True)
    response = real_session_client.post('/api/auth/signup', json={
        'username': 'new_session_user', 'password': GOOD_PW, 'invite_code': 'any',
        'accepted_terms': True,
    })
    assert response.status_code == 200
    assert 'Expires=' in response.headers['Set-Cookie']
    with real_session_client.session_transaction() as s:
        assert s.permanent
        assert market_db.db_get_session(s['session_token'])


def test_authenticated_request_rejects_expired_cookie_session(real_session_client, session_clock):
    response = real_session_client.post('/api/auth/login', json={'username': 'horizon', 'password': 'horizon'})
    token = response.get_json()['session_token']
    session_clock.now += timedelta(days=31)
    response = real_session_client.get('/api/auth/profile')
    assert response.status_code == 401
    assert response.get_json()['code'] == 'INVALID_SESSION'
    assert market_db.db_get_session(token) is None
