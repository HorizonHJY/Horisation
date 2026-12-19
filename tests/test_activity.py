"""Activity tracking (1.0.47): user.last_seen_at, the once-a-minute write,
the admin activity endpoint, and the privacy allowlist that keeps the
timestamp out of every other user payload.

Run:  /opt/homebrew/bin/python3.11 -m pytest tests/test_activity.py -q
The database is a temp SQLite file; the session check is faked.
"""

import os
import sys
import time
from datetime import datetime, timezone

import pytest
from flask import Flask
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import activity_controller, auth_controller, market_db, moderation_db, pet_db, tarot_db, xp_db  # noqa: E402
from Backend.Service import activity  # noqa: E402
from Backend.Service.ai import service as ai_service  # noqa: E402


USERS = {
    'tok-h': {'username': 'horizon', 'role': 'horizon'},
    'tok-admin': {'username': 'boss', 'role': 'admin'},
    'tok-user': {'username': 'alice', 'role': 'user'},
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    # The public profile route reads moderation and XP/pet cards; point those
    # modules at the same temp file so nothing touches _data/market.db.
    for mod in (tarot_db, xp_db, pet_db, moderation_db):
        monkeypatch.setattr(mod, 'engine', engine)
        monkeypatch.setattr(mod, 'Session', sessionmaker(bind=engine))
        mod.Base.metadata.create_all(engine)
    market_db.Base.metadata.create_all(engine)
    market_db._migrate_columns()
    tarot_db.init_tarot_db()
    for tok, u in USERS.items():
        market_db.db_create_user(u['username'], 'x', u['role'], display_name=u['username'].title())
    activity.reset_for_tests()
    yield engine
    activity.reset_for_tests()
    engine.dispose()


@pytest.fixture
def client(db, monkeypatch):
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', USERS.get)
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(auth_controller.auth_bp)
    app.register_blueprint(activity_controller.activity_bp)
    c = app.test_client()

    def as_user(tok):
        with c.session_transaction() as s:
            s.clear()
            if tok:
                s['session_token'] = tok
    c.as_user = as_user
    return c


def _seen(username):
    with market_db.Session() as s:
        return s.execute(text('SELECT last_seen_at FROM user WHERE username = :u'),
                         {'u': username}).scalar()


def _indexes(engine, table):
    with engine.connect() as c:
        return {r[1] for r in c.exec_driver_sql(f'PRAGMA index_list({table})')}


# ── Schema ───────────────────────────────────────────────────────────────────

def test_migration_adds_last_seen_and_index_to_old_user_table(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/old.db')
    with engine.begin() as c:
        c.exec_driver_sql(
            'CREATE TABLE user (id INTEGER PRIMARY KEY, username VARCHAR(100) NOT NULL, '
            'password VARCHAR(255) NOT NULL, role VARCHAR(50) NOT NULL, email VARCHAR(200), '
            'display_name VARCHAR(100), is_active BOOLEAN, created_at DATETIME)')
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    market_db._migrate_columns()
    market_db._migrate_columns()           # idempotent: second run is a no-op
    with engine.connect() as c:
        cols = {r[1] for r in c.exec_driver_sql('PRAGMA table_info(user)')}
    assert 'last_seen_at' in cols
    assert 'idx_user_last_seen' in _indexes(engine, 'user')


def test_tarot_daily_day_index_is_created_idempotently(db):
    assert 'idx_tarot_daily_day' in _indexes(db, 'tarot_daily')
    tarot_db.init_tarot_db()               # second boot
    assert 'idx_tarot_daily_day' in _indexes(db, 'tarot_daily')


# ── Throttle ─────────────────────────────────────────────────────────────────

def test_two_touches_within_a_minute_write_once(db):
    t0 = 1_700_000_000.0
    assert activity.touch_last_seen('alice', now_ts=t0) is True
    first = _seen('alice')
    assert first is not None
    assert activity.touch_last_seen('alice', now_ts=t0 + 30) is False
    assert _seen('alice') == first
    assert activity.touch_last_seen('alice', now_ts=t0 + 61) is True
    assert _seen('alice') != first


def test_row_condition_throttles_a_second_worker(db):
    """A worker whose in-memory gate is empty (fresh process) still must not
    write when the row was touched less than a minute ago."""
    t0 = 1_700_000_000.0
    assert activity.touch_last_seen('alice', now_ts=t0) is True
    first = _seen('alice')
    activity.reset_for_tests()             # pretend to be another process
    assert activity.touch_last_seen('alice', now_ts=t0 + 20) is False
    assert _seen('alice') == first


def test_throttle_is_per_user(db):
    t0 = 1_700_000_000.0
    assert activity.touch_last_seen('alice', now_ts=t0) is True
    assert activity.touch_last_seen('boss', now_ts=t0 + 1) is True


def test_unknown_user_and_db_failure_never_raise(db, monkeypatch):
    assert activity.touch_last_seen('nobody') is False
    assert activity.touch_last_seen('') is False
    activity.reset_for_tests()
    monkeypatch.setattr(market_db, 'db_touch_last_seen', lambda *a: 1 / 0)
    assert activity.touch_last_seen('alice') is False


def test_login_required_touches_last_seen(client):
    client.as_user('tok-user')
    assert _seen('alice') is None
    assert client.get('/api/auth/profile').status_code == 200
    assert _seen('alice') is not None


def test_login_optional_touches_last_seen_only_when_signed_in(client):
    # /users/<name>/public is login_optional: a guest leaves no trace, a
    # signed-in viewer is recorded (the viewer, not the profile's owner).
    client.as_user(None)
    assert client.get('/api/auth/users/boss/public').status_code == 200
    assert _seen('alice') is None and _seen('boss') is None
    client.as_user('tok-user')
    assert client.get('/api/auth/users/boss/public').status_code == 200
    assert _seen('alice') is not None
    assert _seen('boss') is None


def test_last_seen_round_trips_through_the_orm(db):
    """The raw UPDATE binds text; the ORM must read it back as a datetime
    that equals what was written, or ordering and the throttle drift."""
    t0 = 1_700_000_000.25
    activity.touch_last_seen('alice', now_ts=t0)
    with market_db.Session() as s:
        seen = s.query(market_db.User.last_seen_at).filter_by(username='alice').scalar()
    assert isinstance(seen, datetime)
    assert seen == datetime.fromtimestamp(t0, timezone.utc).replace(tzinfo=None)


# ── Admin endpoint ───────────────────────────────────────────────────────────

def test_activity_requires_admin(client):
    client.as_user(None)
    assert client.get('/api/admin/activity').status_code == 401
    client.as_user('tok-user')
    r = client.get('/api/admin/activity')
    assert r.status_code == 403
    assert r.get_json()['code'] == 'ADMIN_REQUIRED'
    for tok in ('tok-admin', 'tok-h'):
        client.as_user(tok)
        assert client.get('/api/admin/activity').status_code == 200


def test_activity_payload(client):
    day = ai_service.today_key()
    # Seconds ago, not years: the admin's own GET below also touches `boss`,
    # and a row younger than a minute must hold (that is the throttle).
    t0 = time.time() - 30
    activity.touch_last_seen('alice', now_ts=t0)
    activity.touch_last_seen('boss', now_ts=t0 + 10)
    tarot_db.set_daily('alice', day, card_id='fool', card_name='The Fool',
                       upright=True, text_='x', source='fallback')
    tarot_db.set_daily('boss', day, card_id='fool', card_name='The Fool',
                       upright=True, text_='x', source='fallback')
    tarot_db.reveal_daily('alice', day)

    client.as_user('tok-admin')
    body = client.get('/api/admin/activity?limit=1&days=3').get_json()
    assert body['ok'] is True
    # Newest first, limited, identity + time only.
    assert len(body['online']) == 1
    entry = body['online'][0]
    assert set(entry) == {'username', 'display_name', 'last_seen_at'}
    assert entry['username'] == 'boss' and entry['display_name'] == 'Boss'
    assert entry['last_seen_at'].endswith('Z')
    assert datetime.fromisoformat(entry['last_seen_at'].rstrip('Z')) == \
        datetime.fromtimestamp(t0 + 10, timezone.utc).replace(tzinfo=None, microsecond=0)
    assert body['today'] == {'day': day, 'draws': 2, 'reveals': 1}
    w = body['reveal_rate']
    assert w['days'] == 3 and w['draws'] == 2 and w['reveals'] == 1 and w['rate'] == 0.5
    assert [x['day'] for x in w['series']][-1] == day
    assert len(w['series']) == 3


def test_activity_limits_are_clamped(client):
    client.as_user('tok-h')
    body = client.get('/api/admin/activity?limit=999&days=abc').get_json()
    assert body['reveal_rate']['days'] == activity_controller.DEFAULT_DAYS
    assert len(body['online']) <= activity_controller.MAX_LIMIT


def test_daily_stats_empty_window(db):
    day = ai_service.today_key()
    s = tarot_db.daily_stats(day, 1)
    assert s['today'] == {'day': day, 'draws': 0, 'reveals': 0}
    assert s['window']['rate'] is None and s['window']['series'] == [
        {'day': day, 'draws': 0, 'reveals': 0}]


# ── Privacy allowlist ────────────────────────────────────────────────────────

PUBLIC_ALLOWLIST = {
    'username', 'display_name', 'avatar_url', 'created_at', 'bio',
    # xp_db.public_summary
    'level', 'level_name', 'level_name_en', 'hidden_tag',
    'zodiac', 'contact', 'pet',
}


def test_public_profile_never_carries_last_seen(client):
    activity.touch_last_seen('alice')
    for tok in (None, 'tok-user', 'tok-admin', 'tok-h'):
        client.as_user(tok)
        r = client.get('/api/auth/users/alice/public')
        assert r.status_code == 200
        user = r.get_json()['user']
        assert 'last_seen_at' not in user
        assert set(user) <= PUBLIC_ALLOWLIST, set(user) - PUBLIC_ALLOWLIST


def test_self_and_admin_user_payloads_never_carry_last_seen(client, monkeypatch):
    activity.touch_last_seen('alice')
    activity.touch_last_seen('boss')
    # The real session dict is built by user_manager._self_user_dict from the
    # market_db row; run it on the live row rather than the faked token map.
    real = auth_controller.user_manager._self_user_dict(market_db.db_get_user('alice'))
    assert 'last_seen_at' not in real
    assert 'last_seen_at' not in market_db.db_get_user('alice')
    assert all('last_seen_at' not in u for u in market_db.db_list_users())
    assert all('last_seen_at' not in u for u in market_db.db_search_users('a'))
    client.as_user('tok-admin')
    users = client.get('/api/auth/users').get_json()['users']
    assert users and all('last_seen_at' not in u for u in users)


def test_profile_update_cannot_set_last_seen(db):
    assert market_db.db_update_user('alice', last_seen_at=datetime(2000, 1, 1))
    assert _seen('alice') is None
