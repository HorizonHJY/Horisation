"""The Market badge shares a server-time watermark across a user's devices."""

import os
import sys
from datetime import datetime, timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, gomoku_db, market_controller, market_db, places_db, socketio_instance
from Backend.Service.visibility import Exclusion


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/market.db')
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    market_db.Base.metadata.create_all(engine)   # gomoku_db's tables too: a deleted account takes its points along
    places_db.PlaceCommentVote.__table__.create(engine)
    with market_db.Session() as s:
        s.add_all([market_db.User(username=name, password='test', role=role)
                   for name, role in [('a', 'user'), ('b', 'user'), ('admin', 'admin')]])
        s.commit()
    users = {f'tok-{name}': {'username': name, 'role': role}
             for name, role in [('a', 'user'), ('b', 'user'), ('admin', 'admin')]}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    monkeypatch.setattr(market_controller, '_exclusion', lambda: Exclusion(frozenset(), {}))
    emitted = []
    monkeypatch.setattr(socketio_instance.socketio, 'emit',
                        lambda event, data, room=None: emitted.append((event, data, room)))
    clock = [datetime(2026, 12, 20, 12)]
    monkeypatch.setattr(market_db, '_utcnow', lambda: clock[0])
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(market_controller.market_bp)
    app.register_blueprint(auth_controller.auth_bp)

    def client(token='tok-a'):
        c = app.test_client()
        with c.session_transaction() as s:
            if token:
                s['session_token'] = token
        return c

    yield client, emitted, clock
    engine.dispose()


def listing(at, seller='b', listing_id='listing-1', status='active'):
    with market_db.Session() as s:
        s.add(market_db.Listing(id=listing_id, seller_username=seller, title='Book',
                               description='A book', price=5, category='other',
                               contact='', created_at=at, status=status))
        s.commit()


def test_first_get_anchors_now_without_counting_catalogue(ctx):
    client, _, clock = ctx
    listing(clock[0] - timedelta(days=1))
    assert market_db.get_seen_mark('a', 'market') is None
    result = client().get('/api/market/new-count').get_json()
    assert result == {'ok': True, 'count': 0, 'seen_at': clock[0].isoformat()}
    assert market_db.get_seen_mark('a', 'market') == clock[0]


def test_new_listing_counts_across_devices_until_post_seen(ctx):
    client, _, clock = ctx
    phone, laptop = client(), client()
    phone.get('/api/market/new-count')
    clock[0] += timedelta(seconds=1)
    listing(clock[0])
    assert laptop.get('/api/market/new-count').get_json()['count'] == 1
    clock[0] += timedelta(seconds=1)
    assert phone.post('/api/market/seen').get_json() == {
        'ok': True, 'seen_at': clock[0].isoformat(), 'count': 0,
    }
    assert laptop.get('/api/market/new-count').get_json()['count'] == 0


def test_own_and_inactive_listings_excluded(ctx):
    client, _, clock = ctx
    c = client()
    c.get('/api/market/new-count')
    clock[0] += timedelta(seconds=1)
    listing(clock[0], seller='a')
    listing(clock[0], listing_id='sold', status='sold')
    assert c.get('/api/market/new-count').get_json()['count'] == 0


def test_post_emits_once_only_to_own_user_room(ctx):
    client, emitted, clock = ctx
    assert client().post('/api/market/seen').status_code == 200
    assert emitted == [('market_seen', {'seen_at': clock[0].isoformat()}, 'user_a')]


def test_older_clock_does_not_move_mark_back(ctx):
    _, _, clock = ctx
    first = market_db.touch_seen_mark('a', 'market')
    clock[0] -= timedelta(days=1)
    assert market_db.touch_seen_mark('a', 'market') == first
    assert market_db.get_seen_mark('a', 'market') == first


def test_ensure_keeps_existing_mark_including_insert_race(ctx, monkeypatch):
    _, _, clock = ctx
    first = market_db.ensure_seen_mark('a', 'market')
    clock[0] += timedelta(days=1)
    assert market_db.ensure_seen_mark('a', 'market') == first
    # Another worker inserted between the initial read and INSERT.
    monkeypatch.setattr(market_db, 'get_seen_mark', lambda *_: None)
    assert market_db.ensure_seen_mark('a', 'market') == first


def test_legacy_since_is_ignored(ctx):
    client, _, clock = ctx
    listing(clock[0] - timedelta(days=1))
    c = client()
    assert c.get('/api/market/new-count?since=1970-01-01').get_json()['count'] == 0
    clock[0] += timedelta(seconds=1)
    listing(clock[0], listing_id='new')
    assert c.get('/api/market/new-count?since=2999-01-01').get_json()['count'] == 1
    assert c.get('/api/market/new-count?since=invalid').get_json()['count'] == 1


def test_marks_are_isolated_by_user_and_surface(ctx):
    client, _, clock = ctx
    a, b = client(), client('tok-b')
    a.get('/api/market/new-count')
    b.get('/api/market/new-count')
    first = market_db.ensure_seen_mark('a', 'other')
    clock[0] += timedelta(seconds=1)
    listing(clock[0], seller='admin')
    assert b.get('/api/market/new-count').get_json()['count'] == 1
    clock[0] += timedelta(seconds=1)
    a.post('/api/market/seen')
    assert a.get('/api/market/new-count').get_json()['count'] == 0
    assert b.get('/api/market/new-count').get_json()['count'] == 1
    assert market_db.get_seen_mark('a', 'other') == first


def test_delete_user_cleans_all_surfaces_and_no_other_user(ctx):
    client, _, _ = ctx
    for username, surface in [('a', 'market'), ('a', 'other'), ('b', 'market')]:
        market_db.touch_seen_mark(username, surface)
    assert client('tok-admin').delete('/api/auth/users/a').status_code == 200
    assert market_db.get_seen_mark('a', 'market') is None
    assert market_db.get_seen_mark('a', 'other') is None
    assert market_db.get_seen_mark('b', 'market') is not None


def test_stored_mark_and_listing_created_at_are_naive_utc(ctx):
    _, _, clock = ctx
    market_db.touch_seen_mark('a', 'market')
    listing(clock[0])
    with market_db.Session() as s:
        assert s.get(market_db.UserSeenMark, ('a', 'market')).seen_at.tzinfo is None
        assert s.get(market_db.Listing, 'listing-1').created_at.tzinfo is None


@pytest.mark.parametrize('method,path', [('get', '/api/market/new-count'), ('post', '/api/market/seen')])
def test_guests_still_require_login(ctx, method, path):
    client, emitted, _ = ctx
    assert getattr(client(None), method)(path).status_code == 401
    assert market_db.get_seen_mark('a', 'market') is None
    assert emitted == []


def test_socket_failure_keeps_successful_watermark(ctx, monkeypatch):
    client, _, clock = ctx

    def fail(*args, **kwargs):
        raise RuntimeError('socket offline')

    monkeypatch.setattr(socketio_instance.socketio, 'emit', fail)
    assert client().post('/api/market/seen').get_json()['ok'] is True
    assert market_db.get_seen_mark('a', 'market') == clock[0]


def test_moderation_exclusions_still_apply(ctx, monkeypatch):
    client, _, clock = ctx
    c = client()
    c.get('/api/market/new-count')
    clock[0] += timedelta(seconds=1)
    listing(clock[0], seller='b', listing_id='blocked')
    listing(clock[0], seller='admin', listing_id='hidden')
    listing(clock[0], seller='admin', listing_id='visible')
    monkeypatch.setattr(market_controller, '_exclusion', lambda: Exclusion(
        frozenset({'b'}), {'listing': {'hidden'}},
    ))
    assert c.get('/api/market/new-count').get_json()['count'] == 1


def test_additive_table_creation_is_idempotent(ctx):
    _, _, clock = ctx
    listing(clock[0])
    market_db.UserSeenMark.__table__.drop(market_db.engine)
    market_db.init_db()
    market_db.touch_seen_mark('a', 'market')
    market_db.init_db()
    assert market_db.get_seen_mark('a', 'market') == clock[0]
    with market_db.Session() as s:
        assert s.get(market_db.Listing, 'listing-1').title == 'Book'
    assert inspect(market_db.engine).get_pk_constraint('user_seen_marks')['constrained_columns'] == ['username', 'surface']
