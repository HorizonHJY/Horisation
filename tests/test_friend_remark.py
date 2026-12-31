"""A private remark on a friend: only the person who wrote it ever gets it back."""
import re

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from Backend.Controller import friends_socket, market_db, pet_db, places_db, tarot_db
from Backend.Controller.socketio_instance import socketio
from tests.test_moderation import api  # noqa: F401  (fixture)

REMARK = '小王 (室友)'


def befriend(a, b):
    req = market_db.send_friend_request(a, b, None)
    assert market_db.respond_friend_request(req['id'], b, accept=True)


def write(api, remark, user='alice', friend='bob'):
    return api('PUT', f'/api/friends/{friend}/remark', user=user, json={'remark': remark})


def seen_by(api, user):
    return {f['username']: f['remark'] for f in api('GET', '/api/friends/list', user=user).json['friends']}


@pytest.fixture
def remarked(api):
    befriend('alice', 'bob')
    befriend('carol', 'alice')
    assert write(api, f'  {REMARK} \n').json == {'ok': True, 'remark': REMARK}
    return api


def test_each_side_of_a_pair_keeps_its_own(remarked):
    assert seen_by(remarked, 'alice') == {'bob': REMARK, 'carol': ''}
    assert seen_by(remarked, 'bob') == {'alice': ''}
    assert write(remarked, '阿丽', user='bob', friend='alice').status_code == 200
    assert seen_by(remarked, 'alice')['bob'] == REMARK
    assert seen_by(remarked, 'bob') == {'alice': '阿丽'}
    assert write(remarked, '').json['remark'] == ''
    assert seen_by(remarked, 'alice')['bob'] == '' and seen_by(remarked, 'bob') == {'alice': '阿丽'}


@pytest.mark.parametrize('user', ['alice', 'bob', 'carol', 'boss', None])
def test_no_other_read_carries_it(remarked, monkeypatch, user):
    """Every GET route about people and chats, asked about each side of the pair."""
    market_db.save_chat_message('alice:bob', 'alice', 'Hi')
    remarked('POST', '/api/friends/bob/contact/request')
    for module in (tarot_db, pet_db):                     # profile routes read these too
        monkeypatch.setattr(module, 'Session', market_db.Session)
        module.Base.metadata.create_all(market_db.engine)
    carrying, answered = set(), 0
    for rule in remarked.app.url_map.iter_rules():
        if 'GET' not in rule.methods or rule.endpoint.split('.')[0] not in ('friends', 'auth', 'groups', 'moderation'):
            continue
        for name in ('alice', 'bob'):
            response = remarked('GET', re.sub('<[^>]+>', name, rule.rule), user=user)
            answered += response.status_code == 200
            if REMARK in str(response.get_json(silent=True)):
                carrying.add(rule.rule)
    assert answered > 5
    assert carrying == ({'/api/friends/list'} if user == 'alice' else set())


def test_nothing_pushed_or_sent_carries_it(remarked, monkeypatch):
    sent = []
    real = socketio.emit
    monkeypatch.setattr(friends_socket.online_registry, 'is_online', lambda u: False)
    monkeypatch.setattr(friends_socket, '_schedule_push', lambda *a, **kw: sent.append(('push', a)))
    monkeypatch.setattr(socketio, 'emit', lambda event, payload=None, **kw: (
        sent.append((event, payload)), real(event, payload, **kw))[1])
    write(remarked, REMARK)
    assert sent == []                                    # writing one tells nobody
    remarked('GET', '/api/friends/list')
    client = socketio.test_client(remarked.app, flask_test_client=remarked.client)
    client.emit('chat_send', {'to_user': 'bob', 'content': 'Hi'})
    client.disconnect()
    remarked('POST', '/api/friends/bob/contact/request')
    assert {'push', 'chat_message'} <= {kind for kind, _ in sent} and REMARK not in repr(sent)


def test_unfriending_leaves_nothing_behind(remarked):
    write(remarked, '阿丽', user='bob', friend='alice')
    assert remarked('DELETE', '/api/friends/bob').status_code == 200
    assert write(remarked, REMARK).status_code == 403
    befriend('bob', 'alice')
    assert seen_by(remarked, 'alice')['bob'] == '' and seen_by(remarked, 'bob') == {'alice': ''}


def test_deleting_an_account_clears_what_was_written_on_both_sides(remarked):
    write(remarked, '阿丽', user='bob', friend='alice')
    write(remarked, '同学', friend='carol')
    places_db.PlaceCommentVote.__table__.create(market_db.engine)   # cleared with the account too
    assert market_db.db_delete_user('bob')
    assert market_db.get_friend_remarks('bob') == {}
    assert market_db.get_friend_remarks('alice') == {'carol': '同学'}


@pytest.mark.parametrize('body, status', [
    ({'remark': 'x' * 30}, 200), ({'remark': 'x' * 31}, 400), ({'remark': 7}, 400), ({}, 400),
])
def test_what_is_accepted(remarked, body, status):
    assert remarked('PUT', '/api/friends/bob/remark', json=body).status_code == status


def test_only_for_a_friend_and_signed_in(remarked):
    assert write(remarked, REMARK, friend='boss').status_code == 403
    assert write(remarked, REMARK, user=None).status_code == 401


def test_an_older_database_gets_the_columns(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/old.db')
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    market_db.Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text('ALTER TABLE friendships DROP COLUMN remark_a'))
        conn.execute(text('ALTER TABLE friendships DROP COLUMN remark_b'))
        conn.execute(text("INSERT INTO friendships (id, user_a, user_b, created_at) VALUES ('1', 'a', 'b', '2026-01-01')"))
    market_db._migrate_columns()
    market_db._migrate_columns()
    assert market_db.get_friends('a') == ['b'] and market_db.set_friend_remark('b', 'a', REMARK)
    assert market_db.get_friend_remarks('b') == {'a': REMARK} and market_db.get_friend_remarks('a') == {}
