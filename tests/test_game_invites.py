"""Inviting friends into a game room: who may send, who may get one, and what
the card says about the room.

Run:  python -m pytest tests/test_game_invites.py -q
Real rooms in a temp SQLite file; only the session check and the socket are faked.
"""
import json
import os
import sys
from datetime import timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Controller import (auth_controller, chat_invites, ck_db, ct_db, friends_socket, game_invite_controller as ctl,   # noqa: E402
                                gomoku_db, market_db, moderation_db, uc_controller, uc_db)

ROOMS = {
    'cheese-thief': (lambda u: ct_db.create_room(u, u)['code'], lambda r, u: ct_db.join_room(r, u, u)),
    'cat-king': (lambda u: ck_db.create_room(u, u)['code'], lambda r, u: ck_db.join_room(r, u, u)),
    'undercover':   (lambda u: uc_db.create_room(u, u)['code'], lambda r, u: uc_db.join_room(r, u, u)),
    'gomoku':       (lambda u: gomoku_db.create_room('', u)[0], gomoku_db.sit),
}


@pytest.fixture
def site(tmp_path, monkeypatch):
    """ann is friends with bob and cat; eve is a stranger. site(user) is a signed-in browser."""
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    for db in (market_db, moderation_db, ck_db, ct_db, uc_db, gomoku_db):
        monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    monkeypatch.setattr(gomoku_db, 'engine', engine)
    for base in (market_db.Base, moderation_db.Base, ck_db.Base, ct_db.Base, uc_db.Base):
        base.metadata.create_all(engine)
    gomoku_db.init_gomoku_db()
    with market_db.Session() as s:
        s.add_all(market_db.User(username=u, password='x', role='user', display_name=u.title(), lang=lang)
                  for u, lang in (('ann', 'en'), ('bob', 'zh'), ('cat', 'en'), ('eve', 'en')))
        s.add_all(market_db.Friendship(user_a='ann', user_b=u) for u in ('bob', 'cat'))
        s.commit()
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda tok: {'username': tok, 'display_name': tok.title()})
    pushed = []
    monkeypatch.setattr(friends_socket.socketio, 'emit', lambda *a, **kw: None)
    monkeypatch.setattr(friends_socket, '_push_if_offline', lambda to, p, **kw: pushed.append((to, p['body'], p['url'])))
    app = Flask(__name__)
    app.secret_key = 't'
    app.register_blueprint(ctl.game_invites_bp)
    app.register_blueprint(uc_controller.uc_bp)

    def browser(user):
        http = app.test_client()
        with http.session_transaction() as session:
            session['session_token'] = user
        return http
    browser.pushed = pushed
    yield browser
    engine.dispose()


def send(http, game, room, *to):
    r = http.post('/api/game-invites', json={'game': game, 'room': room, 'to': list(to)})
    return r.status_code, r.get_json().get('code')


def look(http, game, room):
    return http.get(f'/api/game-invites/{game}/{room}').get_json()


def cards(a='ann', b='bob'):
    with market_db.Session() as s:
        return [(m.sender, m.content) for m in
                s.query(market_db.PrivateChatMessage).filter_by(room_key=f'{a}:{b}')]


@pytest.mark.parametrize('game', ROOMS)
def test_a_friend_gets_a_card_and_the_card_follows_the_room(site, game):
    create, join = ROOMS[game]
    room = create('ann')
    ann, bob = site('ann'), site('bob')
    assert send(ann, game, room, 'bob', 'cat') == (200, None)
    (sender, content), = cards()
    assert sender == 'ann' and content.startswith('[sys:game_invite]')
    assert json.loads(content[len('[sys:game_invite]'):]) == {'game': game, 'room': room}
    assert len(cards(b='cat')) == 1
    assert [p[0] for p in site.pushed] == ['bob', 'cat'] and site.pushed[0][1].startswith('邀你一起玩')
    assert site.pushed[1][1].startswith('Invited you to play') and site.pushed[0][2] == '/friends?with=ann'

    assert look(bob, game, room) == {'ok': True, 'status': 'open', 'in_room': False}
    join(room, 'bob')
    assert look(bob, game, room)['in_room'] is True
    assert look(bob, game, 'NOPE')['code'] == 'ROOM_NOT_FOUND'


@pytest.mark.parametrize('game', ROOMS)
def test_tapping_again_sends_nothing_more(site, game, monkeypatch):
    create, join = ROOMS[game]
    room, ann = create('ann'), site('ann')
    for _ in range(3):
        assert send(ann, game, room, 'bob', 'bob') == (200, None)
    assert len(cards()) == len(site.pushed) == 1
    other = create('ann')
    send(ann, game, other, 'bob')
    assert len(cards()) == 2                                   # another room is another invite
    monkeypatch.setattr(chat_invites, 'RESEND_AFTER', timedelta(0))
    send(ann, game, other, 'bob')
    assert len(cards()) == 3                                   # and so is a later one
    monkeypatch.setattr(chat_invites, 'RESEND_AFTER', timedelta(minutes=10))
    monkeypatch.setattr(chat_invites, 'MAX_LATELY', 3)
    send(ann, game, create('ann'), 'bob')
    assert len(cards()) == 3                                   # many rooms in a row are not many cards


@pytest.mark.parametrize('game', ROOMS)
def test_only_from_inside_to_friends(site, game):
    room = ROOMS[game][0]('ann')
    ann = site('ann')
    assert send(ann, game, room, 'eve') == (403, 'NOT_FRIENDS')
    assert send(ann, game, room, 'bob', 'nobody') == (403, 'NOT_FRIENDS')      # all or nothing
    assert send(site('bob'), game, room, 'ann') == (403, 'NOT_IN_ROOM')
    moderation_db.block('bob', 'ann')
    with market_db.Session() as s:                                             # a block ends it even if the friendship stays
        if not market_db.are_friends('ann', 'bob'):
            s.add(market_db.Friendship(user_a='ann', user_b='bob'))
            s.commit()
    assert send(ann, game, room, 'bob')[0] == 200                              # says nothing of the block
    assert cards() == [] and site.pushed == []


def test_full_started_and_bad_requests(site):
    ann = site('ann')
    room = ROOMS['gomoku'][0]('ann')
    gomoku_db.sit(room, 'eve')
    assert send(ann, 'gomoku', room, 'bob') == (409, 'ROOM_FULL')
    assert look(site('bob'), 'gomoku', room)['status'] == 'full'

    code = ct_db.create_room('ann', 'Ann')['code']
    for u in ('cat', 'eve', 'dan'):
        ct_db.join_room(code, u, u)
    assert send(ann, 'cheese-thief', code.lower(), 'cat') == (200, None) and cards(b='cat') == []   # already here
    ct_db.start_game(code, 'ann')
    assert send(ann, 'cheese-thief', code, 'bob') == (409, 'GAME_STARTED')
    for who in ('ann', 'bob'):       # in the round or not, the status says nothing about it
        assert look(site(who), 'cheese-thief', code) == {'ok': True, 'status': 'started', 'in_room': who == 'ann'}

    assert send(ann, 'chess', code, 'bob') == (404, 'ROOM_NOT_FOUND')
    for body in (None, [], {}, {'game': 'gomoku', 'room': room, 'to': []}, {'game': 'gomoku', 'room': room, 'to': 'bob'},
                 {'game': ['gomoku'], 'room': room, 'to': ['bob']}, {'game': 'gomoku', 'room': room, 'to': ['bob'] * 13}):
        assert ann.post('/api/game-invites', json=body).status_code == 400
    assert cards() == []


def test_undercover_says_why_a_join_failed(site):
    room = uc_db.create_room('ann', 'Ann')['code']
    join = lambda who, code: site(who).post(f'/api/undercover/rooms/{code}/join', json={}).get_json().get('code')  # noqa: E731
    assert join('bob', 'NOSUCH') == 'ROOM_NOT_FOUND'
    assert [join(u, room) for u in ('bob', 'cat', 'ann')] == [None] * 3
    uc_db.start_game(room, 'ann')
    assert join('eve', room) == 'GAME_STARTED'
    full = uc_db.create_room('ann', 'Ann')['code']
    for i in range(uc_db.MAX_PLAYERS - 1):
        uc_db.join_room(full, f'u{i}', f'u{i}')
    assert join('bob', full) == 'ROOM_FULL'
