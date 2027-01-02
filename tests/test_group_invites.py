"""Inviting friends into a group: who may ask, what the card tells, and who a
tap on it lets in.

Run:  python -m pytest tests/test_group_invites.py -q
Real groups and a real friend graph in a temp SQLite file; only the session
check and the socket are faked.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Controller import (auth_controller, friends_socket, groups_controller, market_db,   # noqa: E402
                                moderation_db)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """ann is friends with bob and cat; eve is a stranger.
    site(user) is a signed-in browser."""
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    for db in (market_db, moderation_db):
        monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    for base in (market_db.Base, moderation_db.Base):
        base.metadata.create_all(engine)
    with market_db.Session() as s:
        s.add_all(market_db.User(username=u, password='x', role='user', display_name=u.title(), lang=lang)
                  for u, lang in (('ann', 'en'), ('bob', 'zh'), ('cat', 'en'), ('eve', 'en')))
        s.add_all(market_db.Friendship(user_a='ann', user_b=u) for u in ('bob', 'cat'))
        s.commit()
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda tok: {'username': tok, 'display_name': tok.title()})
    pushed = []
    monkeypatch.setattr(friends_socket.socketio, 'emit', lambda *a, **kw: None)
    monkeypatch.setattr(friends_socket, '_push_if_offline', lambda to, p, **kw: pushed.append((to, p['body'])))
    monkeypatch.setattr(groups_controller, '_push_if_offline', lambda *a: None)
    app = Flask(__name__)
    app.secret_key = 't'
    app.register_blueprint(groups_controller.groups_bp)

    def browser(user):
        http = app.test_client()
        with http.session_transaction() as session:
            session['session_token'] = user
        return http
    browser.pushed = pushed
    yield browser
    engine.dispose()


@pytest.fixture(params=[('private', 'invite'), ('public', 'invite'), ('public', 'request'), ('public', 'open')])
def group(request, site):
    """Ann's group, in every kind there is."""
    return new_group(site, *request.param)


@pytest.fixture
def closed(site):
    """Nobody gets into this one without an invite."""
    return new_group(site)


def new_group(site, visibility='private', policy='invite', **fields):
    r = site('ann').post('/api/groups', json={'name': '周末徒步', 'visibility': visibility, 'join_policy': policy, **fields})
    return r.get_json()['group']['id']


def ask(site, who, gid, *to):
    r = site(who).post(f'/api/groups/{gid}/invites', json={'to': list(to)})
    return r.status_code, r.get_json().get('code')


def state(site, who, gid):
    r = site(who).get(f'/api/groups/{gid}/invites')
    return r.get_json() if r.status_code == 200 else (r.status_code, r.get_json()['code'])


def join(site, who, gid, **body):
    return site(who).post(f'/api/groups/{gid}/join', json=body).status_code


def members(gid):
    return [m['username'] for m in market_db.get_group_members(gid)]


def cards():
    with market_db.Session() as s:
        return [(m.sender, *{*m.room_key.split(':')} - {m.sender}, m.content) for m in s.query(market_db.PrivateChatMessage)]


def test_an_invite_puts_nobody_in_until_they_say_yes(site, group):
    assert ask(site, 'ann', group, 'bob', 'cat') == (200, None)
    assert members(group) == ['ann']
    for _, _, text in cards():
        assert text.startswith('[sys:group_invite]')
        assert json.loads(text[len('[sys:group_invite]'):]) == {'group': group, 'name': '周末徒步'}
    assert [(a, b) for a, b, _ in cards()] == [('ann', 'bob'), ('ann', 'cat')]
    assert site.pushed == [('bob', '邀你加入群聊「周末徒步」'), ('cat', 'Invited you to the group 周末徒步')]
    for _ in range(2):                                                       # a second tap changes nothing
        assert join(site, 'bob', group) == 201
    assert members(group) == ['ann', 'bob']


def test_adding_directly_still_puts_them_in_at_once(site, group):
    assert site('ann').post(f'/api/groups/{group}/members', json={'username': 'bob'}).status_code == 201
    assert members(group) == ['ann', 'bob'] and cards() == []


def test_a_group_that_is_closed_opens_only_to_the_one_who_was_asked(site, closed):
    assert ask(site, 'ann', closed, 'bob') == (200, None)
    for who in ('cat', 'eve'):
        assert join(site, who, closed) == 404
        assert state(site, who, closed) == (404, 'GROUP_NOT_FOUND')
    assert members(closed) == ['ann']


def test_what_a_card_can_read(site, closed):
    ask(site, 'ann', closed, 'bob')
    told = {'ok': True, 'joined': False, 'full': False, 'name': '周末徒步', 'cover_url': None, 'member_count': 1}
    assert state(site, 'bob', closed) == told
    assert state(site, 'ann', closed) == {**told, 'joined': True}
    join(site, 'bob', closed)
    assert state(site, 'bob', closed) == {**told, 'joined': True, 'member_count': 2}


def test_who_may_ask_whom(site, closed):
    site('ann').post(f'/api/groups/{closed}/members', json={'username': 'bob'})
    assert ask(site, 'bob', closed, 'ann')[0] == 403                         # a member who is not the owner
    assert ask(site, 'ann', 'nope', 'cat')[0] == 404
    assert ask(site, 'ann', closed, 'cat', 'eve') == (403, 'NOT_FRIENDS')    # one stranger and nobody is asked
    assert cards() == [] and state(site, 'cat', closed) == (404, 'GROUP_NOT_FOUND')


@pytest.mark.parametrize('body', [{}, {'to': []}, {'to': 'bob'}, {'to': [1]}, {'to': ['bob'] * 13}])
def test_a_body_that_makes_no_sense(site, closed, body):
    r = site('ann').post(f'/api/groups/{closed}/invites', json=body)
    assert (r.status_code, r.get_json()['code']) == (400, 'INVALID_FIELDS')


def test_a_friend_already_in_or_just_asked_gets_no_card(site, closed):
    site('ann').post(f'/api/groups/{closed}/members', json={'username': 'cat'})
    for _ in range(2):
        assert ask(site, 'ann', closed, 'bob', 'cat') == (200, None)
    assert [to for _, to, _ in cards()] == ['bob']
    with market_db.Session() as s:
        assert [r.username for r in s.query(market_db.GroupJoinRequest)] == ['bob']


def test_a_block_is_not_told_and_lets_nobody_in(site, closed):
    moderation_db.block('bob', 'ann')
    assert ask(site, 'ann', closed, 'bob', 'cat') == (200, None)
    assert [to for _, to, _ in cards()] == ['cat']
    moderation_db.block('ann', 'cat')                                        # after the card was sent
    for who in ('bob', 'cat'):
        assert state(site, who, closed) == (404, 'GROUP_NOT_FOUND') and join(site, who, closed) == 404
    assert members(closed) == ['ann']


def test_a_full_group(site):
    gid = new_group(site, max_members=2)
    ask(site, 'ann', gid, 'bob', 'cat')
    with ThreadPoolExecutor(2) as pool:                                      # two taps, one place left
        assert sorted(pool.map(lambda who: join(site, who, gid), ('bob', 'cat'))) == [201, 409]
    late = ({'bob', 'cat'} - set(members(gid))).pop()
    assert state(site, late, gid)['full'] and ask(site, 'ann', gid, late)[0] == 409
    site('ann').put(f'/api/groups/{gid}', json={'max_members': 3})           # room again: the same card works
    assert join(site, late, gid) == 201


def test_two_taps_at_once_put_me_in_once(site, closed):
    ask(site, 'ann', closed, 'bob')
    with ThreadPoolExecutor(4) as pool:
        assert set(pool.map(lambda _: join(site, 'bob', closed), range(8))) == {201}
    assert members(closed) == ['ann', 'bob']


def test_a_card_works_once_until_i_am_asked_again(site, group):
    ask(site, 'ann', group, 'bob')
    assert join(site, 'bob', group, invited=True) == 201
    assert site('ann').delete(f'/api/groups/{group}/members/bob').status_code == 200
    assert join(site, 'bob', group, invited=True) == 404 and state(site, 'bob', group) == (404, 'GROUP_NOT_FOUND')
    assert members(group) == ['ann'] and market_db.get_group_requests(group, 'ann') == []   # nor a request in my name
    ask(site, 'ann', group, 'bob')
    assert join(site, 'bob', group, invited=True) == 201


def test_being_added_uses_the_invite_up_too(site, closed):
    ask(site, 'ann', closed, 'bob')
    site('ann').post(f'/api/groups/{closed}/members', json={'username': 'bob'})
    site('ann').delete(f'/api/groups/{closed}/members/bob')
    assert join(site, 'bob', closed) == 404


def test_an_invite_settles_my_own_request(site):
    gid = new_group(site, 'public', 'request')
    join(site, 'bob', gid)
    assert [r['username'] for r in market_db.get_group_requests(gid, 'ann')] == ['bob']
    ask(site, 'ann', gid, 'bob', 'cat')
    assert [r['username'] for r in market_db.get_group_requests(gid, 'ann')] == ['bob']   # an invite is not a request
    assert join(site, 'bob', gid) == 201 and members(gid) == ['ann', 'bob']
    assert market_db.get_group_requests(gid, 'ann') == []


@pytest.mark.parametrize('over', ['archive', 'delete'])
def test_a_group_that_is_gone(site, closed, over):
    ask(site, 'ann', closed, 'bob')
    if over == 'delete':
        site('ann').delete(f'/api/groups/{closed}')
    else:
        with market_db.Session() as s:
            s.query(market_db.Group).update({'archived_at': datetime.utcnow()})
            s.commit()
    assert state(site, 'bob', closed) == (404, 'GROUP_NOT_FOUND') and join(site, 'bob', closed) == 404
