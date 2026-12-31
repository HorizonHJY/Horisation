"""Moderation endpoints and cross-surface block enforcement on isolated SQLite."""
from datetime import datetime, timedelta
from io import BytesIO

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import (auth_controller, feedback_controller, friends_controller,
                                groups_controller, market_controller, market_db,
                                market_task_controller, market_task_db, mbti_db, moderation_db,
                                moderation_controller, places_db, xp_db)
from Backend.Controller.user_manager import user_manager
from Backend.Controller import friends_socket
from Backend.Controller.socketio_instance import socketio

PASSWORD = 'TestPassword123'


@pytest.fixture
def api(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/moderation.db',
                           connect_args={'check_same_thread': False})
    sessions = sessionmaker(bind=engine)
    for module in (market_db, market_task_db, moderation_db, mbti_db, xp_db):
        monkeypatch.setattr(module, 'engine', engine)
        monkeypatch.setattr(module, 'Session', sessions)
    market_db.Base.metadata.create_all(engine)
    moderation_db.init_moderation_db()  # PR2 has a separate declarative base.
    mbti_db.Base.metadata.create_all(engine)
    xp_db.Base.metadata.create_all(engine)
    for name, role, display in [('alice', 'user', '甲'), ('bob', 'user', '乙'),
                                 ('carol', 'user', '丙'), ('boss', 'admin', '管理员'),
                                 ('horizon', 'horizon', '站长')]:
        market_db.db_create_user(name, PASSWORD, role, display_name=display)
        market_db.db_create_session(name, name, datetime.utcnow() + timedelta(days=5))
    market_db.upsert_category('furniture', 'Furniture', 0, True)
    monkeypatch.setattr(friends_socket.online_registry, 'is_online', lambda u: True)
    app = Flask(__name__)
    app.secret_key = 'moderation-test'
    app.config['TESTING'] = True
    for bp in (auth_controller.auth_bp, moderation_controller.moderation_bp,
               market_controller.market_bp, feedback_controller.feedback_bp,
               friends_controller.friends_bp, groups_controller.groups_bp,
               market_task_controller.task_bp):
        app.register_blueprint(bp)
    socketio.init_app(app, async_mode='threading')
    client = app.test_client()
    def call(method, path, user='alice', **kwargs):
        with client.session_transaction() as state:
            state.clear()
            if user:
                state['session_token'] = user
        return client.open(path, method=method, **kwargs)
    call.client, call.app, call.sessions = client, app, sessions
    yield call
    engine.dispose()


def listing(owner='bob', name='Table'):
    return market_db.create_listing(owner, name, 'A table', 10, 'furniture', 'dm')


def report(api, kind, target_id, user='alice', **extra):
    return api('POST', '/api/moderation/reports', user=user,
               json={'target_type': kind, 'target_id': target_id, 'reason': 'spam', **extra})


def resolve(api, report_id, action, user='boss', **extra):
    return api('PUT', f'/api/moderation/admin/reports/{report_id}', user=user,
               json={'action': action, **extra})


def test_report_creation_validation_dedupe_and_self(api):
    lid = listing()
    response = report(api, 'listing', lid)
    assert response.status_code == 201
    row = response.json['report']
    assert row['target_owner'] == 'bob' and row['status'] == 'open'
    duplicate = report(api, 'listing', lid)
    assert duplicate.status_code == 409 and duplicate.json['code'] == 'ALREADY_REPORTED'
    assert report(api, 'listing', lid, user='bob').status_code == 400
    assert report(api, 'listing', lid, user=None).status_code == 401
    assert report(api, 'listing', lid, note='x' * 301).status_code == 400
    assert report(api, 'listing', lid, note=['not text']).status_code == 400
    assert report(api, 'listing', lid, reason='invalid').status_code == 400
    assert report(api, 'unknown', lid).status_code == 400
    assert report(api, 'listing', 'missing').status_code == 404
    assert resolve(api, row['id'], 'ignore', user='carol').status_code == 403
    assert resolve(api, row['id'], 'ignore').status_code == 200
    assert report(api, 'listing', lid, note='x' * 300).status_code == 201


@pytest.mark.parametrize('admin', ['boss', 'horizon'])
@pytest.mark.parametrize('kind', ['listing', 'message'])
@pytest.mark.parametrize('action', ['ignore', 'hide', 'delete', 'suspend'])
def test_resolution_all_actions_on_listing_and_board(api, kind, action, admin):
    target_id = listing() if kind == 'listing' else market_db.post_message('bob', '乙', 'Hello')['id']
    rid = report(api, kind, target_id).json['report']['id']
    response = resolve(api, rid, action, user=admin)
    assert response.status_code == 200, response.json
    row = response.json['report']
    assert row['action'] == action and row['resolved_by'] == admin and row['resolved_at']
    assert row['status'] == ('dismissed' if action == 'ignore' else 'resolved')
    model = market_db.Listing if kind == 'listing' else market_db.Message
    path, key = ('/api/market/listings', 'listings') if kind == 'listing' else ('/api/feedback/messages', 'messages')
    if action in ('hide', 'delete'):
        assert target_id not in {r['id'] for r in api('GET', path).json[key]}
    if action == 'hide':
        moderation_db.unhide(kind, target_id)
        assert target_id in {r['id'] for r in api('GET', path).json[key]}
    if action == 'delete':
        with api.sessions() as db:
            assert db.get(model, target_id) is None
    if action == 'suspend':
        assert user_manager.validate_session('bob') is None
        response = api('POST', '/api/auth/login', user=None,
                       json={'username': 'bob', 'password': PASSWORD})
        assert response.status_code == 403 and response.json['code'] == 'SUSPENDED'
        assert api('POST', '/api/auth/login', user=None,
                   json={'username': 'bob', 'password': 'wrong'}).status_code == 401
        assert market_db.db_get_user('bob')['suspended_until']
    assert resolve(api, rid, 'ignore', user=admin).status_code == 409


def test_admin_preview_sla_count_and_suspend_validation(api):
    rid = report(api, 'listing', listing(name='Preview title')).json['report']['id']
    with api.sessions.begin() as db:
        db.get(moderation_db.Report, rid).created_at = datetime.utcnow() - timedelta(hours=25)
    response = api('GET', '/api/moderation/admin/reports', user='boss')
    row = response.json['reports'][0]
    assert row['target_preview'] == 'Preview title'
    assert row['overdue'] and row['age_hours'] >= 25
    count = api('GET', '/api/moderation/admin/reports/count', user='horizon')
    assert count.json == {'ok': True, 'open': 1, 'overdue': 1}
    assert api('GET', '/api/moderation/admin/reports', user='alice').status_code == 403
    for days in (0, -1, True, '7', 366):
        assert resolve(api, rid, 'suspend', days=days).status_code == 400
    assert resolve(api, rid, 'suspend', days=2).status_code == 200
    until = market_db.db_get_user('bob')['suspended_until']
    assert datetime.utcnow() + timedelta(days=1, hours=23) < until < datetime.utcnow() + timedelta(days=2, minutes=1)
    with api.sessions.begin() as db:
        db.query(market_db.User).filter_by(username='bob').update(
            {'suspended_until': datetime.utcnow() - timedelta(seconds=1)})
    assert user_manager.validate_session('bob') is not None


def test_block_symmetry_unblock_and_history_kept(api):
    alice_lid, bob_lid = listing('alice'), listing('bob')
    alice_post = market_db.post_message('alice', '甲', 'from A')['id']
    bob_post = market_db.post_message('bob', '乙', 'from B')['id']
    market_db.save_chat_message('alice:bob', 'bob', 'Historic message')
    assert api('POST', '/api/moderation/blocks/bob').status_code == 200
    assert api('POST', '/api/moderation/blocks/bob').status_code == 200
    assert moderation_db.blocked_pairs('alice') == frozenset({'bob'})
    assert moderation_db.blocked_pairs('bob') == frozenset({'alice'})
    blocks = api('GET', '/api/moderation/blocks').json['blocks']
    assert len(blocks) == 1 and blocks[0]['display_name'] == '乙'
    for viewer, other, hidden_lid, hidden_post in [('alice', 'bob', bob_lid, bob_post),
                                                   ('bob', 'alice', alice_lid, alice_post)]:
        assert hidden_lid not in {r['id'] for r in api('GET', '/api/market/listings', user=viewer).json['listings']}
        assert hidden_post not in {r['id'] for r in api('GET', '/api/feedback/messages', user=viewer).json['messages']}
        assert api('GET', f'/api/market/listings/{hidden_lid}', user=viewer).status_code == 404
        assert api('GET', f'/api/market/user/{other}', user=viewer).json['listings'] == []
        rooms = api('GET', '/api/friends/conversations', user=viewer).json['conversations']
        assert rooms and rooms[0]['blocked'] is True
        history = api('GET', f'/api/friends/{other}/history', user=viewer).json
        assert history['blocked'] is True and history['messages'][0]['content'] == 'Historic message'
        response = api('POST', '/api/friends/requests', user=viewer, json={'to_user': other})
        assert response.status_code == 403 and response.json['code'] == 'BLOCKED'
        response = api('POST', f'/api/friends/{other}/contact/request', user=viewer)
        assert response.status_code == 403 and response.json['code'] == 'BLOCKED'
        assert api('POST', f'/api/auth/users/{other}/wall', user=viewer, json={'content': 'Hi'}).status_code == 403
    assert api('POST', '/api/moderation/blocks/alice').status_code == 400
    assert api('POST', '/api/moderation/blocks/horizon').status_code == 403
    assert api('DELETE', '/api/moderation/blocks/bob').status_code == 200
    assert api('DELETE', '/api/moderation/blocks/bob').status_code == 200
    assert bob_lid in {r['id'] for r in api('GET', '/api/market/listings').json['listings']}
    assert api('GET', '/api/friends/bob/history').json['blocked'] is False
    assert api('POST', '/api/friends/requests', json={'to_user': 'bob'}).status_code == 201


def test_socket_chat_and_system_cards_refuse_both_directions(api):
    moderation_db.block('alice', 'bob')
    for sender, other in [('alice', 'bob'), ('bob', 'alice')]:
        api('GET', '/api/moderation/blocks', user=sender)
        client = socketio.test_client(api.app, flask_test_client=api.client)
        client.get_received()
        client.emit('chat_send', {'to_user': other, 'content': 'Forbidden', 'client_id': 'pending'})
        events = client.get_received()
        assert any(e['name'] == 'chat_error' and e['args'][0]['code'] == 'BLOCKED' for e in events)
        assert friends_socket.send_system_card(sender, other, 'contact', {}) is None
        assert any(e['name'] == 'chat_error' and e['args'][0]['code'] == 'BLOCKED'
                   for e in client.get_received())
        client.disconnect()
    with api.sessions() as db:
        assert db.query(market_db.PrivateChatMessage).count() == 0
    moderation_db.unblock('alice', 'bob')
    api('GET', '/api/moderation/blocks')
    client = socketio.test_client(api.app, flask_test_client=api.client)
    client.emit('chat_send', {'to_user': 'bob', 'content': 'Allowed'})
    assert any(e['name'] == 'chat_message' for e in client.get_received())
    client.disconnect()


@pytest.mark.parametrize('surface', ['listing_create', 'listing_edit', 'board', 'wall', 'group'])
def test_banned_word_returns_422(api, surface):
    bad = 'CHILD PORNOGRAPHY'
    if surface == 'listing_create':
        response = api('POST', '/api/market/listings', data={
            'title': bad, 'description': 'text', 'price': '10', 'category': 'furniture',
            'contact': 'dm', 'images': (BytesIO(b'image'), 'image.jpg')})
    elif surface == 'listing_edit':
        response = api('PUT', '/api/market/listings/' + listing('alice'), json={'description': bad})
    elif surface == 'board':
        response = api('POST', '/api/feedback/messages', json={'content': bad})
    elif surface == 'wall':
        response = api('POST', '/api/auth/users/bob/wall', json={'content': bad})
    else:
        gid = market_db.create_group('Test group', 'alice')['id']
        response = api('POST', f'/api/groups/{gid}/messages', json={'content': bad})
    assert response.status_code == 422, response.json
    assert response.json['code'] == 'CONTENT_BLOCKED'


def test_rail_cache_never_leaks_blocked_or_hidden_listing(api):
    lids = [listing('bob', f'Table {i}') for i in range(4)]
    for lid in lids:
        market_db.add_image(lid, 'https://image.test/p.png', 'fake-key', 0)
    assert api('GET', '/api/market/rail').json['items']
    moderation_db.block('bob', 'alice')
    assert api('GET', '/api/market/rail').json['items'] == []
    moderation_db.unblock('bob', 'alice')
    for lid in lids:
        moderation_db.hide('listing', lid, 'boss')
    assert api('GET', '/api/market/rail', user=None).json['items'] == []


def test_board_filters_replies_references_and_pagination(api):
    root = market_db.post_message('carol', '丙', 'Thread')['id']
    blocked_reply = market_db.post_message('bob', '乙', 'Invisible', root)['id']
    market_db.post_message('carol', '丙', 'Reply with invisible quote', blocked_reply)
    for i in range(7):
        market_db.post_message('bob', '乙', f'blocked {i}')
        listing('bob')
    allowed = listing('carol')
    moderation_db.block('alice', 'bob')
    result = api('GET', '/api/feedback/messages').json
    assert result['total'] == 1 and len(result['messages']) == 1
    top = result['messages'][0]
    assert top['reply_count'] == 1 and top['top_replies'][0]['reply_to'] is None
    listing_result = api('GET', '/api/market/listings?limit=1').json
    assert listing_result['total'] == 1 and listing_result['listings'][0]['id'] == allowed
    assert listing_result['has_more'] is False


def test_other_public_feeds_hide_and_block_symmetrically(api):
    from datetime import date
    wanted = market_db.create_wanted('bob', 'Wanted', 'A chair', 'other', 'dm')
    sublet = market_db.create_sublet('bob', 'Apt', 900, date.today(),
                                    date.today() + timedelta(days=30))
    task = market_task_db.create_task('bob', 'Help', 'Carry chair', 'other', 5)['id']
    feeds = [('wanted', wanted, '/api/market/wanted', 'items'),
             ('sublet', sublet, '/api/market/sublets', 'items'),
             ('task', task, '/api/market/tasks/', 'tasks')]
    for kind, target_id, path, key in feeds:
        assert target_id in {r['id'] for r in api('GET', path).json[key]}
        moderation_db.hide(kind, target_id, 'boss')
        assert target_id not in {r['id'] for r in api('GET', path, user=None).json[key]}
        moderation_db.unhide(kind, target_id)
    moderation_db.block('bob', 'alice')
    for kind, target_id, path, key in feeds:
        assert target_id not in {r['id'] for r in api('GET', path).json[key]}
        detail_path = path.rstrip('/') + '/' + target_id
        assert api('GET', detail_path).status_code == 404
    # The reverse direction is also filtered when the blocker browses.
    other_wanted = market_db.create_wanted('alice', 'Need', 'A desk', 'other', 'dm')
    assert other_wanted not in {r['id'] for r in api('GET', '/api/market/wanted', user='bob').json['items']}
    moderation_db.unblock('bob', 'alice')
    for kind, target_id, path, key in feeds:
        assert target_id in {r['id'] for r in api('GET', path).json[key]}


def test_wall_reviews_group_messages_and_search_exclusions(api):
    wall = market_db.create_wall_post('carol', 'bob', 'Wall hello')['id']
    gid = market_db.create_group('Group', 'bob')['id']
    market_db.add_group_member(gid, 'alice', owner='bob')
    message = market_db.post_group_message(gid, 'bob', 'Group hello')['id']
    with api.sessions.begin() as db:
        review = market_db.Review(id='review', deal_id='deal', from_user='bob', to_user='carol',
                                 rating=4, note='Useful', created_at=datetime.utcnow() - timedelta(days=8))
        db.add(review)
    assert api('GET', '/api/auth/users/carol/reviews').json['count'] == 1
    assert api('GET', '/api/auth/users/carol/wall').json['posts']
    assert api('GET', f'/api/groups/{gid}/messages').json['messages']
    for kind, target_id in [('wall_post', wall), ('review', 'review'), ('group_message', message)]:
        moderation_db.hide(kind, target_id, 'boss')
    assert api('GET', '/api/auth/users/carol/reviews').json['reviews'] == []
    assert api('GET', '/api/auth/users/carol/reviews').json['count'] == 0
    assert api('GET', '/api/auth/users/carol/wall').json['posts'] == []
    assert message not in {r['id'] for r in api('GET', f'/api/groups/{gid}/messages').json['messages']}
    for kind, target_id in [('wall_post', wall), ('review', 'review'), ('group_message', message)]:
        moderation_db.unhide(kind, target_id)
    moderation_db.block('bob', 'alice')
    assert api('GET', '/api/auth/users/carol/reviews').json['reviews'] == []
    assert api('GET', '/api/auth/users/carol/wall').json['posts'] == []
    assert message not in {r['id'] for r in api('GET', f'/api/groups/{gid}/messages').json['messages']}
    assert api('GET', '/api/friends/users?q=bob').json['users'] == []
    moderation_db.unblock('bob', 'alice')
    assert api('GET', '/api/friends/users?q=bob').json['users'][0]['username'] == 'bob'


def test_private_message_report_access_hide_and_delete(api):
    msg = market_db.save_chat_message('alice:bob', 'bob', 'Private hello')
    assert report(api, 'private_message', msg['id'], user='carol').status_code == 404
    rid = report(api, 'private_message', msg['id']).json['report']['id']
    assert resolve(api, rid, 'hide').status_code == 200
    assert api('GET', '/api/friends/bob/history').json['messages'] == []
    rooms = api('GET', '/api/friends/conversations').json['conversations']
    assert len(rooms) == 1 and rooms[0]['last_content'] == ''
    moderation_db.unhide('private_message', msg['id'])
    assert api('GET', '/api/friends/bob/history').json['messages'][0]['content'] == 'Private hello'
    rid = report(api, 'private_message', msg['id']).json['report']['id']
    assert resolve(api, rid, 'delete').status_code == 200
    assert api('GET', '/api/friends/bob/history').json['messages'] == []


def test_existing_socket_cannot_send_after_suspension(api):
    api('GET', '/api/moderation/blocks', user='bob')
    client = socketio.test_client(api.app, flask_test_client=api.client)
    client.get_received()
    rid = report(api, 'listing', listing()).json['report']['id']
    assert resolve(api, rid, 'suspend').status_code == 200
    client.emit('chat_send', {'to_user': 'alice', 'content': 'Should fail'})
    assert any(e['name'] == 'chat_error' and e['args'][0]['code'] == 'INVALID_SESSION'
               for e in client.get_received())
    with api.sessions() as db:
        assert db.query(market_db.PrivateChatMessage).count() == 0
    client.disconnect()


def test_blocked_market_cards_and_push_fanout(api, monkeypatch):
    from Backend.Controller import push_controller
    moderation_db.block('alice', 'bob')
    assert push_controller.notify_push('alice', {'body': 'not delivered'}, sender='bob') == 0
    with api.app.app_context():
        monkeypatch.setattr(socketio, 'emit', lambda *a, **kw: None)
        assert market_controller._send_meetup_card('offer', 'alice', 'bob', 'alice', {}) is None
    assert api('POST', f'/api/market/listings/{listing()}/interest').status_code == 403
    with api.sessions() as db:
        assert db.query(market_db.PrivateChatMessage).count() == 0


@pytest.mark.parametrize('blocker,blocked', [('alice', 'bob'), ('bob', 'alice')])
def test_blocked_offer_proposals_leave_no_writes(api, blocker, blocked):
    lid = market_db.create_listing('bob', 'Desk', 'Oak', 20, 'furniture', 'dm', negotiable=True)
    previous = market_db.create_offer(lid, None, 'alice', 10, 'Previous offer')
    moderation_db.block(blocker, blocked)
    response = api('POST', f'/api/market/listings/{lid}/offers',
                   json={'amount': 12, 'message': 'Unwanted text'})
    assert response.status_code == 403 and response.json['code'] == 'BLOCKED'
    assert market_db.get_offer(previous['id'])['status'] == 'pending'
    with api.sessions() as db:
        assert db.query(market_db.ListingOffer).count() == 1
        assert db.query(market_db.PrivateChatMessage).count() == 0


@pytest.mark.parametrize('blocker,blocked', [('alice', 'bob'), ('bob', 'alice')])
@pytest.mark.parametrize('proposer', ['alice', 'bob'])
def test_blocked_meetup_proposals_leave_no_writes(api, blocker, blocked, proposer):
    lid = listing()
    at = datetime.utcnow() + timedelta(days=1)
    previous = market_db.create_meetup(lid, 'bob', 'alice', 'alice', at)
    moderation_db.block(blocker, blocked)
    response = api('POST', '/api/market/meetup', user=proposer,
                   json={'listing_id': lid, 'buyer': 'alice', 'at': at.isoformat()})
    assert response.status_code == 403 and response.json['code'] == 'BLOCKED'
    assert market_db.get_meetup(previous['id'])['status'] == 'pending'
    with api.sessions() as db:
        assert db.query(market_db.MarketMeetup).count() == 1
        assert db.query(market_db.PrivateChatMessage).count() == 0


@pytest.mark.parametrize('blocker,blocked', [('alice', 'bob'), ('bob', 'alice')])
@pytest.mark.parametrize('responder', ['alice', 'bob'])
def test_blocked_meetup_accept_leaves_live_meetups_unchanged(api, blocker, blocked, responder):
    lid = listing()
    proposer = 'bob' if responder == 'alice' else 'alice'
    at = datetime.utcnow() + timedelta(days=1)
    previous = market_db.create_meetup(lid, 'bob', 'alice', proposer, at)
    market_db.update_meetup_status(previous['id'], 'accepted')
    pending = market_db.create_meetup(lid, 'bob', 'alice', proposer, at + timedelta(hours=1))
    moderation_db.block(blocker, blocked)
    response = api('POST', f'/api/market/meetup/{pending["id"]}/respond', user=responder,
                   json={'action': 'accept'})
    assert response.status_code == 403 and response.json['code'] == 'BLOCKED'
    assert market_db.get_meetup(previous['id'])['status'] == 'accepted'
    assert market_db.get_meetup(pending['id'])['status'] == 'pending'
    with api.sessions() as db:
        assert db.query(market_db.PrivateChatMessage).count() == 0


@pytest.mark.parametrize('blocker,blocked', [('alice', 'bob'), ('bob', 'alice')])
@pytest.mark.parametrize('action', ['decline', 'cancel', 'withdraw'])
def test_blocked_meetup_deescalation_is_allowed(api, blocker, blocked, action):
    mid = market_db.create_meetup(listing(), 'bob', 'alice', 'alice',
                                  datetime.utcnow() + timedelta(days=1))['id']
    moderation_db.block(blocker, blocked)
    if action == 'decline':
        response = api('POST', f'/api/market/meetup/{mid}/respond', user='bob',
                       json={'action': 'decline'})
    else:
        response = api('POST', f'/api/market/meetup/{mid}/cancel',
                       user='alice' if action == 'withdraw' else 'bob')
    assert response.status_code == 200
    assert market_db.get_meetup(mid)['status'] == ('declined' if action == 'decline' else 'cancelled')


@pytest.mark.parametrize('blocker,blocked', [('alice', 'bob'), ('bob', 'alice')])
@pytest.mark.parametrize('action', ['accept', 'decline'])
def test_blocked_offer_response_leaves_offer_and_listing_unchanged(api, blocker, blocked, action):
    lid = market_db.create_listing('bob', 'Desk', 'Oak', 20, 'furniture', 'dm', negotiable=True)
    offer = market_db.create_offer(lid, None, 'alice', 10)
    moderation_db.block(blocker, blocked)
    response = api('POST', f'/api/market/offers/{offer["id"]}/respond', user='bob',
                   json={'action': action})
    assert response.status_code == 403 and response.json['code'] == 'BLOCKED'
    assert market_db.get_offer(offer['id'])['status'] == 'pending'
    assert market_db.get_listing(lid)['status'] == 'active'
    with api.sessions() as db:
        assert db.query(market_db.PrivateChatMessage).count() == 0


def test_offer_message_filter_runs_before_superseding_or_sending(api):
    lid = market_db.create_listing('bob', 'Desk', 'Oak', 20, 'furniture', 'dm', negotiable=True)
    first = api('POST', f'/api/market/listings/{lid}/offers',
                json={'amount': 10, 'message': 'Can collect today'})
    assert first.status_code == 201 and first.json['offer']['message'] == 'Can collect today'
    response = api('POST', f'/api/market/listings/{lid}/offers',
                   json={'amount': 12, 'message': 'CHILD PORNOGRAPHY'})
    assert response.status_code == 422 and response.json['code'] == 'CONTENT_BLOCKED'
    assert market_db.get_offer(first.json['offer']['id'])['status'] == 'pending'
    with api.sessions() as db:
        assert db.query(market_db.ListingOffer).count() == 1
        assert db.query(market_db.PrivateChatMessage).count() == 1
    # Decline reasons are server enums, not a second free-text channel.
    response = api('POST', f'/api/market/offers/{first.json["offer"]["id"]}/respond', user='bob',
                   json={'action': 'decline', 'decline_reason': 'CHILD PORNOGRAPHY'})
    assert response.status_code == 200 and response.json['offer']['decline_reason'] == 'seller'
    with api.sessions() as db:
        assert all('CHILD PORNOGRAPHY' not in row.content for row in db.query(market_db.PrivateChatMessage))


def test_rail_cache_write_evicts_expired_exclusion_keys(api, monkeypatch):
    import time
    now = time.time()
    monkeypatch.setattr(market_controller, '_RAIL_CACHE', {
        ('expired-viewer',): (now - 1, {}),
        ('live-viewer',): (now + 300, {}),
    })
    assert api('GET', '/api/market/rail?seed=1234').status_code == 200
    assert ('expired-viewer',) not in market_controller._RAIL_CACHE
    assert ('live-viewer',) in market_controller._RAIL_CACHE
    assert len(market_controller._RAIL_CACHE) == 2


def test_hidden_private_messages_do_not_count_in_either_badge_endpoint(api):
    visible = market_db.save_chat_message('alice:bob', 'bob', 'Visible')
    hidden = market_db.save_chat_message('alice:bob', 'bob', 'Hidden')
    moderation_db.hide('private_message', hidden['id'], 'boss')
    for expected in (1, 0):
        unread = api('GET', '/api/friends/unread').json
        notifications = api('GET', '/api/friends/notifications').json['unread']
        conversation = api('GET', '/api/friends/conversations').json['conversations'][0]
        counts = {'bob': expected} if expected else {}
        assert unread['total'] == notifications['total'] == conversation['unread'] == expected
        assert unread['by_friend'] == notifications['by_friend'] == counts
        moderation_db.hide('private_message', visible['id'], 'boss')


def test_export_card_filters_hidden_listings_before_render(api, monkeypatch):
    hidden, visible = listing('alice', 'Hidden desk'), listing('alice', 'Visible desk')
    rendered = []
    def render(rows, *args):
        rendered.append([row['id'] for row in rows])
        return b'png'
    monkeypatch.setattr(market_controller.export_card, 'export_card_png', render)
    assert api('GET', '/api/market/export-card.png').status_code == 200
    assert set(rendered[-1]) == {hidden, visible}
    moderation_db.hide('listing', hidden, 'boss')
    assert api('GET', '/api/market/export-card.png').status_code == 200
    assert rendered[-1] == [visible]
    moderation_db.hide('listing', visible, 'boss')
    response = api('GET', '/api/market/export-card.png')
    assert response.status_code == 400 and response.json['code'] == 'NO_ACTIVE_LISTINGS'
    assert len(rendered) == 2


def test_place_comment_can_be_reported_and_deleted(api, monkeypatch):
    monkeypatch.setattr(places_db, 'Session', api.sessions)
    places_db.Base.metadata.create_all(api.sessions.kw['bind'])
    place = places_db.create_place({'category': 'trail', 'title': 'Park'}, 'horizon')['id']
    places_db.save_comment(place, 'bob', {'score': 1, 'text': 'Buy my course'})
    cid = places_db.list_comments(place, 'alice')[0]['id']
    places_db.vote_comment(cid, 'alice', -1)
    response = report(api, 'place_comment', cid)
    assert response.status_code == 201 and response.json['report']['target_owner'] == 'bob'
    assert report(api, 'place_comment', cid, user='bob').status_code == 400   # your own
    assert report(api, 'place_comment', 'gone').status_code == 404
    assert resolve(api, response.json['report']['id'], 'delete').status_code == 200
    assert places_db.list_comments(place, 'alice') == [] and places_db.list_votes(cid) == []
    assert places_db.get_place(place)['score'] is None
