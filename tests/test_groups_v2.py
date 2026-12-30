"""Groups API and migrations use isolated SQLite databases, never the app DB."""
import ast
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import wraps
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Blueprint, Flask, current_app, jsonify, request, session
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from Backend import Controller
from Backend.Controller import market_db as db, r2_manager, moderation_db
from Backend.Service.visibility import exclude_for

online_registry = SimpleNamespace(is_online=Mock())
socketio = SimpleNamespace(emit=Mock(), start_background_task=Mock())


@pytest.fixture
def api(monkeypatch, tmp_path):
    engine = create_engine(f'sqlite:///{tmp_path / "groups.db"}')
    for model in (db.Group, db.GroupMember, db.GroupMessage, db.GroupJoinRequest, db.MessageReaction):
        model.__table__.create(engine)
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    monkeypatch.setattr(moderation_db, 'engine', engine)
    monkeypatch.setattr(moderation_db, 'Session', sessionmaker(bind=engine))
    moderation_db.init_moderation_db()
    db._migrate_group_columns()
    users = {n: {'username': n, 'avatar_url': f'/{n}.png'} for n in ('owner', 'alice', 'bob', 'admin')}
    manager = SimpleNamespace(validate_session=users.get, _load_users=lambda: users,
        _find_user=lambda rows, name: (name, rows[name]) if name in rows else (None, None),
        check_permission=lambda name, permission: name == 'admin')
    scope = dict(__name__='Backend.Controller.test_groups_routes', __package__='Backend.Controller',
        wraps=wraps, session=session, request=request, jsonify=jsonify, Blueprint=Blueprint,
        current_app=current_app, user_manager=manager, market_db=db, r2_manager=r2_manager)
    root = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
    auth_tree = ast.parse((root / 'auth_controller.py').read_text())
    for name in ('login_required', 'admin_required'):
        node = next(n for n in auth_tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'auth_controller.py', 'exec'), scope)
    tree = ast.parse((root / 'groups_controller.py').read_text())
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, 'groups_controller.py', 'exec'), scope)
    monkeypatch.setitem(sys.modules, 'Backend.Controller.socketio_instance', SimpleNamespace(socketio=socketio))
    monkeypatch.setitem(sys.modules, 'Backend.Controller.online_registry', online_registry)
    monkeypatch.setattr(Controller, 'online_registry', online_registry, raising=False)
    monkeypatch.setattr(socketio, 'emit', Mock())
    monkeypatch.setattr(socketio, 'start_background_task', Mock())
    monkeypatch.setattr(online_registry, 'is_online', Mock(return_value=True))
    notify = Mock(wraps=scope['_notify'])
    scope['_notify'] = notify
    app = Flask(__name__)
    app.secret_key = 'test-only'
    app.config['TESTING'] = True
    app.register_blueprint(scope['groups_bp'])
    client = app.test_client()
    def call(method, path='', user='owner', **kwargs):
        with client.session_transaction() as sess:
            sess.clear()
            if user:
                sess['session_token'] = user
        return client.open('/api/groups' + path, method=method, **kwargs)
    call.users = users
    yield call, notify
    engine.dispose()


def create(api, **fields):
    call, _ = api
    response = call('POST', json={'name': 'Walking club', **fields})
    assert response.status_code == 201, response.json
    return response.json['group']['id']


@pytest.mark.parametrize('online', [False, True])
@pytest.mark.parametrize('display_name', ['Trail Guide', '   '])
def test_invite_notifies_invitee_and_pushes_only_offline(api, monkeypatch, online, display_name):
    call, notify = api
    gid = create(api)
    notify_push = Mock()
    monkeypatch.setitem(sys.modules, 'Backend.Controller.push_controller', SimpleNamespace(notify_push=notify_push))
    monkeypatch.setattr(online_registry, 'is_online', Mock(return_value=online))
    tasks = []
    monkeypatch.setattr(socketio, 'start_background_task', lambda task: tasks.append(task))
    call.users['owner']['display_name'] = display_name

    result = call('POST', f'/{gid}/members', json={'username': 'alice'})
    assert result.status_code == 201
    assert set(result.json) == {'ok', 'member'}
    assert result.json['member']['username'] == 'alice'
    assert db.is_group_member(gid, 'alice')
    notify.assert_called_once_with('alice', 'group_added', {'gid': gid, 'name': 'Walking club'})
    socketio.emit.assert_called_once_with('group_added', {'gid': gid, 'name': 'Walking club'}, room='user_alice')
    online_registry.is_online.assert_called_once_with('alice')
    notify_push.assert_not_called()
    assert len(tasks) == (0 if online else 1)
    for task in tasks:
        task()
    if not online:
        invitee, payload = notify_push.call_args.args
        assert invitee == 'alice'
        assert payload == {
            'title': 'Walking club',
            'body': f"{display_name.strip() or 'A member'} added you to a group.",
            'url': f'/groups?g={gid}', 'tag': f'group-{gid}',
        }
        assert all(username not in str(payload) for username in ('owner', 'alice', 'bob'))


def test_invite_rejects_nonowner_and_existing_member_without_notifications(api):
    call, notify = api
    gid = create(api)
    assert call('POST', f'/{gid}/members', user='bob', json={'username': 'alice'}).status_code == 403
    assert not db.is_group_member(gid, 'alice')
    notify.assert_not_called()
    assert call('POST', f'/{gid}/members', json={'username': 'alice'}).status_code == 201
    notify.reset_mock()
    assert call('POST', f'/{gid}/members', json={'username': 'alice'}).status_code == 400
    notify.assert_not_called()
    socketio.start_background_task.assert_not_called()


@pytest.mark.parametrize('failure', ['registry', 'schedule', 'push', 'socket'])
def test_invite_notification_failures_do_not_undo_membership(api, monkeypatch, failure):
    call, _ = api
    gid = create(api)
    monkeypatch.setattr(online_registry, 'is_online', Mock(return_value=False,
        side_effect=RuntimeError('unavailable') if failure == 'registry' else None))
    monkeypatch.setitem(sys.modules, 'Backend.Controller.push_controller',
        SimpleNamespace(notify_push=Mock(side_effect=RuntimeError('unavailable'))))
    monkeypatch.setattr(socketio, 'start_background_task',
        Mock(side_effect=RuntimeError('unavailable')) if failure == 'schedule' else lambda task: task())
    if failure == 'socket':
        monkeypatch.setattr(socketio, 'emit', Mock(side_effect=RuntimeError('unavailable')))
    assert call('POST', f'/{gid}/members', json={'username': 'alice'}).status_code == 201
    assert db.is_group_member(gid, 'alice')


def test_defaults_auth_limits_and_settings(api):
    call, _ = api
    assert call('GET', user=None).status_code == 401
    assert call('POST', json=[]).status_code == 400
    gid = create(api, category='sports')
    group = call('GET', f'/{gid}/preview', user='alice').json['group']
    assert (group['visibility'], group['join_policy'], group['member_count'], group['my_status']) == ('public', 'request', 1, 'none')
    assert call('PUT', f'/{gid}', user='alice', json={'name': 'no'}).status_code == 403
    assert call('PUT', f'/{gid}', json={'name': 'Evening walks', 'description': 'Hello', 'recruit': 'Join us', 'max_members': 2}).status_code == 200
    for fields in ({'name': 1}, {'name': 'x'*51}, {'description': 'x'*501}, {'recruit': 'x'*201},
                   {'visibility': 'world'}, {'join_policy': 'any'}, {'max_members': True}, {'max_members': 0}, {'max_members': 2**63}):
        assert call('PUT', f'/{gid}', json=fields).status_code == 400
    for _ in range(4):
        create(api)
    assert call('POST', json={'name': 'sixth'}).status_code == 409
    assert call('POST', f'/{gid}/archive').status_code == 200
    create(api)


@pytest.mark.parametrize('category', ['  ', 'x'*41, 17, None, 'https://example.com', 'www.example.com',
    'bird_watching', 'Walking', '', '<b>sports</b>', '运动健身'])
def test_category_rejects_invalid(api, category):
    assert api[0]('POST', json={'name': 'Club', 'category': category}).status_code == 400


def test_category_curated_list_is_served_and_filters_the_lobby(api):
    call, _ = api
    gid = create(api, category='sports')
    create(api, category='SPORTS', name='Second')
    create(api, category='food', name='Pottery')
    create(api, category='tech', name='Secret', visibility='private')
    archived = create(api, category='travel')
    call('POST', f'/{archived}/archive')
    result = call('GET', '/lobby?category=sports', user='alice').json
    assert result['total'] == 2
    assert len(result['groups']) == 2
    slugs = [c['slug'] for c in result['categories']]
    assert slugs == ['sports', 'study', 'music', 'food', 'travel',
                     'tech', 'career', 'local', 'wellness', 'other']
    assert {'slug', 'label', 'label_zh'} <= set(result['categories'][0])
    assert call('GET', '/categories', user='alice').json['categories'] == result['categories']
    assert call('GET', '/lobby?q=pottery', user='alice').json['total'] == 1
    assert call('GET', '/lobby?page=2', user='alice').json['groups'] == []
    assert call('GET', '/lobby?page=no').status_code == 400
    assert call('GET', '/lobby?page=0').status_code == 400
    assert call('GET', f'/{gid}/preview', user='alice').json['group']['category'] == 'sports'


def test_category_filter_rejects_unknown_slug_without_regex_work(api):
    call, _ = api
    create(api)
    assert call('GET', '/lobby', query_string={'category': 'bird_watching'}).status_code == 400
    assert call('GET', '/lobby', query_string={'q': 'x' * 201}).status_code == 400


def test_category_slug_is_lowercased_and_persisted(api):
    call, _ = api
    gid = create(api, category='SPORTS', owner='alice')
    stored = db.get_group(gid)
    assert stored['category'] == 'sports'
    assert stored['owner'] == 'owner'
    response = call('PUT', f'/{gid}', json={'category': 'Food'})
    assert response.json['group']['category'] == 'food'


@pytest.mark.parametrize('policy,status,my_status', [('open', 201, 'member'), ('request', 201, 'pending'), ('invite', 403, None)])
def test_join_policies(api, policy, status, my_status):
    call, notify = api
    gid = create(api, join_policy=policy)
    result = call('POST', f'/{gid}/join', user='alice', json={'message': 'Hello'})
    assert result.status_code == status
    if my_status:
        assert result.json['my_status'] == my_status
        assert call('GET', f'/{gid}/preview', user='alice').json['group']['my_status'] == my_status
    if policy == 'request':
        notify.assert_called_once()
        assert notify.call_args.args[:2] == ('owner', 'group_join_request')
    assert db.is_group_member(gid, 'alice') == (policy == 'open')


def test_duplicate_withdraw_cooldown_and_accept(api):
    call, _ = api
    gid = create(api)
    r = call('POST', f'/{gid}/join', user='alice').json['request']
    assert call('POST', f'/{gid}/join', user='alice').status_code == 409
    assert call('GET').json['groups'][0]['pending_requests'] == 1
    assert 'pending_requests' not in call('GET', f'/{gid}/preview', user='alice').json['group']
    assert call('GET', f'/{gid}/requests', user='bob').status_code == 403
    assert call('DELETE', f'/{gid}/join', user='bob').status_code == 404
    assert call('DELETE', f'/{gid}/join', user='alice').status_code == 200
    assert call('POST', f'/{gid}/requests/{r["id"]}', json={'action': 'accept'}).status_code == 404
    r = call('POST', f'/{gid}/join', user='alice').json['request']
    assert call('POST', f'/{gid}/requests/{r["id"]}', user='bob', json={'action': 'accept'}).status_code == 403
    assert call('POST', f'/{gid}/requests/{r["id"]}', json={'action': 'bad'}).status_code == 400
    assert call('POST', f'/{gid}/requests/{r["id"]}', json={'action': 'decline'}).status_code == 200
    assert call('POST', f'/{gid}/join', user='alice').status_code == 429
    with db.Session() as s:
        s.get(db.GroupJoinRequest, r['id']).decided_at = datetime.utcnow() - timedelta(hours=24, seconds=1)
        s.commit()
    r = call('POST', f'/{gid}/join', user='alice').json['request']
    pending = call('GET', f'/{gid}/requests').json['requests']
    assert len(pending) == 1 and pending[0]['avatar_url'] == '/alice.png'
    assert call('POST', f'/{gid}/requests/{r["id"]}', json={'action': 'accept'}).status_code == 200
    assert call('POST', f'/{gid}/requests/{r["id"]}', json={'action': 'accept'}).status_code == 404
    assert db.is_group_member(gid, 'alice')
    messages = call('GET', f'/{gid}/messages', user='alice').json['messages']
    assert len(messages) == 1 and messages[0]['kind'] == 'system'
    assert 'alice' in messages[0]['content']
    assert call('POST', f'/{gid}/join', user='alice').json['my_status'] == 'member'


def test_capacity_all_admission_paths_and_atomic_accept(api):
    call, _ = api
    gid = create(api, max_members=2)
    rid = call('POST', f'/{gid}/join', user='alice').json['request']['id']
    assert call('POST', f'/{gid}/members', json={'username': 'bob'}).status_code == 201
    assert call('POST', f'/{gid}/requests/{rid}', json={'action': 'accept'}).status_code == 409
    assert call('GET', f'/{gid}/requests').json['requests'][0]['status'] == 'pending'
    assert call('POST', f'/{gid}/join', user='admin').status_code == 409
    assert call('POST', f'/{gid}/members', json={'username': 'admin'}).status_code == 409
    assert call('PUT', f'/{gid}', json={'max_members': 1}).status_code == 409
    assert call('GET', f'/{gid}/preview', user='admin').json['group']['my_status'] == 'full'
    assert call('DELETE', f'/{gid}/members/bob').status_code == 200
    assert call('POST', f'/{gid}/requests/{rid}', json={'action': 'accept'}).status_code == 200
    assert call('PUT', f'/{gid}', json={'max_members': None, 'join_policy': 'open'}).status_code == 200
    assert call('POST', f'/{gid}/join', user='admin').status_code == 201


def test_cross_group_request_and_message_ids(api):
    call, _ = api
    a, b = create(api), create(api)
    rid = call('POST', f'/{a}/join', user='alice').json['request']['id']
    assert call('POST', f'/{b}/requests/{rid}', json={'action': 'accept'}).status_code == 404
    mid = call('POST', f'/{a}/messages', json={'content': 'hello'}).json['message']['id']
    assert call('DELETE', f'/{b}/messages/{mid}').status_code == 404
    assert call('GET', f'/{b}/messages?after={mid}').status_code == 400


def test_private_nonmembers_and_archives(api):
    call, _ = api
    gid = create(api, visibility='private', join_policy='open')
    for path in (f'/{gid}', f'/{gid}/preview', f'/{gid}/messages'):
        assert call('GET', path, user='alice').status_code == 404
    assert call('POST', f'/{gid}/join', user='alice').status_code == 404
    assert call('GET', '/lobby', user='alice').json['total'] == 0
    assert call('POST', f'/{gid}/members', json={'username': 'alice'}).status_code == 201
    assert call('GET', f'/{gid}/preview', user='alice').status_code == 200
    assert call('GET', '/admin/groups', user='alice').status_code == 403
    assert call('POST', f'/admin/groups/{gid}/archive', user='alice').status_code == 403
    assert call('GET', '/admin/groups', user='admin').json['total'] == 1
    assert call('POST', f'/admin/groups/{gid}/archive', user='admin').status_code == 200
    assert call('GET', f'/{gid}').status_code == 404
    assert call('POST', f'/{gid}/messages', json={'content': 'no'}).status_code == 404
    assert call('POST', f'/{gid}/join', user='bob').status_code == 404
    assert call('PUT', f'/{gid}', json={'visibility': 'public'}).status_code == 404
    assert call('GET').json['groups'] == []
    assert call('GET', '/admin/groups', user='admin').json['groups'][0]['archived_at']


def test_message_soft_delete_and_incremental_cursor(api):
    call, _ = api
    gid = create(api, join_policy='open')
    call('POST', f'/{gid}/join', user='alice')
    first = call('POST', f'/{gid}/messages', json={'content': 'one'}).json['message']
    second = call('POST', f'/{gid}/messages', user='alice', json={'content': 'two'}).json['message']
    assert [m['id'] for m in call('GET', f'/{gid}/messages?after={first["id"]}').json['messages']] == [second['id']]
    assert call('DELETE', f'/{gid}/messages/{first["id"]}', user='alice').status_code == 403
    assert call('DELETE', f'/{gid}/messages/{second["id"]}', user='bob').status_code == 403
    assert call('DELETE', f'/{gid}/messages/{second["id"]}', user='alice').status_code == 200
    messages = call('GET', f'/{gid}/messages?after={first["id"]}').json['messages']
    assert messages[0]['deleted_at'] and messages[0]['content'] == ''
    with db.Session() as s:
        assert s.get(db.GroupMessage, second['id']).content == 'two'
    assert call('DELETE', f'/{gid}/messages/{first["id"]}', user='admin').status_code == 200


def test_chat_list_last_message_and_unread(api):
    call, notify = api
    call.users['alice']['display_name'] = 'Ally'
    gid = create(api, join_policy='open')
    def mine(user):
        return next(g for g in call('GET', user=user).json['groups'] if g['id'] == gid)
    def unread(user):
        return db.get_group_unread_counts(user, exclude_for(user)).get(gid, 0)
    def say(user, content):
        return call('POST', f'/{gid}/messages', user=user, json={'content': content}).json['message']['id']

    say('owner', 'before alice came')
    assert call('POST', f'/{gid}/join', user='alice').status_code == 201
    # Neither the history from before you joined nor a "joined" line is unread.
    assert (unread('alice'), mine('alice')['last_content']) == (0, 'before alice came')

    notify.reset_mock()
    first, last = say('alice', 'hi'), say('alice', 'anyone here?')
    assert [c.args for c in notify.call_args_list] == [('owner', 'group_message', {'group_id': gid})] * 2
    row = mine('owner')
    assert (unread('owner'), row['last_sender'], row['last_sender_display'], row['last_content']) == (
        2, 'alice', 'Ally', 'anyone here?')
    assert unread('alice') == 0  # your own words are never unread

    call('DELETE', f'/{gid}/messages/{last}', user='alice')
    assert (unread('owner'), mine('owner')['last_content']) == (1, 'hi')
    moderation_db.block('owner', 'alice')
    assert (unread('owner'), mine('owner')['last_content']) == (0, 'before alice came')
    moderation_db.unblock('owner', 'alice')

    assert call('POST', f'/{gid}/read', user='bob').status_code == 403
    assert call('POST', f'/{gid}/read').status_code == 200
    assert unread('owner') == 0
    say('alice', 'again')
    assert db.get_group_unread_counts('owner', exclude_for('owner')) == {gid: 1}
    call('POST', f'/{gid}/archive')
    assert db.get_group_unread_counts('owner', exclude_for('owner')) == {}


def test_quiet_group_is_dated_by_the_day_you_joined(api):
    call, _ = api
    gid = create(api)
    group = call('GET').json['groups'][0]
    assert group['id'] == gid and group['last_content'] is None and group['last_sender_display'] == ''
    assert abs(datetime.now(timezone.utc) - datetime.fromisoformat(group['last_at'])) < timedelta(minutes=1)


def test_requests_for_every_owned_group_in_one_list(api):
    call, _ = api
    first, second = create(api), create(api, name='Board games')
    call('POST', f'/{first}/join', user='alice', json={'message': 'hello'})
    call('POST', f'/{second}/join', user='bob')
    rows = db.get_owned_group_requests('owner')
    assert [(r['from_user'], r['group_name'], r['message']) for r in rows] == [
        ('alice', 'Walking club', 'hello'), ('bob', 'Board games', '')]
    assert db.get_owned_group_requests('alice') == []
    call('POST', f'/{first}/requests/{rows[0]["id"]}', json={'action': 'accept'})
    call('POST', f'/{second}/archive')
    assert db.get_owned_group_requests('owner') == []


def test_cover_validation_replacement_delete_and_failure(api, monkeypatch):
    call, _ = api
    gid = create(api)
    upload = Mock(side_effect=[('one', 'https://cdn/one'), ('two', 'https://cdn/two'), RuntimeError('unavailable')])
    delete = Mock(return_value=True)
    monkeypatch.setattr(r2_manager, 'upload_image', upload)
    monkeypatch.setattr(r2_manager, 'delete_image', delete)
    def cover(user='owner', name='cover.png', content=b'image'):
        return call('POST', f'/{gid}/cover', user=user, data={'cover': (BytesIO(content), name)})
    assert cover(user='alice').status_code == 403
    assert cover(name='bad.svg').status_code == 400
    assert cover(content=b'x'*(5*1024*1024+1)).status_code == 400
    upload.assert_not_called()
    response = cover()
    assert response.status_code == 200
    assert 'cover_key' not in response.json['group']
    assert response.json['group']['cover_url'] == 'https://cdn/one'
    assert upload.call_args.kwargs == {'prefix': 'groups'}
    assert db.get_group(gid)['cover_key'] == 'one'
    delete.assert_not_called()
    assert cover().status_code == 200
    delete.assert_called_with('one')
    assert cover().status_code == 502
    assert db.get_group(gid)['cover_key'] == 'two'
    assert call('DELETE', f'/{gid}/cover', user='alice').status_code == 403
    response = call('DELETE', f'/{gid}/cover')
    assert response.status_code == 200
    assert 'cover_key' not in response.json['group']
    assert response.json['group']['cover_url'] is None
    delete.assert_called_with('two')
    assert db.get_group(gid)['cover_url'] is None


def test_group_hard_delete_cascades_requests(api, monkeypatch):
    call, _ = api
    gid = create(api)
    db.set_group_cover(gid, 'owner', 'groups/cover.png', 'https://cdn/cover.png')
    delete = Mock(return_value=True)
    monkeypatch.setattr(r2_manager, 'delete_image', delete)
    call('POST', f'/{gid}/join', user='alice')
    call('POST', f'/{gid}/messages', json={'content': 'hi'})
    assert call('DELETE', f'/{gid}', user='alice').status_code == 403
    delete.assert_not_called()
    assert call('DELETE', f'/{gid}').status_code == 200
    delete.assert_called_once_with('groups/cover.png')
    with db.Session() as s:
        for model in (db.GroupMember, db.GroupMessage, db.GroupJoinRequest):
            assert s.query(model).filter_by(group_id=gid).count() == 0


def test_cover_db_failure_cleans_new_upload_and_keeps_old(api, monkeypatch):
    call, _ = api
    gid = create(api)
    db.set_group_cover(gid, 'owner', 'old', 'https://cdn/old')
    monkeypatch.setattr(r2_manager, 'upload_image', Mock(return_value=('new', 'https://cdn/new')))
    delete = Mock(return_value=True)
    monkeypatch.setattr(r2_manager, 'delete_image', delete)
    monkeypatch.setattr(db, 'set_group_cover', Mock(side_effect=db.GroupError('Conflict', 409)))
    response = call('POST', f'/{gid}/cover', data={'cover': (BytesIO(b'image'), 'cover.png')})
    assert response.status_code == 409
    delete.assert_called_once_with('new')
    assert db.get_group(gid)['cover_key'] == 'old'


def test_lobby_pagination_has_no_gaps_or_duplicates(api):
    call, _ = api
    for index in range(23):
        db.create_group(f'Club {index}', f'owner-{index}', category='sports')
    first = call('GET', '/lobby', user='alice').json
    second = call('GET', '/lobby?page=2', user='alice').json
    assert first['total'] == second['total'] == 23
    assert len(first['groups']) == 20 and len(second['groups']) == 3
    assert len({g['id'] for g in first['groups'] + second['groups']}) == 23


@pytest.mark.parametrize('policy', ['open', 'request'])
def test_concurrent_joins_keep_capacity_and_unique_pending(api, policy):
    gid = create(api, join_policy=policy, max_members=2)
    def join(name):
        try:
            return db.join_group(gid, name)['my_status']
        except db.GroupError as exc:
            return exc.status
    names = ['alice', 'bob'] if policy == 'open' else ['alice', 'alice']
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(join, names))
    assert results.count(409) == 1
    with db.Session() as s:
        assert s.query(db.GroupMember).filter_by(group_id=gid).count() == (2 if policy == 'open' else 1)
        assert s.query(db.GroupJoinRequest).filter_by(group_id=gid, status='pending').count() == (1 if policy == 'request' else 0)


def test_legacy_migration_keeps_privacy_and_new_sql_defaults(monkeypatch, tmp_path):
    engine = create_engine(f'sqlite:///{tmp_path / "legacy.db"}')
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    monkeypatch.setattr(moderation_db, 'engine', engine)
    monkeypatch.setattr(moderation_db, 'Session', sessionmaker(bind=engine))
    moderation_db.init_moderation_db()
    with engine.begin() as conn:
        conn.execute(text('CREATE TABLE groups (id VARCHAR(36) PRIMARY KEY, name VARCHAR(50), owner VARCHAR(100), created_at DATETIME)'))
        conn.execute(text('CREATE TABLE group_messages (id VARCHAR(36) PRIMARY KEY, group_id VARCHAR(36), sender VARCHAR(100), content TEXT, created_at DATETIME)'))
        conn.execute(text("INSERT INTO groups VALUES ('legacy', 'Old', 'owner', CURRENT_TIMESTAMP)"))
        conn.execute(text("INSERT INTO group_messages VALUES ('m', 'legacy', 'owner', 'hello', CURRENT_TIMESTAMP)"))
        conn.execute(text('CREATE TABLE group_members (id VARCHAR(36) PRIMARY KEY, group_id VARCHAR(36), username VARCHAR(100), role VARCHAR(20), joined_at DATETIME)'))
        conn.execute(text("INSERT INTO group_members VALUES ('gm', 'legacy', 'alice', 'member', '2020-01-01 00:00:00.000000')"))
    db.Base.metadata.create_all(engine)
    db._migrate_group_columns()
    assert db.get_group('legacy')['visibility'] == 'private'
    assert db.get_group('legacy')['join_policy'] == 'invite'
    assert db.get_group_messages('legacy')[0]['kind'] == 'text'
    # What was said before unread counts existed is not news.
    assert db.get_group_unread_counts('alice', exclude_for('alice')) == {}
    db._migrate_group_columns()
    db.post_group_message('legacy', 'alice', 'mine')
    with db.Session() as s:
        s.add(db.GroupMember(group_id='legacy', username='owner'))
        s.commit()
    db.post_group_message('legacy', 'owner', 'new')
    assert db.get_group_unread_counts('alice', exclude_for('alice')) == {'legacy': 1}
    new = db.create_group('New', 'owner')
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO groups (id,name,owner,created_at) VALUES ('raw','Raw','owner',CURRENT_TIMESTAMP)"))
    db._migrate_group_columns()
    for gid in (new['id'], 'raw'):
        assert db.get_group(gid)['visibility'] == 'public'
        assert db.get_group(gid)['join_policy'] == 'request'
    assert db.get_group('legacy')['visibility'] == 'private'
    engine.dispose()


def test_curated_slugs_only_pass_validation():
    assert db.validate_group_category('sports') == 'sports'
    assert db.validate_group_category('SPORTS') == 'sports'
    assert db.validate_group_category('  other  ') == 'other'
    for bad in ('Chess: beginners', 'Birdwatching', '运动健身', 'sports2'):
        with pytest.raises(db.GroupError):
            db.validate_group_category(bad)


def test_migration_rewrites_legacy_categories_to_other(monkeypatch, tmp_path):
    engine = create_engine(f'sqlite:///{tmp_path / "legacy.db"}')
    for model in (db.Group, db.GroupMember, db.GroupMessage, db.GroupJoinRequest, db.MessageReaction):
        model.__table__.create(engine)
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    monkeypatch.setattr(moderation_db, 'engine', engine)
    monkeypatch.setattr(moderation_db, 'Session', sessionmaker(bind=engine))
    moderation_db.init_moderation_db()
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO groups (id, name, owner, created_at, category, visibility, join_policy) "
                          "VALUES ('g1', 'A', 'u', CURRENT_TIMESTAMP, 'Bird watching', 'public', 'open'),"
                          "       ('g2', 'B', 'u', CURRENT_TIMESTAMP, 'sports', 'public', 'open'),"
                          "       ('g3', 'C', 'u', CURRENT_TIMESTAMP, NULL, 'public', 'open'),"
                          "       ('g4', 'D', 'u', CURRENT_TIMESTAMP, 'SPORTS', 'public', 'open')"))
    db._migrate_group_categories()
    with db.Session() as s:
        rows = {r.id: r.category for r in s.query(db.Group).all()}
    assert rows == {'g1': 'other', 'g2': 'sports', 'g3': 'other', 'g4': 'sports'}
    db._migrate_group_categories()
    with db.Session() as s:
        rows2 = {r.id: r.category for r in s.query(db.Group).all()}
    assert rows2 == rows
    engine.dispose()


@pytest.mark.parametrize('user', ['owner', 'alice'])
def test_group_detail_hides_internal_cover_key(api, user):
    call, _ = api
    gid = create(api, visibility='private')
    db.add_group_member(gid, 'alice', owner='owner')
    db.set_group_cover(gid, 'owner', 'groups/internal.png', 'https://cdn/cover.png')
    response = call('GET', f'/{gid}', user=user)
    assert response.status_code == 200
    group = response.json['group']
    assert 'cover_key' not in group
    assert group['cover_url'] == 'https://cdn/cover.png'
    assert group['member_count'] == 2
    assert {m['username'] for m in group['members']} == {'owner', 'alice'}


@pytest.mark.parametrize('body', ['', '{}', '{"message":"Hello"}'])
def test_join_accepts_optional_json_without_content_type(api, body):
    call, _ = api
    gid = create(api)
    response = call('POST', f'/{gid}/join', user='alice', data=body)
    assert response.status_code == 201
    assert response.json['my_status'] == 'pending'
    assert response.json['request']['message'] == ('Hello' if 'Hello' in body else '')


@pytest.mark.parametrize('body', ['[]', '[1]', 'false', '0', '""', '"text"'])
def test_join_rejects_non_object_json(api, body):
    call, _ = api
    gid = create(api)
    response = call('POST', f'/{gid}/join', user='alice', data=body)
    assert response.status_code == 400
    assert response.json['error'] == 'JSON object required'
    assert db.get_group_requests(gid, 'owner') == []


def test_pending_request_unique_index_allows_history_and_is_idempotent(api):
    gid = create(api)
    db.join_group(gid, 'alice')
    db._migrate_group_columns()
    with pytest.raises(IntegrityError):
        with db.Session.begin() as s:
            s.add(db.GroupJoinRequest(group_id=gid, username='alice', status='pending'))
    with db.Session.begin() as s:
        for status in ('accepted', 'declined', 'cancelled', 'declined'):
            s.add(db.GroupJoinRequest(group_id=gid, username='alice', status=status))
        s.add(db.GroupJoinRequest(group_id=gid, username='bob', status='pending'))
    db.withdraw_group_request(gid, 'alice')
    assert db.join_group(gid, 'alice')['my_status'] == 'pending'
    with db.Session() as s:
        assert s.query(db.GroupJoinRequest).filter_by(group_id=gid, username='alice', status='pending').count() == 1
