"""Board anonymity is a serialization boundary, including nested/moderation payloads.

AST-lifted routes and isolated SQLite mirror test_feedback_badges; no app bootstrap.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import wraps
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from flask import Blueprint, Flask, jsonify, request, session
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db, mbti_db, moderation_db
from Backend.Service.content_filter import check as content_blocked
from Backend.Service.stickers import clip, to_words
from Backend.Service.visibility import exclude_for
from Backend.Service.zodiac import zodiac_for
from tests.test_meetup_lifecycle import _lift

AUTHOR = 'secret_author_handle'
DISPLAY = 'Secret Author Display'


@pytest.fixture
def board(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/board.db', connect_args={'check_same_thread': False})
    sessions = sessionmaker(bind=engine)
    for module in (market_db, mbti_db, moderation_db):
        module.Base.metadata.create_all(engine)
        monkeypatch.setattr(module, 'Session', sessions)
    users = {
        AUTHOR: {'username': AUTHOR, 'display_name': DISPLAY, 'avatar_url': '/private-avatar.png',
                 'birthday': '1995-08-01', 'zodiac_visible': True},
        'reader': {'username': 'reader', 'display_name': 'Reader'},
        'admin': {'username': 'admin', 'display_name': 'Moderator',
                  'role_info': {'permissions': ['admin']}},
    }
    manager = SimpleNamespace(_load_users=lambda: users, validate_session=users.get,
                              check_permission=lambda username, _: username == 'admin')
    scope = dict(__name__='Backend.Controller.board_anonymous_test_routes',
                 wraps=wraps, session=session, request=request, jsonify=jsonify,
                 market_db=market_db, mbti_db=mbti_db, zodiac_for=zodiac_for,
                 exclude_for=exclude_for, content_blocked=content_blocked,
                 clip=clip, to_words=to_words,
                 user_manager=manager, COLOR_MIN_LEVEL=2,
                 xp_db=SimpleNamespace(get_xp=lambda user: 100, level_for=lambda xp: {'level': 2}),
                 feedback_bp=Blueprint('board_test', __name__, url_prefix='/api/feedback'),
                 moderation_bp=Blueprint('reports_test', __name__, url_prefix='/api/moderation'),
                 datetime=datetime, timedelta=timedelta, IntegrityError=IntegrityError,
                 db=moderation_db, _TARGETS={'message': (market_db.Message, 'username', 'content')})
    _lift('auth_controller.py', ['login_required', 'login_optional', 'admin_required'], scope)
    _lift('feedback_controller.py', ['_build_author_map', '_enrich', 'get_messages',
                                    'get_replies', 'post_message', 'delete_message'], scope)
    _lift('moderation_controller.py', ['_error', '_target', '_scrub_report', 'create_report',
                                      'list_reports', '_delete_content', 'resolve_report'], scope)
    app = Flask(__name__)
    app.secret_key = 'board-test-only'
    app.config['TESTING'] = True
    app.register_blueprint(scope['feedback_bp'])
    app.register_blueprint(scope['moderation_bp'])
    client = app.test_client()

    def call(method, path='/api/feedback/messages', user=AUTHOR, **kwargs):
        with client.session_transaction() as state:
            state.clear()
            if user:
                state['session_token'] = user
        return client.open(path, method=method, **kwargs)
    call.sessions, call.scope, call.users = sessions, scope, users
    yield call
    engine.dispose()


def post(board, **kwargs):
    return board('POST', json={'content': 'Hello anonymously', 'anonymous': True, **kwargs})


def scrubbed(row, mine=False):
    assert row['is_anonymous'] is True
    assert row['is_mine'] is mine
    assert row['username'] is None and row['display_name'] == ''
    assert row['color_key'] == 'default'
    assert all(row[field] is None for field in ('avatar_url', 'mbti_type', 'mbti_label', 'zodiac'))


def private(response):
    assert AUTHOR not in response.get_data(as_text=True)
    assert DISPLAY not in response.get_data(as_text=True)
    assert '/private-avatar.png' not in response.get_data(as_text=True)


def test_post_scrubs_even_level_two_color_and_stores_owner(board):
    mbti_db.record(AUTHOR, 'INTJ', {}, 'short', visibility='public')
    with patch.object(mbti_db, 'latest_visible', side_effect=AssertionError('anonymous badge lookup')):
        response = post(board, color_key='plum')
    assert response.status_code == 201 and response.json['anon_left'] == 2
    scrubbed(response.json['message'], True)
    private(response)
    with board.sessions() as db:
        row = db.get(market_db.Message, response.json['message']['id'])
        assert row.username == AUTHOR and row.display_name == DISPLAY
        assert row.is_anonymous and row.color_key == 'default'


@pytest.mark.parametrize('viewer', ['reader', None, AUTHOR, 'admin'])
def test_get_scrubs_for_member_guest_author_and_admin(board, viewer):
    post(board)
    response = board('GET', user=viewer)
    assert response.status_code == 200
    scrubbed(response.json['messages'][0], viewer == AUTHOR)
    assert response.json['anon_left'] == (None if viewer is None else 2 if viewer == AUTHOR else 3)
    private(response)


def test_nested_reply_to_and_top_replies_share_privacy_boundary(board):
    parent = board('POST', user='reader', json={'content': 'Named parent'}).json['message']
    anon = post(board, reply_to_id=parent['id']).json['message']
    board('POST', user='reader', json={'content': 'Reply to anonymous', 'reply_to_id': anon['id']})
    for user in ('reader', None, AUTHOR):
        response = board('GET', user=user)
        private(response)
        replies = response.json['messages'][0]['top_replies']
        scrubbed(replies[0], user == AUTHOR)
        scrubbed(replies[1]['reply_to'], user == AUTHOR)
        response = board('GET', f"/api/feedback/messages/{parent['id']}/replies", user=user)
        private(response)
        scrubbed(response.json['replies'][0], user == AUTHOR)
        scrubbed(response.json['replies'][1]['reply_to'], user == AUTHOR)


def test_reply_to_anonymous_top_level_is_allowed(board):
    parent = post(board).json['message']
    response = board('POST', user='reader', json={'content': 'Named reply', 'reply_to_id': parent['id']})
    assert response.status_code == 201
    response = board('GET', user='reader')
    private(response)
    scrubbed(response.json['messages'][0])
    assert response.json['messages'][0]['top_replies'][0]['display_name'] == 'Reader'


@pytest.mark.parametrize('viewer,status', [(AUTHOR, 200), ('reader', 404), ('admin', 200)])
def test_delete_uses_stored_owner_and_admin_permission(board, viewer, status):
    message = post(board).json['message']
    response = board('DELETE', f"/api/feedback/messages/{message['id']}", user=viewer)
    assert response.status_code == status
    with board.sessions() as db:
        assert (db.get(market_db.Message, message['id']) is None) == (status == 200)


@pytest.mark.parametrize('reverse', [False, True])
def test_block_excludes_anonymous_posts_replies_and_quote_references(board, reverse):
    parent = board('POST', user='reader', json={'content': 'Parent'}).json['message']
    anon = post(board, reply_to_id=parent['id']).json['message']
    board('POST', user='reader', json={'content': 'Nested', 'reply_to_id': anon['id']})
    post(board)
    moderation_db.block(AUTHOR if reverse else 'reader', 'reader' if reverse else AUTHOR)
    response = board('GET', user='reader')
    assert response.json['total'] == 1
    assert response.json['messages'][0]['reply_count'] == 1
    assert response.json['messages'][0]['top_replies'][0]['reply_to'] is None
    replies = board('GET', f"/api/feedback/messages/{parent['id']}/replies", user='reader').json['replies']
    assert len(replies) == 1 and replies[0]['reply_to'] is None
    response = board('POST', user='reader', json={'content': 'Blocked reply', 'reply_to_id': anon['id']})
    assert response.status_code == 403 and response.json['code'] == 'BLOCKED'


def test_hidden_anonymous_posts_stay_hidden(board):
    parent = post(board).json['message']
    moderation_db.hide('message', parent['id'], 'admin')
    assert board('GET', user='reader').json['messages'] == []
    assert board('GET', f"/api/feedback/messages/{parent['id']}/replies", user='reader').json['replies'] == []


def test_no_level_gate_for_anonymous_posts(board):
    with patch.object(board.scope['xp_db'], 'level_for', return_value={'level': 1}):
        response = post(board, color_key='plum')
    assert response.status_code == 201
    scrubbed(response.json['message'], True)


def test_cap_counts_anonymous_replies_but_not_named_posts_and_is_per_person(board):
    parent = board('POST', json={'content': 'Named', 'anonymous': False}).json['message']
    for index in range(3):
        response = post(board, reply_to_id=parent['id'] if index else None)
        assert response.status_code == 201 and response.json['anon_left'] == 2 - index
    response = post(board)
    assert response.status_code == 429
    assert response.json['code'] == 'ANON_LIMIT_REACHED' and response.json['params'] == {'max': 3}
    assert board('POST', json={'content': 'Still named'}).status_code == 201
    assert board('POST', user='reader', json={'content': 'Different person', 'anonymous': True}).status_code == 201


def test_utc_day_bounds_ignore_previous_day_and_future_day(board):
    message = post(board).json['message']
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    for timestamp, count in [(today - timedelta(microseconds=1), 0), (today, 1),
                             (today + timedelta(days=1), 0)]:
        with board.sessions.begin() as db:
            db.get(market_db.Message, message['id']).created_at = timestamp
        assert market_db.count_anonymous_messages_today(AUTHOR) == count


def test_concurrent_anonymous_posts_cannot_exceed_cap(board):
    def create(_):
        try:
            market_db.post_message(AUTHOR, DISPLAY, 'Concurrent', anonymous=True)
            return True
        except market_db.AnonymousLimitReached:
            return False
    with ThreadPoolExecutor(max_workers=6) as workers:
        assert sum(workers.map(create, range(6))) == 3
    assert market_db.count_anonymous_messages_today(AUTHOR) == 3


@pytest.mark.parametrize('value', ['true', 1, None, {}])
def test_anonymous_requires_boolean(board, value):
    assert post(board, anonymous=value).status_code == 400


def test_guests_length_content_filter_and_named_ownership_unchanged(board):
    assert board('POST', user=None, json={'content': 'Guest', 'anonymous': True}).status_code == 401
    assert post(board, content='x' * 501).status_code == 400
    with patch.dict(board.scope, content_blocked=lambda _: True):
        assert post(board).status_code == 422
    response = board('POST', json={'content': 'Named', 'color_key': 'plum'})
    row = response.json['message']
    assert row['is_mine'] and not row['is_anonymous'] and row['username'] == AUTHOR
    assert row['color_key'] == 'plum'
    assert not board('GET', user='reader').json['messages'][0]['is_mine']


@pytest.mark.parametrize('action', ['ignore', 'hide', 'delete', 'suspend'])
def test_moderation_create_list_resolve_and_deleted_target_scrub_owner(board, action):
    with board.sessions.begin() as db:
        db.add(market_db.User(username=AUTHOR, password='not-used', display_name=DISPLAY))
    message = post(board).json['message']
    response = board('POST', '/api/moderation/reports', user='reader', json={
        'target_type': 'message', 'target_id': message['id'], 'reason': 'spam'})
    assert response.status_code == 201
    private(response)
    report_id = response.json['report']['id']
    assert response.json['report']['target_owner'] == ''
    for response in (board('GET', '/api/moderation/admin/reports', user='admin'),
                     board('PUT', f'/api/moderation/admin/reports/{report_id}', user='admin', json={'action': action}),
                     board('GET', '/api/moderation/admin/reports?status=all', user='admin')):
        assert response.status_code == 200
        private(response)
        rows = response.json.get('reports', [response.json.get('report')])
        assert rows[0]['target_owner'] == rows[0]['target_owner_display_name'] == ''
    with board.sessions() as db:
        assert db.get(moderation_db.Report, report_id).target_owner == AUTHOR
        if action == 'delete':
            assert db.get(market_db.Message, message['id']) is None
        elif action == 'suspend':
            assert db.query(market_db.User).filter_by(username=AUTHOR).one().suspended_until is not None


def test_additive_migration_defaults_old_rows_and_is_idempotent(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/legacy.db')
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    with engine.begin() as db:
        db.execute(text('CREATE TABLE messages (id TEXT PRIMARY KEY, username TEXT, display_name TEXT, content TEXT, created_at DATETIME)'))
        db.execute(text("INSERT INTO messages VALUES ('old', 'author', 'Author', 'Old content', '2026-12-19')"))
        db.execute(text('CREATE TABLE user (id INTEGER PRIMARY KEY)'))
    market_db._migrate_columns()
    market_db._migrate_columns()
    with engine.connect() as db:
        assert db.execute(text('SELECT is_anonymous, content FROM messages')).one() == (0, 'Old content')
    engine.dispose()
