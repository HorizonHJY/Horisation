"""Friend discovery uses a synthetic in-memory graph, never the app database."""
import ast
from functools import wraps
from pathlib import Path

import pytest
from flask import Blueprint, Flask, jsonify, request, session
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_db as db


@pytest.fixture
def graph(monkeypatch):
    engine = create_engine('sqlite:///:memory:')
    for model in (db.User, db.Friendship, db.FriendRequest):
        model.__table__.create(engine)
    sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(db, 'Session', sessions)
    def user(name, active=True):
        with sessions() as s:
            s.add(db.User(username=name, password='test', is_active=active))
            s.commit()
    def edge(a, b):
        with sessions() as s:
            a, b = sorted([a, b])
            s.add(db.Friendship(user_a=a, user_b=b))
            s.commit()
    def pending(a, b, status='pending'):
        with sessions() as s:
            s.add(db.FriendRequest(from_user=a, to_user=b, status=status))
            s.commit()
    yield user, edge, pending
    engine.dispose()


def test_mutual_counts_exclusions_order_and_public_fields(graph):
    user, edge, pending = graph
    for name in ['me', 'a', 'z', 'best', 'next', 'incoming', 'outgoing', 'unrelated']:
        user(name)
    user('inactive', False)
    edge('me', 'a'); edge('me', 'z')
    for name in ['best', 'next', 'incoming', 'outgoing', 'inactive', 'deleted']:
        edge('a', name)
    edge('z', 'best')
    edge('a', 'best')  # legacy duplicate must not inflate mutual count
    edge('a', 'z')     # a direct friend must never become a recommendation
    pending('me', 'outgoing'); pending('incoming', 'me')
    pending('me', 'next', 'rejected')  # a rejected request can be retried
    result = db.get_friend_suggestions('me')
    assert [(r['username'], r['mutual_count']) for r in result] == [('best', 2), ('next', 1)]
    assert set(result[0]) == {'username', 'display_name', 'avatar_url', 'mutual_count'}
    assert db.get_friend_suggestions('unrelated') == []


def test_limit_and_stable_ties(graph):
    user, edge, _ = graph
    user('me'); user('mutual'); edge('me', 'mutual')
    for n in range(15):
        name = f'candidate{n:02}'
        user(name); edge('mutual', name)
    assert [r['username'] for r in db.get_friend_suggestions('me', 100)] == [f'candidate{n:02}' for n in range(10)]
    assert len(db.get_friend_suggestions('me', 3)) == 3


def test_route_requires_session_and_ignores_viewer_parameter(monkeypatch):
    # Load the real decorator and endpoint without importing controllers whose
    # module-level UserManager bootstraps default users in the on-disk DB.
    class Manager:
        def validate_session(self, token):
            return {'username': 'viewer'} if token == 'valid' else None
    calls = []
    monkeypatch.setattr(db, 'get_friend_suggestions', lambda viewer: calls.append(viewer) or [])
    scope = dict(wraps=wraps, session=session, request=request, jsonify=jsonify,
                 user_manager=Manager(), market_db=db,
                 friends_bp=Blueprint('test_friends', __name__, url_prefix='/api/friends'))
    root = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
    for filename, name in [('auth_controller.py', 'login_required'), ('friends_controller.py', 'get_suggestions')]:
        tree = ast.parse((root / filename).read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)
    app = Flask(__name__)
    app.secret_key = 'test-only'
    app.register_blueprint(scope['friends_bp'])
    client = app.test_client()
    assert client.get('/api/friends/suggestions').status_code == 401
    with client.session_transaction() as s:
        s['session_token'] = 'invalid'
    assert client.get('/api/friends/suggestions').status_code == 401
    assert not calls
    with client.session_transaction() as s:
        s['session_token'] = 'valid'
    response = client.get('/api/friends/suggestions?username=someone-else&limit=999')
    assert response.status_code == 200
    assert response.get_json() == {'ok': True, 'suggestions': []}
    assert calls == ['viewer']


def test_user_search_takes_wildcards_literally(graph):
    user, _, _ = graph
    user('amy_lee'); user('amyxlee')
    names = lambda q: [u['username'] for u in db.db_search_users(q)]
    assert names('MY_L') == ['amy_lee']
    assert names('%') == []
    assert sorted(names('lee')) == ['amy_lee', 'amyxlee']
