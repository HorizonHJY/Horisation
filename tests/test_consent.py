"""Terms and the AI notice: what signing up records, what an older account
is asked, and which routes wait for the AI agreement."""
from datetime import datetime, timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from Backend.Controller import (auth_controller, bazi_compat_controller, bazi_controller,
                                market_controller, market_db, tarot_controller)
from Backend.Controller.user_manager import user_manager

PW = 'Str0ngPassword'
INVITE = 'WELCOME'

# Every route that sends what the member typed or uploaded to the AI provider.
AI_ROUTES = [
    '/api/tarot/reading',
    '/api/tarot/daily/ask',
    '/api/tarot/readings/r1/ask',
    '/api/bazi/reading',
    '/api/bazi/readings/r1/ask',
    '/api/bazi/compat/reading',
    '/api/bazi/compat/readings/r1/ask',
    '/api/market/autofill',
]


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    market_db.Base.metadata.create_all(engine)
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    now = datetime.utcnow()
    market_db.create_invite_code(INVITE, now - timedelta(days=1), now + timedelta(days=1), 'horizon')
    auth_controller._rate_hits.clear()
    market_db.db_create_user('older', user_manager.hash_password(PW), 'user')
    yield engine
    engine.dispose()


@pytest.fixture
def client(db):
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(auth_controller.auth_bp)
    return app.test_client()


def _signup(client, **extra):
    return client.post('/api/auth/signup', json={
        'username': 'newcomer', 'password': PW, 'invite_code': INVITE, **extra})


def _login(client, username='older'):
    return client.post('/api/auth/login', json={'username': username, 'password': PW})


def _column(db, username, column):
    with db.connect() as conn:
        return conn.execute(text(f'SELECT {column} FROM user WHERE username = :u'),
                            {'u': username}).scalar()


# ── signing up ───────────────────────────────────────────────────────────

@pytest.mark.parametrize('value', [None, False, 'true', 1, 'yes'])
def test_signup_without_the_box_is_refused(client, value):
    extra = {} if value is None else {'accepted_terms': value}
    r = _signup(client, **extra)
    assert r.status_code == 400 and r.get_json()['code'] == 'TERMS_REQUIRED'
    assert market_db.db_get_user('newcomer') is None


def test_signup_records_the_agreement(client, db):
    r = _signup(client, accepted_terms=True)
    assert r.status_code == 200
    user = r.get_json()['user']
    assert user['needs_terms'] is False and user['ai_consent'] is False
    assert _column(db, 'newcomer', 'terms_accepted_at') is not None
    assert _column(db, 'newcomer', 'ai_consent_at') is None


# ── an account from before the Terms ─────────────────────────────────────

def test_an_older_account_is_asked_once(client, db):
    assert _login(client).get_json()['user']['needs_terms'] is True
    assert client.get('/api/auth/check-session').get_json()['user']['needs_terms'] is True

    r = client.put('/api/auth/accept-terms')
    assert r.status_code == 200 and r.get_json()['user']['needs_terms'] is False
    first = _column(db, 'older', 'terms_accepted_at')
    assert first is not None

    # Agreeing again keeps the first date.
    assert client.put('/api/auth/accept-terms').status_code == 200
    assert _column(db, 'older', 'terms_accepted_at') == first
    assert client.get('/api/auth/check-session').get_json()['user']['needs_terms'] is False
    assert _login(client).get_json()['user']['needs_terms'] is False


def test_an_account_made_by_an_admin_is_asked_too(client, db):
    ok, code, _ = user_manager.create_user_coded('made_by_admin', PW, 'user')
    assert ok, code
    assert _login(client, 'made_by_admin').get_json()['user']['needs_terms'] is True


@pytest.mark.parametrize('path', ['/api/auth/accept-terms', '/api/auth/ai-consent'])
def test_agreeing_needs_a_session(client, path):
    r = client.put(path)
    assert r.status_code == 401 and r.get_json()['code'] == 'LOGIN_REQUIRED'


def test_the_two_agreements_are_separate(client, db):
    _login(client)
    client.put('/api/auth/ai-consent')
    user = client.get('/api/auth/check-session').get_json()['user']
    assert user['ai_consent'] is True and user['needs_terms'] is True


def test_nobody_else_sees_the_agreements(client, db):
    _login(client)
    public = user_manager._public_user_dict(market_db.db_get_user('older'))
    assert not {'needs_terms', 'ai_consent', 'terms_accepted'} & set(public)


# ── the AI routes ────────────────────────────────────────────────────────

@pytest.fixture
def ai_client(db):
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(auth_controller.auth_bp)
    app.register_blueprint(tarot_controller.tarot_bp)
    app.register_blueprint(bazi_controller.bazi_bp)
    app.register_blueprint(bazi_compat_controller.bazi_compat_bp)
    app.register_blueprint(market_controller.market_bp)
    return app.test_client()


@pytest.mark.parametrize('path', AI_ROUTES)
def test_ai_routes_need_a_session_first(ai_client, path):
    assert ai_client.post(path, json={}).status_code == 401


@pytest.mark.parametrize('path', AI_ROUTES)
def test_ai_routes_wait_for_the_agreement(ai_client, path, monkeypatch):
    calls = []
    from Backend.Service.ai import ai
    monkeypatch.setattr(ai, 'run', lambda **kw: calls.append(kw))
    _login(ai_client)

    r = ai_client.post(path, json={})
    assert r.status_code == 428, r.get_json()
    assert r.get_json()['code'] == 'AI_CONSENT_REQUIRED'

    assert ai_client.put('/api/auth/ai-consent').status_code == 200
    # An empty body is still wrong, but now for its own reason.
    after = ai_client.post(path, json={})
    assert after.status_code != 428, after.get_json()
    assert calls == []


def test_every_ai_call_site_is_behind_the_agreement():
    """A route that starts a model call with the member's own input must
    carry the decorator. The daily card sends only the card it drew."""
    import ast
    import os

    exempt = {'daily'}
    found = set()
    folder = os.path.dirname(tarot_controller.__file__)
    for module in sorted(f for f in os.listdir(folder) if f.endswith('_controller.py')):
        with open(os.path.join(folder, module), encoding='utf8') as f:
            tree = ast.parse(f.read())
        runners = set()      # helpers that call ai.run in the background
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]

        def calls_ai(fn, names):
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    f = node.func
                    if isinstance(f, ast.Attribute) and f.attr == 'run' and getattr(f.value, 'id', '') == 'ai':
                        return True
                if isinstance(node, ast.Name) and node.id in names:
                    return True
            return False

        for fn in functions:
            if not fn.decorator_list and calls_ai(fn, set()):
                runners.add(fn.name)
        for fn in functions:
            decorators = [ast.unparse(d) for d in fn.decorator_list]
            if not any('.route(' in d for d in decorators):
                continue
            if calls_ai(fn, runners) and fn.name not in exempt:
                found.add((module, fn.name))
                assert 'ai_consent_required' in decorators, f'{module}: {fn.name}'
    assert len(found) == len(AI_ROUTES), sorted(found)
