"""The daily card follow-up: login, 3-per-day limit, day scoping, answer path.

Run:  python -m pytest tests/test_tarot_daily_ask.py -q
The model is faked and the background task runs inline; the database is a
temp SQLite file; the session check is faked.
"""

import os
import sys
from types import SimpleNamespace

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, tarot_controller, tarot_db   # noqa: E402
from Backend.Service.ai import service as ai_service                         # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')
    monkeypatch.setattr(tarot_db, 'engine', engine)
    monkeypatch.setattr(tarot_db, 'Session', sessionmaker(bind=engine))
    tarot_db.init_tarot_db()

    users = {'tok-a': {'username': 'a', 'role': 'user'},
             'tok-b': {'username': 'b', 'role': 'user'}}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    # Background tasks run inline so poll endpoints return immediately.
    monkeypatch.setattr(tarot_controller.socketio, 'start_background_task',
                        lambda fn, *a, **kw: fn(*a, **kw))

    # A fake model that always answers; what it returns is irrelevant to the
    # auth/limit/scoping tests but needed so _run_daily_followup finishes.
    def fake_run(*, feature, user, role, quota_key, payload):
        return SimpleNamespace(
            ok=True,
            text='一句回答。',
            data={'answer': '一句具体的回答。'},
            error=None, error_kind=None,
            usage=SimpleNamespace(model='fake'),
            quota=None,
            prompt_version='tarot-daily-ask-v1',
        )
    monkeypatch.setattr(tarot_controller.ai, 'run', fake_run)

    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(tarot_controller.tarot_bp)
    c = app.test_client()
    with c.session_transaction() as s:
        s['session_token'] = 'tok-a'
    return c


def _seed_daily(username='a', day=None):
    """Put a daily row in place so /daily/ask has something to attach to."""
    day = day or ai_service.today_key()
    tarot_db.set_daily(username, day,
                       card_id='fool', card_name='The Fool',
                       upright=True, text_='新的开始。放胆走。', source='fallback')
    return day


# ── Auth ────────────────────────────────────────────────────────────

def test_ask_requires_login(client):
    with client.session_transaction() as s:
        s.pop('session_token', None)
    r = client.post('/api/tarot/daily/ask', json={'question': '今天工作顺利吗？'})
    assert r.status_code == 401


def test_list_requires_login(client):
    with client.session_transaction() as s:
        s.pop('session_token', None)
    r = client.get('/api/tarot/daily/followups')
    assert r.status_code == 401


def test_poll_requires_login(client):
    with client.session_transaction() as s:
        s.pop('session_token', None)
    r = client.get('/api/tarot/daily/followups/zzz')
    assert r.status_code == 401


# ── Needs a daily card ─────────────────────────────────────────────

def test_ask_without_a_daily_card_is_refused(client):
    r = client.post('/api/tarot/daily/ask', json={'question': '今天该主动吗？'})
    assert r.status_code == 409
    assert r.get_json()['error_kind'] == 'no_daily'


# ── Happy path: answer lands and shows up ──────────────────────────

def test_a_question_is_asked_answered_and_listed(client):
    _seed_daily()
    r = client.post('/api/tarot/daily/ask', json={'question': '今天该主动还是等？'})
    assert r.status_code == 200
    body = r.get_json()
    assert body['ok'] and body['followup']['question'] == '今天该主动还是等？'
    fid = body['followup']['id']

    # Fake model ran inline, so the poll already shows the answer.
    p = client.get(f'/api/tarot/daily/followups/{fid}')
    assert p.status_code == 200 and p.get_json()['followup']['state'] == 'done'

    lst = client.get('/api/tarot/daily/followups').get_json()
    assert len(lst['followups']) == 1
    assert lst['followups'][0]['id'] == fid
    assert lst['quota']['remaining'] == 2


# ── 3-per-day limit ────────────────────────────────────────────────

def test_four_asks_in_one_day_return_429_with_a_clear_code(client):
    _seed_daily()
    for i in range(3):
        r = client.post('/api/tarot/daily/ask', json={'question': f'问题{i}'})
        assert r.status_code == 200
    r = client.post('/api/tarot/daily/ask', json={'question': '第四条'})
    assert r.status_code == 429
    body = r.get_json()
    assert body['error_kind'] == 'daily_followup_limit'
    assert body['quota'] == {'used': 3, 'limit': 3, 'remaining': 0,
                             'reset_at': ai_service.today_key()}


# ── Day scoping and no cross-user access ───────────────────────────

def test_list_scoped_to_today_by_default(client):
    today = _seed_daily()
    # A follow-up on a different day must not spill into today's list.
    tarot_db.ask_daily('a', '2000-01-01', '去年的问题')
    client.post('/api/tarot/daily/ask', json={'question': '今天的问题'})
    today_list = client.get('/api/tarot/daily/followups').get_json()
    assert [f['question'] for f in today_list['followups']] == ['今天的问题']
    old = client.get('/api/tarot/daily/followups?day=2000-01-01').get_json()
    assert [f['question'] for f in old['followups']] == ['去年的问题']
    assert today_list['day'] == today


def test_bad_day_falls_back_to_today(client):
    _seed_daily()
    r = client.get('/api/tarot/daily/followups?day=not-a-date').get_json()
    assert r['day'] == ai_service.today_key()


def test_one_users_question_is_not_visible_to_another(client):
    _seed_daily('a')
    _seed_daily('b')
    r = client.post('/api/tarot/daily/ask', json={'question': "a's question"})
    fid = r.get_json()['followup']['id']

    with client.session_transaction() as s:
        s['session_token'] = 'tok-b'

    # b sees nothing of a's.
    assert client.get(f'/api/tarot/daily/followups/{fid}').status_code == 404
    lst = client.get('/api/tarot/daily/followups').get_json()
    assert lst['followups'] == []
    # And b's own limit is untouched by a's three.
    assert lst['quota']['remaining'] == 3


# ── Input validation ────────────────────────────────────────────────

def test_blank_or_overlong_question_is_refused(client):
    _seed_daily()
    assert client.post('/api/tarot/daily/ask', json={'question': '   '}).status_code == 400
    too_long = 'x' * 1000
    assert client.post('/api/tarot/daily/ask', json={'question': too_long}).status_code == 400


# ── Scope screen keeps the question off the model ──────────────────

def test_an_out_of_scope_question_never_reaches_the_model(client, monkeypatch):
    _seed_daily()
    def boom(**kw):
        raise AssertionError('the model must not be called')
    monkeypatch.setattr(tarot_controller.ai, 'run', boom)
    # 'help me write code' is in the scope block list (see prompts/scope.md).
    r = client.post('/api/tarot/daily/ask', json={'question': '帮我写代码'})
    assert r.status_code == 200
    # It still counts as one of today's three.
    assert r.get_json()['quota']['remaining'] == 2
