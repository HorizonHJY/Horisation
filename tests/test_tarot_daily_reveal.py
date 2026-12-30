"""Today's card face up on every device: the reveal is stored on the server.

Run:  python -m pytest tests/test_tarot_daily_reveal.py -q
"""

import os
import sys

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, tarot_controller, tarot_db   # noqa: E402
from Backend.Service.ai import service as ai_service                         # noqa: E402


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')
    monkeypatch.setattr(tarot_db, 'engine', engine)
    monkeypatch.setattr(tarot_db, 'Session', sessionmaker(bind=engine))
    tarot_db.init_tarot_db()

    users = {'tok-a': {'username': 'a', 'role': 'user'},
             'tok-b': {'username': 'b', 'role': 'user'}}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    monkeypatch.setattr(tarot_controller.xp_db, 'award_daily_sign', lambda *a, **kw: None)
    monkeypatch.setattr(tarot_controller.xp_db, 'streak_info',
                        lambda *a: {'streak_days': 1, 'today_drawn': True})
    emitted = []
    monkeypatch.setattr(tarot_controller.socketio, 'emit',
                        lambda event, data, room=None: emitted.append((event, data, room)))

    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(tarot_controller.tarot_bp)

    def client(token='tok-a'):
        c = app.test_client()
        with c.session_transaction() as s:
            s['session_token'] = token
        return c
    return client, emitted


def _seed(username='a'):
    day = ai_service.today_key()
    tarot_db.set_daily(username, day, card_id='fool', card_name='The Fool',
                       upright=True, text_='新的开始。', source='fallback')
    return day


def test_requires_login(ctx):
    client, _ = ctx
    c = client()
    with c.session_transaction() as s:
        s.pop('session_token', None)
    assert c.post('/api/tarot/daily/reveal').status_code == 401


def test_not_drawn_is_404(ctx):
    client, emitted = ctx
    r = client().post('/api/tarot/daily/reveal')
    assert r.status_code == 404
    assert r.get_json()['code'] == 'DAILY_NOT_DRAWN'
    assert emitted == []


def test_reveal_shows_on_another_device(ctx):
    client, emitted = ctx
    day = _seed()
    phone, laptop = client(), client()

    assert laptop.get('/api/tarot/daily').get_json()['daily']['revealed'] is False

    r = phone.post('/api/tarot/daily/reveal')
    assert r.status_code == 200
    assert r.get_json()['daily']['revealed'] is True

    assert laptop.get('/api/tarot/daily').get_json()['daily']['revealed'] is True
    assert emitted == [('tarot_daily_revealed', {'day': day}, 'user_a')]


def test_reveal_is_idempotent_and_keeps_first_time(ctx):
    client, _ = ctx
    day = _seed()
    client().post('/api/tarot/daily/reveal')
    first = tarot_db.get_daily('a', day).revealed_at
    assert first is not None
    assert client().post('/api/tarot/daily/reveal').status_code == 200
    assert tarot_db.get_daily('a', day).revealed_at == first


def test_reveal_is_per_person(ctx):
    client, _ = ctx
    _seed('a')
    _seed('b')
    client('tok-a').post('/api/tarot/daily/reveal')
    assert client('tok-b').get('/api/tarot/daily').get_json()['daily']['revealed'] is False


def test_migration_adds_column_to_old_table(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/old.db')
    with engine.begin() as c:
        c.exec_driver_sql(
            'CREATE TABLE tarot_daily (id INTEGER PRIMARY KEY, username VARCHAR(64) NOT NULL, '
            'day VARCHAR(10) NOT NULL, card_id VARCHAR(8) NOT NULL, card_name VARCHAR(64) NOT NULL, '
            'upright BOOLEAN NOT NULL, text TEXT NOT NULL, source VARCHAR(16) NOT NULL, created_at DATETIME)')
    monkeypatch.setattr(tarot_db, 'engine', engine)
    monkeypatch.setattr(tarot_db, 'Session', sessionmaker(bind=engine))
    tarot_db.init_tarot_db()
    with engine.begin() as c:
        cols = {row[1] for row in c.exec_driver_sql('PRAGMA table_info(tarot_daily)')}
    assert 'revealed_at' in cols
