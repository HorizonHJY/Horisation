"""The site's holiday theme: everyone reads it with check-session, only Horizon sets it."""
import os
import sys

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import market_db

SESSION, THEME = '/api/auth/check-session', '/api/auth/site-theme'


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/theme.db')
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    market_db.Base.metadata.create_all(engine)
    # Imported after the database exists: its user manager reads it on import.
    from Backend.Controller import auth_controller
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda token: {'username': token, 'role': token})
    app = Flask(__name__)
    app.config.update(TESTING=True, SECRET_KEY='test')
    app.register_blueprint(auth_controller.auth_bp)

    def as_role(role=None):
        c = app.test_client()
        if role:
            with c.session_transaction() as session:
                session['session_token'] = role
        return c

    yield as_role
    engine.dispose()


def test_auto_until_horizon_switches_then_everyone_reads_it(client):
    assert client().get(SESSION).get_json()['site_theme'] == 'auto'
    for theme in ('springFestival', 'none', 'christmas'):
        response = client('horizon').put(THEME, json={'theme': theme})
        assert (response.status_code, response.get_json()) == (200, {'ok': True, 'site_theme': theme})
        for role in (None, 'user', 'horizon'):
            assert client(role).get(SESSION).get_json()['site_theme'] == theme


def test_an_unreadable_setting_is_auto_and_keeps_people_signed_in(client):
    market_db.SiteSetting.__table__.drop(market_db.engine)
    response = client('user').get(SESSION)
    body = response.get_json()
    assert (response.status_code, body['logged_in'], body['site_theme']) == (200, True, 'auto')


@pytest.mark.parametrize('role,status', [(None, 401), ('user', 403), ('vip', 403), ('admin', 403), ('horizonadmin', 403)])
def test_nobody_else_may_switch(client, role, status):
    assert client(role).put(THEME, json={'theme': 'none'}).status_code == status
    assert client().get(SESSION).get_json()['site_theme'] == 'auto'


@pytest.mark.parametrize('body', [None, [], {}, {'theme': None}, {'theme': ''}, {'theme': 1},
                                  {'theme': '<b>'}, {'theme': 'none\n'}, {'theme': 'x' * 51}])
def test_a_bad_value_is_refused(client, body):
    response = client('horizon').put(THEME, json=body)
    assert (response.status_code, response.get_json()['code']) == (400, 'INVALID_FIELDS')
    assert client().get(SESSION).get_json()['site_theme'] == 'auto'
