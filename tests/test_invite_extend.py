"""PATCH /api/auth/invite-codes/<id>: move a code's end date.

Run:  python -m pytest tests/test_invite_extend.py -q
The database is a temp SQLite file.
"""

import os
import shutil
import sys
from datetime import datetime, timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, market_db  # noqa: E402
from Backend.Controller.user_manager import user_manager  # noqa: E402

PW = 'Str0ngPassword'
START = datetime(2026, 1, 10)
END = datetime(2026, 2, 9, 23, 59, 59)      # long expired


@pytest.fixture(scope='module')
def blank_db(tmp_path_factory):
    """The full schema and four accounts, made once and copied for every test."""
    path = tmp_path_factory.mktemp('schema') / 'blank.db'
    engine = create_engine(f'sqlite:///{path}')
    market_db.Base.metadata.create_all(engine)
    password = user_manager.hash_password(PW)
    with sessionmaker(bind=engine)() as s:
        for name, role in (('horizon', 'horizon'), ('boss', 'admin'), ('second', 'horizon'), ('pal', 'user')):
            s.add(market_db.User(username=name, password=password, role=role, display_name=name))
        s.commit()
    engine.dispose()
    return path


@pytest.fixture
def client(blank_db, tmp_path, monkeypatch):
    shutil.copy(blank_db, tmp_path / 't.db')
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    auth_controller._rate_hits.clear()
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(auth_controller.auth_bp)
    yield app.test_client()
    engine.dispose()


@pytest.fixture
def code(client):
    return market_db.create_invite_code('OLD', START, END, 'horizon')['id']


def _login(client, username='horizon'):
    r = client.post('/api/auth/login', json={'username': username, 'password': PW})
    assert r.status_code == 200, r.get_json()


def _row(code_id):
    with market_db.Session() as s:
        r = s.get(market_db.InviteCode, code_id)
        return {c.name: getattr(r, c.name) for c in market_db.InviteCode.__table__.columns}


def _day(offset):
    return (datetime.utcnow() + timedelta(days=offset)).strftime('%Y-%m-%d')


def _extend(client, code_id, valid_to):
    return client.patch(f'/api/auth/invite-codes/{code_id}', json={'valid_to': valid_to})


def test_extend_changes_only_the_end_and_counts_through_the_last_second(client, code):
    other = market_db.create_invite_code('OTHER', START, END, 'horizon')['id']
    before, other_before = _row(code), _row(other)
    _login(client)
    r = _extend(client, code, '2030-03-05')
    assert r.status_code == 200
    body = r.get_json()
    assert body['ok'] is True and body['invite_code']['valid_to'] == '2030-03-05'
    assert _row(code) == {**before, 'valid_to': datetime(2030, 3, 5, 23, 59, 59)}
    assert _row(other) == other_before
    listed = client.get('/api/auth/invite-codes').get_json()['codes']
    assert body['invite_code'] in listed


def test_extended_end_matches_a_code_created_with_the_same_date(client, code):
    _login(client)
    made = client.post('/api/auth/invite-codes', json={
        'code': 'NEW', 'valid_from': '2026-01-10', 'valid_to': '2030-03-05'}).get_json()['invite_code']
    _extend(client, code, '2030-03-05')
    assert _row(code)['valid_to'] == _row(made['id'])['valid_to']


def test_an_expired_code_signs_people_up_again(client, code):
    signup = {'username': 'new_friend', 'password': PW, 'invite_code': 'OLD', 'accepted_terms': True}
    r = client.post('/api/auth/signup', json=signup)
    assert r.status_code == 403 and r.get_json()['code'] == 'INVITE_INVALID'
    _login(client)
    assert _extend(client, code, _day(30)).status_code == 200
    client.post('/api/auth/logout')
    assert client.post('/api/auth/signup', json=signup).status_code == 200


def test_before_the_start_date_is_refused(client, code):
    _login(client)
    before = _row(code)
    r = _extend(client, code, '2026-01-09')
    assert r.status_code == 400 and r.get_json()['code'] == 'INVITE_DATE_ORDER'
    assert _row(code) == before


def test_the_start_date_itself_is_allowed(client, code):
    _login(client)
    assert _extend(client, code, '2026-01-10').status_code == 200
    assert _row(code)['valid_to'] == datetime(2026, 1, 10, 23, 59, 59)


@pytest.mark.parametrize('kwargs', [
    {'json': {'valid_to': v}} for v in ('', '03/05/2030', '2030-02-30', '2030-03-05T10:00', None, 20300305, ['2030-03-05'])
] + [{'json': {}}])
def test_bad_dates_are_refused(client, code, kwargs):
    _refused(client, code, kwargs, 'INVITE_DATE_INVALID')


@pytest.mark.parametrize('kwargs', [
    {'json': ['2030-03-05']}, {'data': 'nope', 'content_type': 'application/json'}, {}])
def test_a_body_that_is_not_an_object_is_refused(client, code, kwargs):
    _refused(client, code, kwargs, 'INVALID_JSON')


def _refused(client, code, kwargs, error):
    _login(client)
    before = _row(code)
    r = client.patch(f'/api/auth/invite-codes/{code}', **kwargs)
    assert r.status_code == 400 and r.get_json()['code'] == error
    assert _row(code) == before


def test_unknown_code_is_404(client, code):
    _login(client)
    r = _extend(client, code + 99, _day(30))
    assert r.status_code == 404 and r.get_json()['code'] == 'INVITE_CODE_NOT_FOUND'


# 'second' has the horizon role but is not the owner account: the same check
# as the list / create / delete routes.
@pytest.mark.parametrize('username,status', [(None, 401), ('pal', 403), ('boss', 403), ('second', 403)])
def test_only_the_owner_account_may_extend(client, code, username, status):
    if username:
        _login(client, username)
    before = _row(code)
    r = _extend(client, code, _day(30))
    assert r.status_code == status and r.get_json()['ok'] is False
    if status == 403:
        assert r.get_json()['code'] == 'FORBIDDEN'
    assert _row(code) == before
