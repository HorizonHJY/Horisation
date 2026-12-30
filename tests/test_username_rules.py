"""The username rule for new accounts, the case-insensitive duplicate check,
the availability lookup, and sign-in with the wrong letter case.

Run:  python -m pytest tests/test_username_rules.py -q
The database is a temp SQLite file.
"""

import os
import sys
import threading
from datetime import datetime, timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, market_db  # noqa: E402
from Backend.Controller.user_manager import user_manager  # noqa: E402
from Backend.Service import username as rules  # noqa: E402

PW = 'Str0ngPassword'
INVITE = 'WELCOME'
LEGACY_ZH = '\u5c0f\u660e'          # a two-character Chinese username
LEGACY_SYMBOL = 'old.name-1'


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    market_db.Base.metadata.create_all(engine)
    monkeypatch.setattr(market_db, 'engine', engine)
    monkeypatch.setattr(market_db, 'Session', sessionmaker(bind=engine))
    now = datetime.utcnow()
    market_db.create_invite_code(INVITE, now - timedelta(days=1), now + timedelta(days=1), 'horizon')
    market_db.create_invite_code('EXPIRED', now - timedelta(days=9), now - timedelta(days=8), 'horizon')
    auth_controller._rate_hits.clear()
    yield engine
    engine.dispose()


@pytest.fixture
def app(db):
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(auth_controller.auth_bp)
    return app


@pytest.fixture
def client(app):
    return app.test_client()


def _legacy(username, password=PW, role='user'):
    """An account from before the rule: written straight to the table, the
    way every existing row got there."""
    market_db.db_create_user(username, user_manager.hash_password(password), role)


def _signup(client, username, display_name='', invite=INVITE, password=PW):
    return client.post('/api/auth/signup', json={
        'username': username, 'display_name': display_name,
        'password': password, 'invite_code': invite, 'accepted_terms': True})


def _usernames():
    return sorted(u['username'] for u in market_db.db_list_users())


# ── The rule itself ──────────────────────────────────────────────────────────

@pytest.mark.parametrize('name', ['abc', 'A_1', 'horizon_2026', '___', '123', 'a' * 20, 'MixedCase_9'])
def test_rule_accepts(name):
    assert rules.username_problem(name) is None


@pytest.mark.parametrize('name,code', [
    ('', 'USERNAME_REQUIRED'),
    (None, 'USERNAME_REQUIRED'),
    (123, 'USERNAME_REQUIRED'),
    ('ab', 'USERNAME_TOO_SHORT'),
    ('a' * 21, 'USERNAME_TOO_LONG'),
    (LEGACY_ZH + 'abc', 'USERNAME_INVALID_CHARS'),
    ('\u5f20\u4e09\u4e30\u674e', 'USERNAME_INVALID_CHARS'),
    ('two words', 'USERNAME_INVALID_CHARS'),
    (' abc', 'USERNAME_INVALID_CHARS'),
    ('abc\n', 'USERNAME_INVALID_CHARS'),
    ('a.b.c', 'USERNAME_INVALID_CHARS'),
    ('a-b-c', 'USERNAME_INVALID_CHARS'),
    ('user@x', 'USERNAME_INVALID_CHARS'),
    ('\uff41\uff42\uff43', 'USERNAME_INVALID_CHARS'),   # full-width abc
    ('caf\u00e9', 'USERNAME_INVALID_CHARS'),
    ('\u0661\u0662\u0663', 'USERNAME_INVALID_CHARS'),   # Arabic-Indic digits
])
def test_rule_rejects(name, code):
    assert rules.username_problem(name)[0] == code


def test_length_params_come_from_the_constants():
    assert rules.username_problem('ab') == ('USERNAME_TOO_SHORT', {'min': rules.USERNAME_MIN})
    assert rules.username_problem('a' * 99) == ('USERNAME_TOO_LONG', {'max': rules.USERNAME_MAX})
    assert (rules.USERNAME_MIN, rules.USERNAME_MAX) == (3, 20)


def test_ascii_lower_folds_what_sqlite_folds():
    assert rules.ascii_lower('HoRiZoN_9') == 'horizon_9'
    assert rules.ascii_lower('\u00c9COLE') == '\u00c9cole'   # É stays, as in SQLite


# ── Signup ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('name,code', [
    (LEGACY_ZH + LEGACY_ZH, 'USERNAME_INVALID_CHARS'),
    ('two words', 'USERNAME_INVALID_CHARS'),
    ('ab', 'USERNAME_TOO_SHORT'),
    ('a' * 21, 'USERNAME_TOO_LONG'),
])
def test_signup_refuses_names_outside_the_rule(client, name, code):
    before = _usernames()
    r = _signup(client, name)
    assert r.status_code == 400
    body = r.get_json()
    assert body['ok'] is False and body['code'] == code and body['error']
    assert _usernames() == before


def test_signup_creates_and_signs_in(client):
    r = _signup(client, 'new_user1', display_name='\u5c0f\u660e')
    assert r.status_code == 200
    user = r.get_json()['user']
    assert user['username'] == 'new_user1' and user['display_name'] == '\u5c0f\u660e'
    assert client.get('/api/auth/check-session').get_json().get('user', {}).get('username') == 'new_user1'


def test_blank_display_name_falls_back_to_username(client):
    assert _signup(client, 'plain_name').get_json()['user']['display_name'] == 'plain_name'


def test_display_names_may_repeat_and_be_chinese(client, app):
    same = '\u540c\u540d \u540c\u59d3'
    assert _signup(client, 'first_one', display_name=same).status_code == 200
    assert _signup(app.test_client(), 'second_one', display_name=same).status_code == 200
    names = [u['display_name'] for u in market_db.db_list_users() if u['username'] in ('first_one', 'second_one')]
    assert names == [same, same]


def test_duplicate_differing_only_by_case_is_taken(client, app):
    assert _signup(client, 'Bobby').status_code == 200
    for again in ('Bobby', 'bobby', 'BOBBY', 'bOBBY'):
        r = _signup(app.test_client(), again)
        assert r.status_code == 409, again
        assert r.get_json()['code'] == 'USERNAME_TAKEN'
    assert [u for u in _usernames() if u.lower() == 'bobby'] == ['Bobby']


def test_new_name_cannot_shadow_a_legacy_account_by_case(client):
    _legacy('OldTimer')
    assert _signup(client, 'oldtimer').get_json()['code'] == 'USERNAME_TAKEN'


def test_signup_needs_a_valid_invite(client):
    for invite in ('nope', 'EXPIRED'):
        r = _signup(client, 'fine_name', invite=invite)
        assert r.status_code == 403 and r.get_json()['code'] == 'INVITE_INVALID'
    assert 'fine_name' not in _usernames()


def test_signup_does_not_say_taken_without_a_valid_invite(client):
    """Otherwise /signup would be the public account list the lookup route
    refuses to be."""
    _legacy('Somebody')
    for invite in ('nope', 'EXPIRED'):
        for name in ('Somebody', 'somebody'):
            r = _signup(client, name, invite=invite)
            assert r.status_code == 403 and r.get_json()['code'] == 'INVITE_INVALID'


def test_signup_submits_are_rate_limited_per_invite_code_across_clients(app, monkeypatch):
    monkeypatch.setattr(auth_controller, '_SIGNUP_PER_INVITE', 4)
    _legacy('taken_name')
    codes = [app.test_client().post('/api/auth/signup', headers={'CF-Connecting-IP': f'198.51.100.{i}'}, json={
        'username': 'taken_name', 'password': PW, 'invite_code': INVITE, 'accepted_terms': True}).get_json()['code'] for i in range(6)]
    assert codes == ['USERNAME_TAKEN'] * 4 + ['RATE_LIMITED'] * 2


def test_a_flood_of_made_up_clients_neither_grows_the_table_nor_locks_people_out(app, client, monkeypatch):
    monkeypatch.setattr(auth_controller, '_RATE_MAX_CLIENTS', 5)
    monkeypatch.setattr(auth_controller, '_CHECK_PER_INVITE', 2)
    # The invite bucket is full before the flood and must survive it.
    assert [_check(client, 'some_name').status_code for _ in range(3)] == [200, 200, 429]
    codes = [_check(client, 'some_name', invite='guess', headers={'CF-Connecting-IP': f'203.0.113.{i}'}).status_code
             for i in range(40)]
    assert codes == [403] * 40
    assert len([k for k in auth_controller._rate_hits if k[1] == 'client']) <= 5
    assert _check(client, 'some_name', headers={'CF-Connecting-IP': '192.0.2.77'}).status_code == 429
    # A real person arriving from a new address during the flood still gets in.
    r = app.test_client().post('/api/auth/signup', headers={'CF-Connecting-IP': '192.0.2.1'}, json={
        'username': 'real_friend', 'password': PW, 'invite_code': INVITE, 'accepted_terms': True})
    assert r.status_code == 200 and r.get_json()['user']['username'] == 'real_friend'


def test_lookup_failure_is_a_coded_500(client, monkeypatch):
    def boom(name):
        raise RuntimeError('database is locked: /secret/path')
    monkeypatch.setattr(auth_controller.user_manager, 'username_taken', boom)
    r = _check(client, 'some_name')
    assert r.status_code == 500
    assert r.get_json() == {'ok': False, 'code': 'LOOKUP_FAILED', 'error': 'Could not check this username'}


def test_signup_missing_fields_and_bad_bodies(client):
    assert _signup(client, '').get_json()['code'] == 'SIGNUP_FIELDS_REQUIRED'
    r = client.post('/api/auth/signup', json={'username': ['x'], 'password': 5, 'invite_code': None})
    assert r.status_code == 400 and r.get_json()['code'] == 'SIGNUP_FIELDS_REQUIRED'
    r = client.post('/api/auth/signup', data='not json', content_type='application/json')
    assert r.status_code == 400 and r.get_json()['code'] == 'INVALID_JSON'


def test_simultaneous_signups_of_one_name_make_one_account(db):
    """Different letter case on purpose: the UNIQUE column would let both in,
    so this only passes because check + insert share the writer lock."""
    spellings = ['RaceName', 'racename', 'RACENAME', 'raceName', 'Racename', 'rACENAME']
    start = threading.Barrier(len(spellings))
    results, errors = [], []

    def go(name):
        try:
            start.wait(timeout=10)
            results.append(user_manager.create_user_coded(name, PW, 'user'))
        except Exception as e:      # the point of the test: there must be none
            errors.append(e)

    threads = [threading.Thread(target=go, args=(n,)) for n in spellings]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert errors == []
    assert sorted(r[0] for r in results) == [False] * (len(spellings) - 1) + [True]
    assert {r[1] for r in results if not r[0]} == {'USERNAME_TAKEN'}
    assert len([u for u in _usernames() if u.lower() == 'racename']) == 1


def test_a_registration_waits_for_one_already_in_flight(db):
    """The interleaving the threads above only hit by luck, forced: another
    writer has inserted `racename` and not committed yet. A check that ran
    outside the writer lock would see no such row, wait only for its INSERT,
    and add `RaceName` next to it."""
    other = market_db.Session()
    other.execute(text('BEGIN IMMEDIATE'))
    other.add(market_db.User(username='racename', password='x', role='user'))
    other.flush()
    result = []
    worker = threading.Thread(target=lambda: result.append(
        market_db.db_create_user_if_free('RaceName', 'hash', 'user')))
    worker.start()
    worker.join(timeout=0.5)
    assert worker.is_alive(), 'the second registration should be waiting for the first'
    other.commit()
    other.close()
    worker.join(timeout=30)
    assert result == [None]
    assert [u for u in _usernames() if u.lower() == 'racename'] == ['racename']


def test_exact_duplicate_that_slips_past_the_check_is_taken_not_an_error(db, monkeypatch):
    """The other half of the race: the insert itself hits UNIQUE."""
    _legacy('SlipName')
    real = market_db.func.lower
    monkeypatch.setattr(market_db.func, 'lower', lambda col: real(col) + 'never-matches')
    assert user_manager.create_user_coded('SlipName', PW, 'user') == (False, 'USERNAME_TAKEN', {})


def test_signup_submits_are_rate_limited(app, monkeypatch):
    monkeypatch.setattr(auth_controller, '_SIGNUP_PER_CLIENT', 3)
    _legacy('taken_name')
    codes = [_signup(app.test_client(), 'taken_name').get_json()['code'] for _ in range(5)]
    assert codes == ['USERNAME_TAKEN'] * 3 + ['RATE_LIMITED'] * 2


# ── Is this name free? ───────────────────────────────────────────────────────

def _check(client, username, invite=INVITE, **kw):
    return client.post('/api/auth/username-available',
                       json={'username': username, 'invite_code': invite}, **kw)


def test_check_says_free_taken_and_why_not(client):
    _legacy('Somebody')
    assert _check(client, 'nobody_yet').get_json() == {'ok': True, 'available': True}
    assert _check(client, 'somebody').get_json() == {'ok': True, 'available': False, 'code': 'USERNAME_TAKEN'}
    assert _check(client, 'ab').get_json() == {
        'ok': True, 'available': False, 'code': 'USERNAME_TOO_SHORT', 'params': {'min': 3}}
    assert _check(client, LEGACY_ZH + 'abc').get_json()['code'] == 'USERNAME_INVALID_CHARS'


def test_check_tells_nothing_without_a_valid_invite(client):
    _legacy('Somebody')
    r = client.post('/api/auth/username-available', json={'username': 'Somebody'})
    assert r.status_code == 400 and r.get_json()['code'] == 'INVITE_REQUIRED'
    for invite in ('guess', 'EXPIRED'):
        for name in ('Somebody', 'nobody_yet'):
            r = _check(client, name, invite=invite)
            assert r.status_code == 403
            assert r.get_json() == {'ok': False, 'code': 'INVITE_INVALID',
                                    'error': 'Invalid or expired invite code'}
    assert client.get('/api/auth/username-available?username=Somebody').status_code == 405


def test_check_is_rate_limited_per_client(client, monkeypatch):
    monkeypatch.setattr(auth_controller, '_CHECK_PER_CLIENT', 4)
    codes = [_check(client, f'name_{i}').status_code for i in range(6)]
    assert codes == [200] * 4 + [429] * 2
    assert _check(client, 'name_x').get_json()['code'] == 'RATE_LIMITED'
    # Wrong invite codes use up the same allowance: no free guessing.
    other = {'CF-Connecting-IP': '203.0.113.9'}
    assert [_check(client, 'n_a_m_e', invite='guess', headers=other).status_code for _ in range(6)] \
        == [403] * 4 + [429] * 2


def test_check_is_rate_limited_per_invite_code_across_clients(client, monkeypatch):
    monkeypatch.setattr(auth_controller, '_CHECK_PER_INVITE', 5)
    codes = [_check(client, f'name_{i}', headers={'CF-Connecting-IP': f'198.51.100.{i}'}).status_code
             for i in range(7)]
    assert codes == [200] * 5 + [429] * 2


def test_rate_window_slides(client, monkeypatch):
    monkeypatch.setattr(auth_controller, '_CHECK_PER_CLIENT', 1)
    clock = [1000.0]
    monkeypatch.setattr(auth_controller, 'monotonic', lambda: clock[0])
    assert _check(client, 'name_1').status_code == 200
    assert _check(client, 'name_2').status_code == 429
    clock[0] += auth_controller._RATE_WINDOW + 1
    assert _check(client, 'name_3').status_code == 200


# ── Sign-in ──────────────────────────────────────────────────────────────────

def _login(client, username, password=PW):
    return client.post('/api/auth/login', json={'username': username, 'password': password})


@pytest.mark.parametrize('name', [LEGACY_ZH, LEGACY_SYMBOL, 'x', 'has space', 'a' * 40])
def test_accounts_older_than_the_rule_still_sign_in(client, name):
    _legacy(name)
    r = _login(client, name)
    assert r.status_code == 200
    assert r.get_json()['user']['username'] == name
    assert client.get('/api/auth/check-session').get_json()['user']['username'] == name


def test_wrong_letter_case_signs_in_as_the_stored_name(client):
    _legacy('HorizonFan')
    r = _login(client, 'horizonfan')
    assert r.status_code == 200
    assert r.get_json()['user']['username'] == 'HorizonFan'
    token = r.get_json()['session_token']
    assert user_manager.validate_session(token)['username'] == 'HorizonFan'
    assert client.get('/api/auth/check-session').get_json()['user']['username'] == 'HorizonFan'
    assert _login(client, 'HORIZONFAN', 'Wr0ngPassword').status_code == 401


def test_exact_spelling_wins_over_the_other_case(client, app):
    _legacy('Twin', 'Passw0rdUpper')
    _legacy('twin', 'Passw0rdLower')
    assert _login(client, 'Twin', 'Passw0rdUpper').get_json()['user']['username'] == 'Twin'
    assert _login(app.test_client(), 'twin', 'Passw0rdLower').get_json()['user']['username'] == 'twin'
    # The exact account's password is the only one tried.
    assert _login(app.test_client(), 'Twin', 'Passw0rdLower').status_code == 401


def test_ambiguous_case_insensitive_match_is_refused(client):
    _legacy('Twin', 'Passw0rdUpper')
    _legacy('twin', 'Passw0rdLower')
    for pw in ('Passw0rdUpper', 'Passw0rdLower'):
        r = _login(client, 'TWIN', pw)
        assert r.status_code == 401 and r.get_json()['code'] == 'INVALID_CREDENTIALS'


def test_case_fallback_does_not_revive_a_disabled_account(client):
    _legacy('Sleeper')
    market_db.db_update_user('Sleeper', is_active=False)
    assert _login(client, 'sleeper').status_code == 401


def test_legacy_plaintext_password_is_hashed_under_the_stored_name(client):
    market_db.db_create_user('PlainOne', 'plain-secret', 'user')
    assert _login(client, 'plainone', 'plain-secret').status_code == 200
    stored = market_db.db_get_user('PlainOne')['password']
    assert user_manager.is_password_hashed(stored)
    assert market_db.db_get_user('plainone') is None


# ── Admin: Create user ───────────────────────────────────────────────────────

@pytest.fixture
def admin(client, monkeypatch):
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda tok: {'username': 'boss', 'role': 'admin'} if tok == 'tok-admin' else None)
    monkeypatch.setattr(auth_controller.user_manager, 'check_permission', lambda u, p: u == 'boss')
    with client.session_transaction() as s:
        s['session_token'] = 'tok-admin'
    return client


def _register(client, username, **extra):
    return client.post('/api/auth/register',
                       json={'username': username, 'password': PW, 'role': 'user', **extra})


@pytest.mark.parametrize('name,code,status', [
    (LEGACY_ZH + LEGACY_ZH, 'USERNAME_INVALID_CHARS', 400),
    ('with space', 'USERNAME_INVALID_CHARS', 400),
    ('ab', 'USERNAME_TOO_SHORT', 400),
    ('a' * 21, 'USERNAME_TOO_LONG', 400),
    ('existing', 'USERNAME_TAKEN', 409),
])
def test_admin_create_follows_the_same_rule(admin, name, code, status):
    _legacy('Existing')
    before = _usernames()
    r = _register(admin, name)
    assert r.status_code == status
    assert r.get_json()['code'] == code
    assert _usernames() == before


def test_admin_create_works_and_keeps_a_chinese_display_name(admin):
    r = _register(admin, 'made_by_admin', display_name='\u7ba1\u7406\u5458\u5efa\u7684')
    assert r.status_code == 200 and r.get_json()['ok'] is True
    assert market_db.db_get_user('made_by_admin')['display_name'] == '\u7ba1\u7406\u5458\u5efa\u7684'


def test_admin_create_bad_role_and_missing_fields(admin):
    assert _register(admin, 'role_test', role='emperor').get_json()['code'] == 'INVALID_ROLE'
    r = _register(admin, 'role_test', role=['admin'])
    assert r.status_code == 400 and r.get_json()['code'] == 'INVALID_ROLE'
    assert _register(admin, '').get_json()['code'] == 'CREDENTIALS_REQUIRED'


def test_admin_create_needs_an_admin(client):
    assert _register(client, 'sneaky_one').status_code in (401, 403)


def test_old_two_value_create_user_still_answers_in_english(db):
    assert user_manager.create_user('ok_name', PW, 'user') == (True, 'User ok_name created successfully')
    assert user_manager.create_user('OK_NAME', PW, 'user') == (False, 'Username already exists')
    assert user_manager.create_user('no', PW, 'user') == (False, 'Username must be at least 3 characters')
