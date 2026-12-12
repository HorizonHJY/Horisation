"""Home feature voting: one active poll, one vote each, custom "Other" options.

Run:  /opt/homebrew/bin/python3.11 -m pytest tests/test_polls.py -q
The database is a temp SQLite file; the session check is faked.
"""

import os
import sys

import pytest
from flask import Flask
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, poll_controller, poll_db   # noqa: E402


USERS = {
    'tok-h': {'username': 'horizon', 'role': 'horizon'},
    'tok-a': {'username': 'a', 'role': 'user'},
    'tok-b': {'username': 'b', 'role': 'admin'},
    'tok-c': {'username': 'c', 'role': 'user'},
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
    monkeypatch.setattr(poll_db, 'engine', engine)
    monkeypatch.setattr(poll_db, 'Session', sessionmaker(bind=engine))
    poll_db.init_poll_db()
    return engine


@pytest.fixture
def client(db, monkeypatch):
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', USERS.get)
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(poll_controller.polls_bp)
    app.register_blueprint(poll_controller.admin_polls_bp)
    c = app.test_client()

    def as_user(tok):
        with c.session_transaction() as s:
            s['session_token'] = tok
    c.as_user = as_user
    c.as_user('tok-h')
    return c


def _create(c, question='Which feature next?', options=('Chat', 'Calendar', 'Photos')):
    c.as_user('tok-h')
    r = c.post('/api/admin/polls', json={'question': question, 'options': list(options)})
    assert r.status_code == 201, r.get_json()
    return r.get_json()['poll']


# ── Admin gating ─────────────────────────────────────────────────────────────

def test_only_horizon_can_create_close_delete(client):
    for tok in ('tok-a', 'tok-b'):
        client.as_user(tok)
        r = client.post('/api/admin/polls', json={'question': 'q', 'options': ['1', '2', '3']})
        assert r.status_code == 403 and r.get_json()['code'] == 'HORIZON_REQUIRED'
        assert client.get('/api/admin/polls').status_code == 403
    poll = _create(client)
    client.as_user('tok-b')
    assert client.post(f"/api/admin/polls/{poll['id']}/close").status_code == 403
    assert client.delete(f"/api/admin/polls/{poll['id']}").status_code == 403
    client.as_user('tok-h')
    assert client.post(f"/api/admin/polls/{poll['id']}/close").status_code == 200
    assert client.delete(f"/api/admin/polls/{poll['id']}").status_code == 200


def test_requires_login(db):
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(poll_controller.polls_bp)
    app.register_blueprint(poll_controller.admin_polls_bp)
    c = app.test_client()
    assert c.get('/api/polls/current').status_code == 401
    assert c.get('/api/admin/polls').status_code == 401


def test_create_validates_shape(client):
    client.as_user('tok-h')
    r = client.post('/api/admin/polls', json={'question': '', 'options': ['1', '2', '3']})
    assert r.status_code == 400 and r.get_json()['code'] == 'QUESTION_REQUIRED'
    r = client.post('/api/admin/polls', json={'question': 'q', 'options': ['1', '2']})
    assert r.status_code == 400 and r.get_json()['code'] == 'OPTIONS_COUNT'
    r = client.post('/api/admin/polls', json={'question': 'q', 'options': ['1', ' ', '3']})
    assert r.status_code == 400 and r.get_json()['code'] == 'OPTION_REQUIRED'
    r = client.post('/api/admin/polls', json={'question': 'q', 'options': ['a', 'A', 'b']})
    assert r.status_code == 400 and r.get_json()['code'] == 'OPTIONS_DUPLICATE'


def test_second_active_poll_rejected_until_closed(client):
    first = _create(client)
    r = client.post('/api/admin/polls', json={'question': 'another', 'options': ['1', '2', '3']})
    assert r.status_code == 409 and r.get_json()['code'] == 'POLL_ALREADY_ACTIVE'
    assert client.post(f"/api/admin/polls/{first['id']}/close").status_code == 200
    second = _create(client, question='another')
    assert second['status'] == 'active'
    # closing twice is a no-op error, not a crash
    r = client.post(f"/api/admin/polls/{first['id']}/close")
    assert r.status_code == 409 and r.get_json()['code'] == 'POLL_NOT_ACTIVE'
    # admin list: active first, both present with counts
    polls = client.get('/api/admin/polls').get_json()['polls']
    assert [p['status'] for p in polls] == ['active', 'closed']
    assert all('votes' in o for p in polls for o in p['options'])


# ── Member view and voting ───────────────────────────────────────────────────

def test_current_is_null_without_active_poll(client):
    client.as_user('tok-a')
    assert client.get('/api/polls/current').get_json() == {'ok': True, 'poll': None}
    poll = _create(client)
    client.as_user('tok-h')
    client.post(f"/api/admin/polls/{poll['id']}/close")
    client.as_user('tok-a')
    assert client.get('/api/polls/current').get_json()['poll'] is None


def test_counts_hidden_before_vote_visible_after_and_always_for_horizon(client):
    poll = _create(client)
    client.as_user('tok-a')
    before = client.get('/api/polls/current').get_json()['poll']
    assert before['my_vote'] is None and before['counts_visible'] is False
    assert all('votes' not in o for o in before['options'])
    assert before['total_votes'] == 0
    assert [o['text'] for o in before['options']] == ['Chat', 'Calendar', 'Photos']

    r = client.post(f"/api/polls/{poll['id']}/vote", json={'option_id': before['options'][1]['id']})
    assert r.status_code == 200, r.get_json()
    after = r.get_json()['poll']
    assert after['my_vote'] == before['options'][1]['id']
    assert after['counts_visible'] is True and after['total_votes'] == 1
    assert [o['votes'] for o in after['options']] == [0, 1, 0]
    # a fresh GET agrees
    again = client.get('/api/polls/current').get_json()['poll']
    assert again['my_vote'] == after['my_vote'] and again['options'][1]['votes'] == 1

    # horizon has not voted and still sees counts
    client.as_user('tok-h')
    h = client.get('/api/polls/current').get_json()['poll']
    assert h['my_vote'] is None and h['counts_visible'] is True
    assert [o['votes'] for o in h['options']] == [0, 1, 0]


def test_one_vote_per_user_no_changes(client):
    poll = _create(client)
    client.as_user('tok-a')
    o = poll['options']
    assert client.post(f"/api/polls/{poll['id']}/vote", json={'option_id': o[0]['id']}).status_code == 200
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'option_id': o[1]['id']})
    assert r.status_code == 409 and r.get_json()['code'] == 'ALREADY_VOTED'
    # a custom submission after voting is also refused
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'text': 'Something else'})
    assert r.status_code == 409 and r.get_json()['code'] == 'ALREADY_VOTED'
    cur = client.get('/api/polls/current').get_json()['poll']
    assert cur['my_vote'] == o[0]['id'] and cur['total_votes'] == 1


def test_vote_rejects_unknown_option_and_bad_bodies(client):
    poll = _create(client)
    other = _create_closed_with_option(client)
    client.as_user('tok-a')
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'option_id': 'nope'})
    assert r.status_code == 404 and r.get_json()['code'] == 'OPTION_NOT_FOUND'
    # an option id from another poll does not count
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'option_id': other})
    assert r.status_code == 404 and r.get_json()['code'] == 'OPTION_NOT_FOUND'
    r = client.post(f"/api/polls/{poll['id']}/vote", json={})
    assert r.status_code == 400 and r.get_json()['code'] == 'VOTE_CHOICE_REQUIRED'
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'option_id': 'x', 'text': 'y'})
    assert r.status_code == 400 and r.get_json()['code'] == 'VOTE_CHOICE_REQUIRED'
    r = client.post('/api/polls/missing/vote', json={'option_id': 'x'})
    assert r.status_code == 404 and r.get_json()['code'] == 'POLL_NOT_FOUND'
    # the username in the body is ignored: the vote is recorded for the session user
    r = client.post(f"/api/polls/{poll['id']}/vote",
                    json={'option_id': poll['options'][0]['id'], 'username': 'horizon'})
    assert r.status_code == 200
    client.as_user('tok-h')
    assert client.get('/api/polls/current').get_json()['poll']['my_vote'] is None


def _create_closed_with_option(client):
    """Helper: a closed poll in the same db, returns one of its option ids."""
    client.as_user('tok-h')
    cur = client.get('/api/polls/current').get_json()['poll']
    # temporarily close the active one so a second can exist, then reopen order:
    # simpler — create via db directly.
    with poll_db.Session() as s:
        p = poll_db.Poll(question='old', status='closed', created_by='horizon')
        s.add(p); s.flush()
        o = poll_db.PollOption(poll_id=p.id, text='old opt', sort_order=0)
        s.add(o); s.commit()
        return o.id


def test_custom_option_counts_as_vote_and_is_votable_by_others(client):
    poll = _create(client)
    client.as_user('tok-a')
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'text': '  Dark mode  '})
    assert r.status_code == 200, r.get_json()
    p = r.get_json()['poll']
    custom = [o for o in p['options'] if o['is_custom']]
    assert len(custom) == 1 and custom[0]['text'] == 'Dark mode' and custom[0]['is_mine'] is True
    assert p['my_vote'] == custom[0]['id'] and custom[0]['votes'] == 1
    assert p['my_custom_submitted'] is True and p['total_votes'] == 1

    # someone else sees it (without counts) and can vote for it
    client.as_user('tok-c')
    seen = client.get('/api/polls/current').get_json()['poll']
    mine = [o for o in seen['options'] if o['is_custom']][0]
    assert mine['is_mine'] is False and 'votes' not in mine
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'option_id': mine['id']})
    assert r.status_code == 200
    assert [o for o in r.get_json()['poll']['options'] if o['is_custom']][0]['votes'] == 2
    assert r.get_json()['poll']['total_votes'] == 2


def test_custom_text_limits_and_duplicates(client):
    poll = _create(client)
    client.as_user('tok-a')
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'text': '   '})
    assert r.status_code == 400 and r.get_json()['code'] == 'CUSTOM_REQUIRED'
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'text': 'x' * 81})
    assert r.status_code == 400 and r.get_json()['code'] == 'CUSTOM_TOO_LONG'
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'text': 123})
    assert r.status_code == 400 and r.get_json()['code'] == 'CUSTOM_REQUIRED'
    # same text as a fixed option is not a new option
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'text': 'chat'})
    assert r.status_code == 409 and r.get_json()['code'] == 'CUSTOM_DUPLICATE_TEXT'
    assert client.post(f"/api/polls/{poll['id']}/vote", json={'text': 'x' * 80}).status_code == 200
    # duplicate custom from the same person (already voted) is refused
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'text': 'another'})
    assert r.status_code == 409 and r.get_json()['code'] == 'ALREADY_VOTED'
    # the db-level rule holds even if a vote row were missing
    with poll_db.Session() as s:
        s.query(poll_db.PollVote).filter(poll_db.PollVote.username == 'a').delete()
        s.commit()
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'text': 'another'})
    assert r.status_code == 409 and r.get_json()['code'] == 'CUSTOM_ALREADY_SUBMITTED'
    # still exactly 4 options
    assert len(client.get('/api/polls/current').get_json()['poll']['options']) == 4


def test_closed_poll_rejects_votes_and_keeps_results(client):
    poll = _create(client)
    client.as_user('tok-a')
    client.post(f"/api/polls/{poll['id']}/vote", json={'option_id': poll['options'][2]['id']})
    client.as_user('tok-h')
    closed = client.post(f"/api/admin/polls/{poll['id']}/close").get_json()['poll']
    assert closed['status'] == 'closed' and closed['closed_at'] and closed['total_votes'] == 1
    client.as_user('tok-c')
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'option_id': poll['options'][0]['id']})
    assert r.status_code == 409 and r.get_json()['code'] == 'POLL_CLOSED'
    r = client.post(f"/api/polls/{poll['id']}/vote", json={'text': 'late'})
    assert r.status_code == 409 and r.get_json()['code'] == 'POLL_CLOSED'
    client.as_user('tok-h')
    listed = client.get('/api/admin/polls').get_json()['polls'][0]
    assert listed['id'] == poll['id'] and [o['votes'] for o in listed['options']] == [0, 0, 1]


def test_delete_removes_options_and_votes(client):
    poll = _create(client)
    client.as_user('tok-a')
    client.post(f"/api/polls/{poll['id']}/vote", json={'text': 'mine'})
    client.as_user('tok-c')
    client.post(f"/api/polls/{poll['id']}/vote", json={'option_id': poll['options'][0]['id']})
    client.as_user('tok-h')
    assert client.delete(f"/api/admin/polls/{poll['id']}").status_code == 200
    assert client.delete(f"/api/admin/polls/{poll['id']}").status_code == 404
    with poll_db.Session() as s:
        assert s.query(poll_db.Poll).count() == 0
        assert s.query(poll_db.PollOption).count() == 0
        assert s.query(poll_db.PollVote).count() == 0
    assert client.get('/api/admin/polls').get_json()['polls'] == []
    # a new poll can be created right away
    _create(client)


# ── Deadline + anonymity (2026-12-12) ────────────────────────────────────────

def _age(db, poll_id, hours):
    """Move a poll's deadline `hours` into the past (negative = future)."""
    from datetime import timedelta
    with poll_db.Session() as s:
        p = s.get(poll_db.Poll, poll_id)
        p.ends_at = poll_db._utcnow() - timedelta(hours=hours)
        s.commit()


def test_default_duration_is_one_week(client):
    p = _create(client)
    assert p['anonymous'] is True
    assert p['ends_at'] and 7 * 86400 - 60 <= p['remaining_seconds'] <= 7 * 86400


def test_duration_hours_is_used_and_validated(client):
    client.as_user('tok-h')
    for bad in (0, 721, -3, 1.5, 'abc', True):
        r = client.post('/api/admin/polls', json={'question': 'Q', 'options': ['a', 'b', 'c'],
                                                  'duration_hours': bad})
        assert r.status_code == 400 and r.get_json()['code'] == 'DURATION_INVALID', bad
    r = client.post('/api/admin/polls', json={'question': 'Q', 'options': ['a', 'b', 'c'],
                                              'duration_hours': 6})
    assert r.status_code == 201
    assert 6 * 3600 - 60 <= r.get_json()['poll']['remaining_seconds'] <= 6 * 3600


def test_expired_poll_closes_itself(client, db):
    p = _create(client)
    client.as_user('tok-a')
    client.post(f"/api/polls/{p['id']}/vote", json={'option_id': p['options'][0]['id']})
    _age(db, p['id'], 1)
    client.as_user('tok-c')
    assert client.get('/api/polls/current').get_json()['poll'] is None
    r = client.post(f"/api/polls/{p['id']}/vote", json={'option_id': p['options'][0]['id']})
    assert r.status_code == 409 and r.get_json()['code'] == 'POLL_CLOSED'
    client.as_user('tok-h')
    listed = client.get('/api/admin/polls').get_json()['polls'][0]
    assert listed['status'] == 'closed' and listed['total_votes'] == 1
    assert listed['closed_at'] == listed['ends_at'] and listed['remaining_seconds'] is None
    # The slot is free again: a new poll can be created without closing by hand.
    assert _create(client, question='Next?')['status'] == 'active'


def test_vote_after_deadline_is_refused_even_without_a_read(client, db):
    p = _create(client)
    _age(db, p['id'], 0.01)
    client.as_user('tok-a')
    r = client.post(f"/api/polls/{p['id']}/vote", json={'option_id': p['options'][1]['id']})
    assert r.status_code == 409 and r.get_json()['code'] == 'POLL_CLOSED'


def test_votes_are_anonymous_even_to_horizon(client):
    p = _create(client)
    client.as_user('tok-a')
    client.post(f"/api/polls/{p['id']}/vote", json={'text': 'Maps'})
    client.as_user('tok-h')
    body = str(client.get('/api/admin/polls').get_json()) + str(client.get('/api/polls/current').get_json())
    assert "'a'" not in body and 'tok-a' not in body
    assert 'username' not in body and 'created_by' not in body


def test_migration_adds_column_and_gives_live_poll_a_week(tmp_path, monkeypatch):
    from sqlalchemy import text as sql
    engine = create_engine(f'sqlite:///{tmp_path}/old.db')
    with engine.begin() as c:
        c.execute(sql("CREATE TABLE polls (id VARCHAR(36) PRIMARY KEY, question VARCHAR(200) NOT NULL,"
                      " status VARCHAR(16) NOT NULL, created_by VARCHAR(64) NOT NULL,"
                      " created_at DATETIME NOT NULL, closed_at DATETIME)"))
        c.execute(sql("INSERT INTO polls VALUES ('p1','Q','active','horizon','2026-12-09 00:00:00',NULL)"))
        c.execute(sql("INSERT INTO polls VALUES ('p0','Q','closed','horizon','2026-12-01 00:00:00','2026-12-02 00:00:00')"))
    monkeypatch.setattr(poll_db, 'engine', engine)
    monkeypatch.setattr(poll_db, 'Session', sessionmaker(bind=engine))
    poll_db.init_poll_db()
    poll_db.init_poll_db()   # idempotent
    live = poll_db.get_current('x')
    assert live['id'] == 'p1' and 7 * 86400 - 60 <= live['remaining_seconds'] <= 7 * 86400
    with engine.connect() as c:
        assert c.execute(sql("SELECT ends_at FROM polls WHERE id='p0'")).scalar() is None
