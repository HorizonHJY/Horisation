"""Upgraded tarot faces: first flip and streak days 3, 5 and 7 each win one.

Run:  python -m pytest tests/test_tarot_faces.py -q
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Backend.Controller import auth_controller, tarot_controller, tarot_db, xp_db   # noqa: E402

START = date(2026, 12, 1)


class Reader:
    """One person at the site, on a clock the test turns."""
    def __init__(self, app, clock, name):
        self.clock, self.name = clock, name
        self.http = app.test_client()
        with self.http.session_transaction() as s:
            s['session_token'] = name

    def flip(self, n):
        """Visit and flip on day n (1-based). Returns the reveal answer."""
        self.clock['day'] = (START + timedelta(days=n - 1)).isoformat()
        if tarot_db.get_daily(self.name, self.clock['day']) is None:
            tarot_db.set_daily(self.name, self.clock['day'], card_id='m00', card_name='The Fool',
                               upright=True, text_='新的开始。', source='fallback')
        return self.http.post('/api/tarot/daily/reveal').get_json()

    def won(self, n):
        return len(self.flip(n)['won'])

    def faces(self):
        return self.http.get('/api/tarot/faces').get_json()


@pytest.fixture
def reader(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'timeout': 30})
    for db in (tarot_db, xp_db):
        monkeypatch.setattr(db, 'engine', engine)
        monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    tarot_db.init_tarot_db()
    xp_db.init_xp_db()
    clock = {'day': START.isoformat()}
    monkeypatch.setattr(tarot_controller, 'today_key', lambda: clock['day'])
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda tok: {'username': tok, 'role': 'user'})
    monkeypatch.setattr(tarot_controller.socketio, 'emit', lambda *a, **kw: None)
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(tarot_controller.tarot_bp)
    return lambda name='a': Reader(app, clock, name)


def test_every_listed_face_has_its_file_and_every_file_is_listed():
    for folder, ext in (('upgraded', 'jpg'), ('silhouette', 'webp'), ('thumb/upgraded', 'webp')):
        files = os.listdir(os.path.join(ROOT, 'frontend', 'public', 'tarot', folder))
        assert sorted(files) == sorted(f'{i}.{ext}' for i in tarot_controller.UPGRADED_FACES)
    deck = tarot_controller._deck()
    assert set(tarot_controller.UPGRADED_FACES) <= {c['id'] for c in deck}
    thumbs = {f for f in os.listdir(os.path.join(ROOT, 'frontend', 'public', 'tarot', 'thumb')) if f.endswith('.webp')}
    assert thumbs == {c['img'].replace('.jpg', '.webp') for c in deck}


def test_two_weeks_in_a_row(reader):
    a = reader()
    assert [a.won(n) for n in range(1, 15)] == [1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1]
    faces = a.faces()['faces']
    assert sum(f['won'] for f in faces) == 7                 # seven different cards
    assert all(bool(f['upgraded_img']) == f['won'] for f in faces)   # no preview of the others


def test_a_broken_streak_keeps_faces_and_starts_over(reader):
    a = reader()
    assert [a.won(n) for n in (1, 2, 3)] == [1, 0, 1]
    assert [a.won(n) for n in (6, 7, 8)] == [0, 0, 1]
    assert sum(f['won'] for f in a.faces()['faces']) == 3


def test_someone_with_a_streak_from_before_gets_both(reader):
    """Five days drawn before the feature existed; today is the fifth."""
    a = reader()
    for n in range(1, 5):
        day = (START + timedelta(days=n - 1)).isoformat()
        tarot_db.set_daily('a', day, card_id='m00', card_name='The Fool', upright=True, text_='x', source='ai')
        tarot_db.reveal_daily('a', day)
    assert a.won(5) == 2


def test_what_the_page_is_told(reader):
    a = reader()
    assert a.faces()['step'] == 0
    faces = a.flip(1)['daily']['faces']
    assert faces == {'due': False, 'step': 1, 'reward_days': [3, 5, 7]}
    steps = []
    for n in range(2, 9):
        steps.append(a.flip(n)['daily']['faces']['step'])
        assert a.faces()['next_in'] == [1, 2, 1, 2, 1, 3, 2][n - 2]
    assert steps == [2, 3, 4, 5, 6, 7, 1]                    # day 8 = day 1 of the next round
    assert a.http.get('/api/tarot/daily').get_json()['daily']['faces']['step'] == 1   # the home page reads the same
    a.clock['day'] = (START + timedelta(days=8)).isoformat()   # day 9, not drawn yet
    assert a.faces()['step'] == 1


def test_a_streak_day_is_due_only_once_todays_card_is_drawn(reader):
    a = reader()
    for n in (1, 2):
        a.flip(n)
    tomorrow = lambda n: a.clock.update(day=(START + timedelta(days=n - 1)).isoformat())   # noqa: E731
    tomorrow(3)
    assert (a.faces()['due'], a.faces()['next_in']) == (False, 1)
    tarot_db.set_daily('a', a.clock['day'], card_id='m00', card_name='The Fool', upright=True, text_='x', source='ai')
    assert a.faces()['due'] is True
    a.flip(3)
    tomorrow(4)                                              # day 3 paid, day 4 not drawn yet
    assert (a.faces()['step'], a.faces()['due'], a.faces()['next_in']) == (3, False, 2)


def test_due_before_the_first_flip(reader):
    assert reader().faces()['due'] is True
    tarot_db.set_daily('a', START.isoformat(), card_id='m00', card_name='The Fool',
                       upright=True, text_='x', source='ai')
    row = tarot_db.get_daily('a', START.isoformat())
    by_id = {c['id']: c for c in tarot_controller._deck()}
    assert tarot_controller._daily_payload(row, by_id)['faces']['due'] is True


def test_nothing_left_to_win(reader):
    a = reader()
    pool = tarot_controller.UPGRADED_FACES
    tarot_db.win_faces('a', [str(i) for i in range(len(pool))], pool)
    r = a.flip(1)
    assert r['won'] == [] and r['daily']['faces']['due'] is False and a.faces()['next_in'] is None


def test_two_devices_at_once_win_one(reader):
    reader()
    pool = tarot_controller.UPGRADED_FACES
    with ThreadPoolExecutor(8) as ex:
        won = list(ex.map(lambda _: tarot_db.win_faces('a', ['first', '2026-12-01'], pool), range(8)))
    assert sum(map(len, won)) == 2
    assert len(tarot_db.list_faces('a')) == 2


def test_won_face_shows_everywhere_until_switched_back(reader):
    a, b = reader('a'), reader('b')
    tarot_db.win_faces('a', ['first'], ('m00',))
    tarot_db.win_faces('b', ['first'], ('m01',))             # else b's flip wins a random face, sometimes m00
    img = lambda who: who.flip(2)['daily']['card']['img']    # noqa: E731
    assert img(a) == 'upgraded/m00.jpg'
    assert img(b) == 'm00.jpg'                               # only for the person who won it

    # The three-card spread and the history. The stored spread stays classic.
    rid = tarot_db.create_reading('a', ['m00', 'c01', 'c02'])
    picks = [a.http.post('/api/tarot/pick', json={'reading_id': rid, 'seat': n}).get_json()['pick'] for n in range(3)]
    assert [p['card']['img'] for p in picks] == ['upgraded/m00.jpg', 'c01.jpg', 'c02.jpg']
    assert 'upgraded' not in tarot_db.get_reading(rid, 'a').spread_json
    tarot_db.save_interpretation(rid, question=None, raw='x', data=None, model='m', prompt_version='v')
    hist = lambda: a.http.get('/api/tarot/readings').get_json()['readings'][0]['spread'][0]['card']['img']   # noqa: E731
    assert hist() == 'upgraded/m00.jpg'

    assert a.http.put('/api/tarot/faces/m00', json={'in_use': False}).status_code == 200
    assert img(a) == hist() == 'm00.jpg'
    assert [f['in_use'] for f in a.faces()['faces'] if f['won']] == [False]
    assert a.http.put('/api/tarot/faces/m00', json={'in_use': True}).status_code == 200
    assert img(a) == 'upgraded/m00.jpg'


def test_cannot_use_a_face_not_won(reader):
    r = reader().http.put('/api/tarot/faces/m05', json={'in_use': True})
    assert (r.status_code, r.get_json()['code']) == (404, 'FACE_NOT_WON')
    assert reader().http.put('/api/tarot/faces/m05', json={'in_use': 'yes'}).status_code == 400


def test_needs_login(reader):
    http = reader().http
    with http.session_transaction() as s:
        s.clear()
    assert http.get('/api/tarot/faces').status_code == 401
    assert http.put('/api/tarot/faces/m00', json={'in_use': True}).status_code == 401


def test_first_start_on_an_old_database_with_four_workers(reader):
    """The old rows stay, and a worker that loses the race to create the table still boots."""
    a = reader()
    a.flip(1)
    before = tarot_db.get_daily('a', START.isoformat()).revealed_at
    for _ in range(5):
        tarot_db.TarotFace.__table__.drop(tarot_db.engine)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: tarot_db.init_tarot_db(), range(4)))
    assert tarot_db.get_daily('a', START.isoformat()).revealed_at == before
    assert a.won(1) == 1      # flipped before the release: the next reveal call pays the gift


def test_flipped_before_the_release_is_paid_on_the_next_flip(reader):
    a = reader()
    tarot_db.set_daily('a', START.isoformat(), card_id='m00', card_name='The Fool', upright=True, text_='x', source='ai')
    tarot_db.reveal_daily('a', START.isoformat())
    assert (a.faces()['due'], a.faces()['next_in']) == (False, 1)
    assert a.won(2) == 1


def test_a_repeated_flip_names_the_same_face_and_pays_once(reader, monkeypatch):
    a = reader()
    with monkeypatch.context() as m:        # paid, then the reveal itself fails
        m.setattr(tarot_db, 'reveal_daily', lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            a.http.application.testing = True
            a.flip(1)
    first = a.flip(1)['won']
    assert len(first) == 1 and a.flip(1)['won'] == first
    assert sum(f['won'] for f in a.faces()['faces']) == 1
    assert a.won(2) == 0


def test_a_failed_payment_leaves_the_card_face_down(reader, monkeypatch):
    a = reader()
    a.flip(1), a.flip(2)
    with monkeypatch.context() as m:
        m.setattr(tarot_db, 'win_faces', lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            a.http.application.testing = True
            a.flip(3)
    assert tarot_db.get_daily('a', a.clock['day']).revealed_at is None
    assert a.won(3) == 1
