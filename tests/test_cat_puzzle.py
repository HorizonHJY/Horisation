"""猫猫归位: the server checks the answer and keeps the clock; the first clear of a day stands.
It also says which level a person is at, and opens twenty every six hours.

The puzzles themselves (one solution each, hard enough) are checked in
frontend/src/lib/__tests__/catPuzzle.test.js, next to the solver.
"""
import os
import sys
from datetime import datetime
from itertools import permutations

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Controller import auth_controller, cat_puzzle_db as db, gomoku_db, market_db, places_db   # noqa: E402
from Backend.Controller.cat_puzzle_controller import cat_puzzle_bp   # noqa: E402


def answer(regions):
    """The solution, row by row. Columns only, so 9×9 stays quick."""
    n = round(len(regions) ** .5)

    def place(cats):
        if len(cats) == n:
            return cats if db.solved(regions, cats) else None
        for c in range(n):
            if c not in cats and not (cats and abs(cats[-1] - c) < 2) \
                    and len({regions[r * n + d] for r, d in enumerate([*cats, c])}) == len(cats) + 1:
                found = place([*cats, c])
                if found:
                    return found
    return place([])


def chicago(at):
    return int(datetime.fromisoformat(at).replace(tzinfo=db.BUSINESS_TZ).timestamp() * 1000)


def keep(user, levels, at=0):
    """Levels cleared earlier on."""
    with db.Session() as s:
        s.add_all(db.CatClear(username=user, level=n, at=at) for n in levels)
        s.commit()


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')
    for mod in (market_db, db):
        monkeypatch.setattr(mod, 'engine', engine)
        monkeypatch.setattr(mod, 'Session', sessionmaker(bind=engine))
    market_db.Base.metadata.create_all(engine)
    for table in (places_db.PlaceCommentVote, gomoku_db.GomokuScore):   # cleared with an account too
        table.__table__.create(engine, checkfirst=True)
    db.init_cat_puzzle_db()
    with db.Session() as s:
        s.add_all(market_db.User(username=u, password='x', role='user', display_name=u.upper()) for u in 'abc')
        s.commit()
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', lambda tok: tok and {'username': tok, 'role': 'user'})
    now = {'ms': chicago('2027-01-01T14:00'), 'day': '2027-01-01'}
    monkeypatch.setattr(db, 'now_ms', lambda: now['ms'])
    monkeypatch.setattr(db, 'today_key', lambda: now['day'])
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(cat_puzzle_bp)
    c = app.test_client()

    def call(user, method, path, **body):
        with c.session_transaction() as s:
            s['session_token'] = user
        r = c.open(f'/api/cat-puzzle{path}', method=method, json=body or None)
        return r.status_code, r.get_json()
    def clear(user):
        """Solves the level this person is at; the answer is where that leads."""
        level = db.reached(user)['level']
        return call(user, 'POST', f'/level/{level}', cats=answer(db.PUZZLES[level]))[1]
    call.now, call.clear = now, clear
    return call


def test_solved_agrees_with_the_rules_on_every_arrangement():
    regions = 'AABBBACBBDCCEDDCEEDDEEEDD'

    def legal(p):
        cells = list(enumerate(p))
        return all(regions[r * 5 + c] != regions[q * 5 + d] and max(abs(r - q), abs(c - d)) > 1
                   for r, c in cells for q, d in cells if r < q)
    found = [list(p) for p in permutations(range(5)) if db.solved(regions, list(p))]
    assert found == [list(p) for p in permutations(range(5)) if legal(p)] and found


@pytest.mark.parametrize('cats', [None, 'abcde', [], [0, 1, 2, 3], [0, 0, 0, 0, 0], [0, 2, 4, 1, 9], [0, 2, 4, 1, -1],
                                  [0.0, 2, 4, 1, 3], [True, 2, 4, 1, 3], {'0': 1}, [[0], 2, 4, 1, 3]])
def test_anything_else_is_wrong_not_an_error(client, cats):
    status, body = client('a', 'POST', '/level/1', cats=cats)
    assert (status, body['code']) == (400, 'CAT_PUZZLE_WRONG')


def test_everybody_gets_the_level_they_are_at_and_no_other(client):
    first = {'ok': True, 'level': 1, 'regions': db.START['1'], 'number': 1, 'of': 5}
    assert client('a', 'GET', '/level') == (200, first)
    for ahead in (10, db.FIRST, 999):                                      # later, a regular one, none at all
        assert client('a', 'POST', f'/level/{ahead}', cats=answer(db.PUZZLES.get(ahead, db.START['1'])))[0] == 400
    assert client.clear('a')['number'] == 2
    for _ in range(2):                                                     # sent again: same answer, one clear
        assert client('a', 'POST', '/level/1', cats=answer(db.START['1']))[1]['number'] == 2
    assert client('b', 'GET', '/level') == (200, first)
    assert [client.clear('a').get('of') for _ in range(4)] == [5, 5, 5, None]
    assert client('a', 'GET', '/level')[1] == {'ok': True, 'level': db.FIRST, 'regions': db.LEVELS[0], 'number': 1}


@pytest.mark.parametrize('now, opens', [
    ('2027-01-01T14:00', '2027-01-01T18:00'), ('2027-01-01T23:59', '2027-01-02T00:00'), ('2027-01-02T00:00', '2027-01-02T06:00'),
    ('2027-03-14T00:30', '2027-03-14T06:00'), ('2027-11-07T00:30', '2027-11-07T06:00')])      # a night of five hours, one of seven
def test_twenty_levels_every_six_hours(client, now, opens):
    client.now['ms'] = chicago(now)
    for _ in range(len(db.START) + 19):                                     # learning is free
        client.clear('a')
    client('a', 'POST', '/daily')
    client('a', 'POST', '/daily/clear', day='2027-01-01', cats=answer(client('a', 'GET', '/daily')[1]['regions']))
    used_up = {'ok': True, 'limit': 20, 'opens_at': chicago(opens)}
    assert client.clear('a') == client('a', 'GET', '/level')[1] == used_up
    after = db.FIRST + 20
    assert client('a', 'POST', f'/level/{after}', cats=answer(db.PUZZLES[after]))[0] == 400
    client.now['ms'] = chicago(opens) - 1
    assert client('a', 'GET', '/level')[1] == used_up
    client.now['ms'] += 1
    assert client('a', 'GET', '/level')[1]['level'] == after
    assert [client.clear('a').get('limit') for _ in range(20)] == [None] * 19 + [20]


def test_clears_of_earlier_releases_are_kept_and_say_how_far_somebody_is(client):
    keep('a', [*range(1, 31), *range(101, 111)])                           # 20 to learn with, 10 + 10 that count
    keep('b', [1, 2])
    assert client('a', 'GET', '/level')[1] == {'ok': True, 'level': db.FIRST + 20, 'regions': db.LEVELS[20], 'number': 21}
    assert client('a', 'POST', '/level/111', cats=[0]) == client('a', 'GET', '/level')     # a page from before: no clear, but it goes on
    assert client('b', 'GET', '/level')[1]['level'] == 10
    client.clear('a')
    board = client('b', 'GET', '/leaderboard/levels')[1]
    assert [(r['username'], r['cleared']) for r in board['rows']] == [('a', 21)] and board['me'] is None


def test_old_clears_use_up_the_twenty_too(client):
    keep('a', [*map(int, db.START), *range(101, 120)], at=client.now['ms'])
    assert client.clear('a')['limit'] == 20


def test_after_the_last_level_there_is_nothing_left(client):
    keep('a', db.PUZZLES)
    assert client('a', 'GET', '/level') == (200, {'ok': True})


def test_members_only(client):
    for method, path in [('GET', '/level'), ('POST', '/level/1'), ('POST', '/daily'), ('POST', '/daily/clear'), ('GET', '/leaderboard/daily')]:
        assert client('', method, path)[0] == 401


def test_daily_clock_starts_once_and_the_first_clear_stands(client):
    _, first = client('a', 'POST', '/daily')
    assert (first['day'], first['ms'], first['elapsed']) == ('2027-01-01', None, 0)
    assert client('a', 'GET', '/daily')[1]['day'] and client('b', 'GET', '/daily') == (200, {'ok': True})
    client.now['ms'] += 30_000
    _, again = client('a', 'POST', '/daily')
    assert (again['regions'], again['elapsed']) == (first['regions'], 30_000)

    cats = answer(first['regions'])
    assert client('a', 'POST', '/daily/clear', day=first['day'], cats=cats[::-1])[0] == 400
    client.now['ms'] += 12_345
    assert client('a', 'POST', '/daily/clear', day=first['day'], cats=cats)[1]['ms'] == 42_345
    client.now['ms'] += 60_000
    assert client('a', 'POST', '/daily/clear', day=first['day'], cats=cats)[1]['ms'] == 42_345


def test_daily_puzzles_of_the_days_around_the_release_stay():
    """Tiers 3 to 5 begin on 4 January 2027. Whoever opened one of the days before keeps that puzzle."""
    assert [db.daily_puzzle(f'2027-01-0{d}') for d in (1, 2, 3)] == [
        'BBBAAAABBBCCCCDDCCCEEDEEEEEEFFEEEEEFFEEEEEFFEEGGE',
        'DDACCCCDDACCCBDCCCCCBDDCCCCBFDCCCEEFDCCGGGFCCCGGG',
        'EECCCCAEEBCCCAEEECCCCDEEEECCDFFEEEEFFFFEEEGGFFFEE']


def test_daily_needs_an_opened_day_and_survives_midnight(client):
    _, day1 = client('a', 'POST', '/daily')
    cats = answer(day1['regions'])
    assert client('b', 'POST', '/daily/clear', day=day1['day'], cats=cats)[0] == 400      # never opened it
    for day in (None, 7, {'x': 1}, '2027-01-02'):
        assert client('a', 'POST', '/daily/clear', day=day, cats=cats)[0] == 400
    client.now.update(day='2027-01-02', ms=client.now['ms'] + 50_000)
    assert client('a', 'GET', '/daily') == (200, {'ok': True})      # a new day waits for Start
    assert client('a', 'POST', '/daily')[1]['regions'] != day1['regions']
    assert client('a', 'POST', '/daily/clear', day=day1['day'], cats=cats)[1]['ms'] == 50_000
    assert client('a', 'GET', '/leaderboard/daily')[1]['rows'] == []                      # yesterday's time is not today's


def test_daily_board_is_fastest_first(client):
    for user, took in [('a', 9_000), ('b', 5_000)]:
        regions = client(user, 'POST', '/daily')[1]['regions']
        client.now['ms'] += took
        client(user, 'POST', '/daily/clear', day='2027-01-01', cats=answer(regions))
    client('c', 'POST', '/daily')                                                          # opened, not cleared
    _, board = client('c', 'GET', '/leaderboard/daily')
    assert [(r['place'], r['username'], r['display_name'], r['ms']) for r in board['rows']] == [(1, 'b', 'B', 5_000), (2, 'a', 'A', 9_000)]
    assert board['me'] is None


def test_levels_board_ties_go_to_who_got_there_first_and_a_deleted_account_is_gone(client):
    for user in 'abc':
        keep(user, map(int, db.START))
    for user in 'abbac':
        client.now['ms'] += 1
        client.clear(user)
    _, board = client('a', 'GET', '/leaderboard/levels')
    assert [(r['username'], r['cleared']) for r in board['rows']] == [('b', 2), ('a', 2), ('c', 1)]
    assert board['me']['place'] == 2
    client('b', 'POST', '/daily')
    assert market_db.db_delete_user('b')
    assert [r['username'] for r in client('a', 'GET', '/leaderboard/levels')[1]['rows']] == ['a', 'c']
    with db.Session() as s:
        assert not s.query(db.CatClear).filter_by(username='b').count() + s.query(db.CatDaily).filter_by(username='b').count()
    assert client('a', 'GET', '/leaderboard/nope')[0] == 404
