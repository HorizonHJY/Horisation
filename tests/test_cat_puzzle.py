"""猫猫归位: the server checks the answer and keeps the clock; the first clear of a day stands.

The puzzles themselves (one solution each, harder and harder) are checked in
frontend/src/lib/__tests__/catPuzzle.test.js, next to the solver.
"""
import os
import sys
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
    now = {'ms': 1_000_000, 'day': '2027-01-01'}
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
    call.now = now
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
    status, body = client('a', 'POST', '/levels/1', cats=cats)
    assert (status, body['code']) == (400, 'CAT_PUZZLE_WRONG')


def test_a_cleared_level_counts_once_and_only_for_its_owner(client):
    assert client('a', 'GET', '/levels') == (200, {'ok': True, 'levels': db.LEVELS, 'cleared': []})
    for level in (1, 1, 100):
        assert client('a', 'POST', f'/levels/{level}', cats=answer(db.LEVELS[level - 1]))[0] == 200
    assert client('a', 'GET', '/levels')[1]['cleared'] == [1, 100]
    assert client('b', 'GET', '/levels')[1]['cleared'] == []
    assert client('a', 'POST', '/levels/0', cats=[])[0] == client('a', 'POST', '/levels/101', cats=[])[0] == 400


def test_members_only(client):
    for method, path in [('GET', '/levels'), ('POST', '/levels/1'), ('POST', '/daily'), ('POST', '/daily/clear'), ('GET', '/leaderboard/daily')]:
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
    for user, level in [('a', 1), ('b', 1), ('b', 2), ('a', 2), ('c', 3)]:
        client.now['ms'] += 1
        client(user, 'POST', f'/levels/{level}', cats=answer(db.LEVELS[level - 1]))
    _, board = client('a', 'GET', '/leaderboard/levels')
    assert [(r['username'], r['cleared']) for r in board['rows']] == [('b', 2), ('a', 2), ('c', 1)]
    assert board['me']['place'] == 2
    client('b', 'POST', '/daily')
    assert market_db.db_delete_user('b')
    assert [r['username'] for r in client('a', 'GET', '/leaderboard/levels')[1]['rows']] == ['a', 'c']
    with db.Session() as s:
        assert not s.query(db.CatClear).filter_by(username='b').count() + s.query(db.CatDaily).filter_by(username='b').count()
    assert client('a', 'GET', '/leaderboard/nope')[0] == 404
