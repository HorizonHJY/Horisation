"""Who's the Cat King: the rows, the cat heads, whole matches, people who
vanish, and above all what each player is and is not told.

Run:  python -m pytest tests/test_cat_king.py -q
The database is a temp SQLite file and the clock is passed in, so a whole
match takes no real time. The session check is faked.
"""

import json
import os
import random
import sys
import threading

import pytest
from flask import Flask
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Controller import auth_controller, ck_controller, ck_db   # noqa: E402
from Backend.Service import cat_king as rules                          # noqa: E402

T0 = 1_000_000.0
NAMES = ['ann', 'bo', 'cy', 'di', 'eve', 'fay', 'gus', 'hal', 'ivy', 'jo']


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
    monkeypatch.setattr(ck_db, 'engine', engine)
    monkeypatch.setattr(ck_db, 'Session', sessionmaker(bind=engine))
    ck_db.init_ck_db()
    yield engine
    engine.dispose()


def ok(answer):
    got, err = answer
    assert err is None, err
    return got


def lobby(n):
    names = NAMES[:n]
    code = ck_db.create_room(names[0], names[0].title(), now=T0)['code']
    for u in names[1:]:
        ok(ck_db.join_room(code, u, u.title(), now=T0))
    return code, names


def table(n, hands=None, rows=None):
    """A started match, with a known deal when one is given."""
    code, names = lobby(n)
    ok(ck_db.start_game(code, names[0], now=T0))
    if hands:
        edit(code, lambda m: m.update(hands=dict(zip(names, hands)), rows=rows))
    return code, names


def edit(code, change):
    with ck_db.Session() as s:
        room = s.get(ck_db.CKRoom, code)
        m = json.loads(room.match_json)
        change(m)
        room.match_json = json.dumps(m)
        s.commit()


def stored(code):
    with ck_db.Session() as s:
        return json.loads(s.get(ck_db.CKRoom, code).match_json)


def see(code, user, t):
    return ck_db.state(code, user, now=t)


# ── Cards and rows ───────────────────────────────────────────────────────────

def test_cat_heads_on_every_card():
    assert [rules.heads(c) for c in (1, 5, 10, 11, 15, 20, 55, 66, 99, 100, 104)] == [1, 2, 3, 5, 2, 3, 7, 5, 5, 3, 1]
    assert len(rules.CARDS) == 104 and rules.total(rules.CARDS) == 171


def test_a_card_joins_the_closest_lower_row():
    rows = [[12], [37], [43], [58]]
    assert [rules.row_for(rows, c) for c in (14, 38, 44, 61, 11)] == [0, 1, 2, 3, None]


def test_the_row_taken_for_you_has_the_fewest_cat_heads():
    assert rules.cheapest_row([[55], [1, 2, 3], [7, 8], [10]]) == 2
    assert rules.cheapest_row([[10], [1, 2, 3], [5, 8], [20]]) == 0


def test_the_table_plays_a_careful_card_for_someone_away():
    rows = [[10, 11, 12, 13, 14], [30], [50, 51], [90]]
    assert rules.careful_card(rows, [15, 33, 60, 91]) == 91      # lands right next to the 90
    assert rules.careful_card(rows, [15, 3]) == 3                # one row for 1 head... beats five cards


# ── One turn ─────────────────────────────────────────────────────────────────

HANDS = [[14] + list(range(70, 79)), [38] + list(range(80, 89)), [44, 2] + list(range(90, 98))]
ROWS = [[12], [37], [40, 41, 42, 43, 39 + 4], [58]]


def test_cards_walk_from_the_lowest_up_and_the_sixth_takes_the_row(db):
    code, (a, b, c) = table(3, HANDS, [[12], [37], [36, 39, 40, 41, 43], [58]])
    ok(ck_db.play_card(code, c, 44, now=T0 + 1))
    ok(ck_db.play_card(code, a, 14, now=T0 + 2))
    st = ok(ck_db.play_card(code, b, 38, now=T0 + 3))
    steps = st['match']['steps']
    assert [(x['user'], x['card'], x['row'], x['took']) for x in steps] == [
        (a, 14, 0, []), (b, 38, 1, []), (c, 44, 2, [36, 39, 40, 41, 43])]
    assert st['phase']['name'] == 'reveal' and st['match']['flip_at'] == T0 + 3 + rules.LEAD
    assert steps[0]['at'] == T0 + 3 + rules.LEAD + rules.FLIP
    assert steps[2]['at'] - steps[1]['at'] == pytest.approx(rules.STEP)
    assert st['match']['rows'] == [[12], [37], [36, 39, 40, 41, 43], [58]]      # as the turn found them
    after = see(code, a, st['phase']['ends_at'])
    assert after['phase']['name'] == 'choose' and after['match']['turn'] == 2
    assert after['match']['rows'] == [[12, 14], [37, 38], [44], [58]]
    assert after['match']['seats'][c] == {'picked': False, 'away': False, 'round': 1 + 1 + 3 + 1 + 1,
                                          'total': 7}
    assert 44 not in see(code, c, st['phase']['ends_at'])['me']['hand']


def low_card(now=T0 + 1):
    """cy's 2 is below every row; the other two are in."""
    code, names = table(3, HANDS, [[12], [37], [40, 41], [58]])
    for u, card in zip(names, (14, 38, 2)):
        st = ok(ck_db.play_card(code, u, card, now=now))
    return code, names, st['phase']['ends_at']


def test_a_card_below_every_row_takes_the_row_its_player_picks(db):
    code, (a, b, c), t = low_card()
    st = see(code, a, t)
    assert st['phase']['name'] == 'take' and st['match']['taker'] == c and st['match']['steps'] == []
    assert ck_db.take_row(code, a, 0, now=t + 1) == (None, 'WRONG_PHASE')
    for bad in (4, -1, True, '1', None):
        assert ck_db.take_row(code, c, bad, now=t + 1) == (None, 'BAD_REQUEST')
    st = ok(ck_db.take_row(code, c, 2, now=t + 2))
    assert [(x['card'], x['row'], x['took']) for x in st['match']['steps']] == [
        (2, 2, [40, 41]), (14, 0, []), (38, 1, [])]
    assert ck_db.take_row(code, c, 0, now=t + 2.1) == (None, 'WRONG_PHASE')      # a second tap
    after = see(code, c, st['phase']['ends_at'])
    assert after['match']['rows'] == [[12, 14], [37, 38], [2], [58]]
    assert after['match']['seats'][c]['round'] == 4


def test_a_row_nobody_chose_is_the_cheapest_one(db):
    code, (a, b, c), t = low_card()
    see(code, a, t)
    st = see(code, a, t + rules.TAKE + rules.GRACE)
    first = st['match']['steps'][0]
    assert (first['user'], first['row'], first['took'], first['auto']) == (c, 0, [12], True)


def test_a_face_down_card_can_be_swapped_until_the_last_one_is_in(db):
    code, (a, b, c) = table(3, HANDS, [[12], [37], [40], [58]])
    ok(ck_db.play_card(code, a, 14, now=T0 + 1))
    assert ok(ck_db.play_card(code, a, 70, now=T0 + 2))['me']['pick'] == 70
    assert ck_db.play_card(code, a, 38, now=T0 + 3) == (None, 'NOT_YOUR_CARD')
    assert ck_db.play_card(code, a, True, now=T0 + 3) == (None, 'NOT_YOUR_CARD')
    ok(ck_db.play_card(code, b, 38, now=T0 + 3))
    ok(ck_db.play_card(code, c, 44, now=T0 + 3))
    assert ck_db.play_card(code, a, 14, now=T0 + 3.1) == (None, 'WRONG_PHASE')


# ── What nobody else may see ─────────────────────────────────────────────────

def test_hands_and_face_down_cards_stay_with_their_owner(db):
    code, names = table(4)
    hands = stored(code)['hands']
    ok(ck_db.play_card(code, 'ann', hands['ann'][0], now=T0 + 1))
    for u in names + ['stranger']:
        st = see(code, u, T0 + 2)
        if u == 'stranger':
            assert st['match'] is None and st['me'] is None and not st['in_room']
            continue
        assert st['me']['hand'] == hands[u]
        assert st['match']['plays'] == [] and st['match']['steps'] == []
        assert {k: v['picked'] for k, v in st['match']['seats'].items()} == {x: x == 'ann' for x in names}
        assert st['me']['pick'] == (hands['ann'][0] if u == 'ann' else None)
        # No card of anybody else's hand anywhere in the answer.
        st.pop('me'), st.pop('now'), st.pop('settings'), st.pop('limits'), st.pop('phase')
        def numbers(x):
            if isinstance(x, dict):
                return [n for v in x.values() for n in numbers(v)]
            if isinstance(x, list):
                return [n for v in x for n in numbers(v)]
            return [x] if type(x) is int else []
        rows = [c for r in st['match'].pop('rows') for c in r]
        assert not set(rows) & {c for h in hands.values() for c in h}
        assert max(numbers(st)) <= 66      # seats, turn, goal: no room for a hand


def test_the_deal_has_no_card_twice_and_comes_from_the_system_source(db):
    assert isinstance(ck_db._rng, random.SystemRandom)
    code, _ = table(10)
    m = stored(code)
    dealt = [c for h in m['hands'].values() for c in h] + [c for r in m['rows'] for c in r]
    assert len(dealt) == len(set(dealt)) == 104


# ── Phones that vanish ───────────────────────────────────────────────────────

def test_a_locked_phone_is_played_for_and_stops_holding_the_table_up(db):
    code, (a, b) = table(2)
    t = T0
    for missed in (1, 2):
        ok(ck_db.play_card(code, a, see(code, a, t)['me']['hand'][-1], now=t + 1))
        assert see(code, a, t + 29)['phase']['name'] == 'choose'          # waiting for b
        st = see(code, a, t + 30 + rules.GRACE)
        assert len(st['match']['plays']) == 2 and st['match']['seats'][b]['away'] == (missed == 2)
        t = settle(code, a, st['phase']['ends_at'])
    st = ok(ck_db.play_card(code, a, see(code, a, t)['me']['hand'][-1], now=t + 1))
    assert len(st['match']['plays']) == 2                                 # no longer waited for
    t = settle(code, a, t + 1)
    assert see(code, b, t)['me']['away'] and len(see(code, b, t)['me']['hand']) == 7
    assert ok(ck_db.come_back(code, b, now=t))['me']['away'] is False
    st = ok(ck_db.play_card(code, a, see(code, a, t)['me']['hand'][0], now=t + 1))
    assert st['phase']['name'] == 'choose'                                # waited for again


def settle(code, user, t):
    """The next moment somebody has to pick a card (or the round is over)."""
    while True:
        st = see(code, user, t)
        if st['phase']['name'] in ('choose', 'round', 'over'):
            return t
        t = st['phase']['ends_at'] + rules.GRACE


def test_walking_out_mid_match_closes_the_turn_and_a_reload_comes_back(db):
    code, (a, b, c) = table(3)
    for u in (a, b):
        ok(ck_db.play_card(code, u, stored(code)['hands'][u][-1], now=T0 + 1))
    assert ck_db.leave_room(code, c, now=T0 + 2) is True
    st = see(code, a, T0 + 2)
    assert st['phase']['name'] == 'reveal' and st['match']['seats'][c]['away']
    back = ok(ck_db.join_room(code, c, 'Cy', now=T0 + 3))
    assert back['in_room'] and back['me']['away'] is False and len(back['me']['hand']) == 9
    assert ck_db.join_room(code, 'zed', 'Zed', now=T0 + 3) == (None, 'GAME_STARTED')


def test_leaving_while_the_table_waits_for_your_row(db):
    code, (a, b, c), t = low_card()
    assert see(code, a, t)['match']['taker'] == c
    assert ck_db.leave_room(code, c, now=t + 1)
    assert see(code, a, t + 1)['phase']['name'] == 'reveal'


def test_with_every_phone_in_a_pocket_the_table_waits(db):
    code, (a, b) = table(2)
    st = see(code, a, T0 + 86000)
    assert st['match']['turn'] == 1 and st['phase']['name'] == 'reveal'
    assert st['phase']['starts_at'] == T0 + 86000


# ── Whole matches ────────────────────────────────────────────────────────────

def play_out(code, names, seed, goal=66):
    """Everybody plays at random to the end. Every state on the way is checked
    against a second, plainer reading of the rules."""
    rng, t, heads = random.Random(seed), T0, {u: 0 for u in names}
    while True:
        st = see(code, names[0], t)
        name = st['phase']['name']
        if name == 'over':
            return st, heads
        if name == 'round':
            assert ck_db.next_round(code, names[1], now=t) == (None, 'HOST_ONLY')
            ok(ck_db.next_round(code, names[0], now=t))
        elif name == 'choose':
            rows = [list(r) for r in st['match']['rows']]
            on_table = [c for r in rows for c in r] + [c for h in stored(code)['hands'].values() for c in h]
            assert len(on_table) == len(set(on_table))
            picks = {}
            for u in rng.sample(names, len(names)):
                picks[u] = rng.choice(see(code, u, t)['me']['hand'])
                ok(ck_db.play_card(code, u, picks[u], now=t + 1))
            t += 1
            for u, card in sorted(picks.items(), key=lambda p: p[1]):       # the plain reading
                ends = [r[-1] for r in rows]
                if card < min(ends):
                    t = see(code, u, t)['phase']['ends_at']
                    assert see(code, u, t)['match']['taker'] == u
                    i = rng.randrange(4)
                    ok(ck_db.take_row(code, u, i, now=t))
                else:
                    i = ends.index(max(e for e in ends if e < card))
                if card < min(ends) or len(rows[i]) == 5:
                    heads[u] += sum(rules.heads(c) for c in rows[i])
                    rows[i] = []
                rows[i].append(card)
            t = see(code, names[0], t)['phase']['ends_at']
            st = see(code, names[0], t)
            assert {u: x['total'] for u, x in st['match']['seats'].items()} == heads
            if st['phase']['name'] == 'choose':
                assert st['match']['rows'] == rows
        else:
            t = st['phase']['ends_at']


@pytest.mark.parametrize('n', [2, 3, 6, 10])
def test_a_whole_match(db, n):
    code, names = table(n)
    st, heads = play_out(code, names, seed=n)
    assert max(heads.values()) >= 66
    assert st['match']['winners'] == [u for u in names if heads[u] == min(heads.values())]
    assert all(sum(r[u] for r in st['match']['history']) == heads[u] for u in names)
    assert max(sum(r[u] for r in st['match']['history'][:-1]) for u in names) < 66
    assert see(code, names[0], T0 + 9e6)['phase'] == st['phase']          # the result stays
    again = ok(ck_db.play_again(code, names[0], now=T0))
    assert again['status'] == 'lobby' and len(again['players']) == n
    st = ok(ck_db.start_game(code, names[0], now=T0))
    assert st['round'] == 2 and all(x['total'] == 0 for x in st['match']['seats'].values())


def test_once_more_goes_without_those_who_left_and_an_absent_host_hands_over(db):
    code, names = table(3)
    edit(code, lambda m: m.update(turn=10, scores={u: 70 for u in names},
                                  hands={u: m['hands'][u][:1] for u in names}))
    assert ck_db.play_again(code, 'ann', now=T0) == (None, 'WRONG_PHASE')
    ck_db.leave_room(code, 'ann', now=T0)
    for u in ('bo', 'cy'):
        ok(ck_db.play_card(code, u, stored(code)['hands'][u][0], now=T0 + 1))
    t = settle_over(code)
    st = see(code, 'bo', t)
    assert st['phase']['name'] == 'over' and st['host'] == 'bo'
    again = ok(ck_db.play_again(code, 'bo', now=t))
    assert [p['username'] for p in again['players']] == ['bo', 'cy']


def test_when_the_hosts_phone_is_gone_the_result_page_is_not_a_dead_end(db):
    code, names = table(3)
    edit(code, lambda m: m.update(turn=10, scores={u: 70 for u in names},
                                  hands={u: m['hands'][u][:1] for u in names}))
    for u in names:
        ok(ck_db.play_card(code, u, stored(code)['hands'][u][0], now=T0 + 1))
    t = settle_over(code)
    opens = see(code, 'bo', t)['match']['again_at']
    assert opens == see(code, 'bo', t)['phase']['starts_at'] + rules.ROUND_PAUSE
    assert ck_db.play_again(code, 'bo', now=opens - 1) == (None, 'HOST_ONLY')
    assert ck_db.play_again(code, 'stranger', now=opens + 1) == (None, 'HOST_ONLY')
    again = ok(ck_db.play_again(code, 'bo', now=opens + 1))
    assert again['status'] == 'lobby' and again['host'] == 'bo' and len(again['players']) == 3
    for late in ('cy', 'ann'):                                            # tapped the same button a moment later
        assert ok(ck_db.play_again(code, late, now=opens + 1.5))['host'] == 'bo'


def test_two_players_open_the_waiting_room_at_the_same_moment(db, monkeypatch):
    code, names = table(3)
    edit(code, lambda m: m.update(turn=10, scores={u: 70 for u in names},
                                  hands={u: m['hands'][u][:1] for u in names}))
    for u in names:
        ok(ck_db.play_card(code, u, stored(code)['hands'][u][0], now=T0 + 1))
    opens = see(code, 'bo', settle_over(code))['match']['again_at']
    reopen = ck_db._rooms.reopen

    def cy_first(*args):
        monkeypatch.setattr(ck_db._rooms, 'reopen', reopen)
        assert ok(ck_db.play_again(code, 'cy', now=opens + 1))['host'] == 'cy'
        return reopen(*args)
    monkeypatch.setattr(ck_db._rooms, 'reopen', cy_first)
    again = ok(ck_db.play_again(code, 'bo', now=opens + 1))
    assert again['status'] == 'lobby' and again['host'] == 'cy'


def test_a_tap_that_arrives_late_does_not_count_for_the_next_turn(db):
    code, (a, b) = table(2)
    see(code, a, T0 + 32)
    t = see(code, a, T0 + 32)['phase']['ends_at']
    while see(code, a, t)['phase']['name'] != 'choose':
        t = see(code, a, t)['phase']['ends_at'] + rules.GRACE
    card = see(code, a, t)['me']['hand'][0]
    assert ck_db.play_card(code, a, card, now=t, at=[1, 1]) == (None, 'WRONG_PHASE')
    assert ok(ck_db.play_card(code, a, card, now=t, at=[1, 2]))['me']['pick'] == card


def settle_over(code):
    t = T0 + 1
    while see(code, 'bo', t)['phase']['name'] != 'over':
        t = see(code, 'bo', t)['phase']['ends_at'] + rules.GRACE
    return t


# ── Ten phones in the same second ────────────────────────────────────────────

def test_ten_picks_at_once_close_the_turn_once(db):
    code, names = table(10)
    hands = stored(code)['hands']
    gate, errors = threading.Barrier(10), []

    def go(u):
        gate.wait()
        errors.append(ck_db.play_card(code, u, hands[u][0], now=T0 + 1)[1])
    threads = [threading.Thread(target=go, args=(u,)) for u in names]
    [x.start() for x in threads], [x.join() for x in threads]
    assert errors == [None] * 10
    m = stored(code)
    assert m['stage'] == 'reveal' and sorted(c for _, c in m['picks'].items()) == sorted(hands[u][0] for u in names)
    assert all(len(h) == 9 for h in m['hands'].values())


def test_ten_phones_asking_when_the_time_is_up_move_it_on_once(db):
    code, names = table(10)
    gate, turns = threading.Barrier(10), []

    def go(u):
        gate.wait()
        turns.append(see(code, u, T0 + 31)['match']['plays'])
    threads = [threading.Thread(target=go, args=(u,)) for u in names]
    [x.start() for x in threads], [x.join() for x in threads]
    assert len(turns) == 10 and all(p == turns[0] and len(p) == 10 for p in turns)
    assert all(v == 1 for v in stored(code)['missed'].values())


# ── HTTP ─────────────────────────────────────────────────────────────────────

def test_the_routes(db, monkeypatch):
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda tok: {'username': tok, 'display_name': tok.title()})
    app = Flask(__name__)
    app.secret_key = 't'
    app.register_blueprint(ck_controller.ck_bp)

    def call(user, method, path='', body=None):
        http = app.test_client()
        if user:
            with http.session_transaction() as s:
                s['session_token'] = user
        r = http.open(f'/api/cat-king/rooms{path}', method=method, json=body)
        return r.status_code, r.get_json()
    assert call(None, 'POST')[0] == 401
    status, d = call('ann', 'POST')
    code = d['room']['code']
    assert status == 201 and d['room']['players'][0]['display_name'] == 'Ann'
    assert call('ann', 'POST', f'/{code}/start')[1]['code'] == 'NEED_PLAYERS'
    assert call('bo', 'POST', f'/{code.lower()}/join')[0] == 200
    assert call('bo', 'POST', f'/{code}/seat', {'seat': 7})[1]['room']['players'][1]['seat'] == 7
    assert call('bo', 'POST', f'/{code}/start')[1]['code'] == 'HOST_ONLY'
    assert call('ann', 'POST', f'/{code}/settings', {'turn': 60, 'goal': 33})[1]['room']['settings'] == {'turn': 60, 'goal': 33}
    assert call('ann', 'POST', f'/{code}/settings', {'turn': 61})[1]['code'] == 'BAD_SETTINGS'
    d = call('ann', 'POST', f'/{code}/start')[1]
    card = d['room']['me']['hand'][0]
    assert d['room']['match']['goal'] == 33
    assert call('ann', 'POST', f'/{code}/play', {'card': card, 'round': 1, 'turn': 1})[1]['room']['me']['pick'] == card
    assert call('ann', 'POST', f'/{code}/play', {'card': 'x', 'round': 1, 'turn': 1})[1]['code'] == 'NOT_YOUR_CARD'
    assert call('ann', 'POST', f'/{code}/play', [1])[1]['code'] == 'WRONG_PHASE'
    assert call('cy', 'POST', f'/{code}/play', {'card': card})[:1] == (403,)
    assert call('ann', 'POST', f'/{code}/take', {'row': 1})[1]['code'] == 'WRONG_PHASE'
    assert call('ann', 'POST', f'/{code}/next')[1]['room']['match']['turn'] == 1        # nothing to skip
    assert call('bo', 'POST', f'/{code}/leave')[1] == {'ok': True}
    assert call('bo', 'POST', f'/{code}/back')[1]['room']['me']['away'] is False
    assert call('ann', 'GET', '/NOPE22')[0] == 404
