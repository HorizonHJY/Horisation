"""Cheese Thief: the deal, the six hours, accomplices, the vote, and above all
what each player is and is not told.

Run:  python -m pytest tests/test_cheese_thief.py -q
The database is a temp SQLite file and the clock is passed in, so a whole
round takes no real time. The session check is faked.
"""

import json
import os
import sys
import threading

import pytest
from flask import Flask
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

from Backend.Controller import auth_controller, ct_controller, ct_db   # noqa: E402
from Backend.Service import cheese_thief as rules                      # noqa: E402
import ct_simulate                                                     # noqa: E402

T0 = 1_000_000.0
NAMES = ['ann', 'bo', 'cy', 'di', 'eve', 'fay', 'gus', 'hal']


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
    monkeypatch.setattr(ct_db, 'engine', engine)
    monkeypatch.setattr(ct_db, 'Session', sessionmaker(bind=engine))
    ct_db.init_ct_db()
    yield engine
    engine.dispose()


def lobby(n):
    names = NAMES[:n]
    code = ct_db.create_room(names[0], names[0].title(), now=T0)['code']
    for u in names[1:]:
        _, err = ct_db.join_room(code, u, u.title(), now=T0)
        assert err is None
    return code, names


def rig(code, thief, dice, fallback=None):
    """Replace the random deal with a known one."""
    with ct_db.Session() as s:
        room = s.get(ct_db.CTRoom, code)
        room.thief = thief
        others = [u for u in dice if u != thief]
        room.fallback_json = json.dumps(fallback if fallback is not None else others)
        for p in s.query(ct_db.CTPlayer).filter_by(room_code=code).all():
            ds = dice[p.username]
            ds = ds if isinstance(ds, (list, tuple)) else [ds]
            p.die1, p.die2 = ds[0], (ds[1] if len(ds) > 1 else None)
        s.commit()


def game(n, thief, dice, fallback=None):
    """A started round with a rigged deal. `dice` is a list in seat order."""
    code, names = lobby(n)
    _, err = ct_db.start_game(code, names[0], now=T0)
    assert err is None
    rig(code, thief, dict(zip(names, dice)), fallback)
    return code, names


def when(code, name, hour=None, into=1.0):
    """A moment `into` seconds inside the named phase of the fixed schedule."""
    with ct_db.Session() as s:
        room = s.get(ct_db.CTRoom, code)
        segs = rules.schedule(room.n_players, json.loads(room.durations_json))
    for seg in segs:
        if seg['name'] == name and seg['hour'] == hour:
            return T0 + seg['start'] + into
    raise AssertionError(f'no phase {name} {hour}')


def vote_time(code):
    with ct_db.Session() as s:
        room = s.get(ct_db.CTRoom, code)
        segs = rules.schedule(room.n_players, json.loads(room.durations_json))
    return T0 + segs[-1]['end'] + 1


def see(code, user, now):
    return ct_db.state(code, user, now=now)


# ── The clock ────────────────────────────────────────────────────────────────

def test_schedule_skips_the_pick_for_four_and_keeps_it_from_five():
    d = rules.durations()
    four = [(s['name'], s['hour']) for s in rules.schedule(4, d)]
    five = [(s['name'], s['hour']) for s in rules.schedule(5, d)]
    hours = [('night', h) for h in range(1, 7)]
    assert four == [('prep', None), ('role', None), *hours, ('recheck', None), ('discuss', None)]
    assert five == [('prep', None), ('role', None), *hours, ('pick', None), ('recheck', None), ('discuss', None)]
    assert d['role'] == 15 and d['hour'] == 10 and d['pick'] == 12 and d['recheck'] == 8
    assert d['discuss'] == 180 and d['vote'] == 30


def test_phase_follows_the_server_clock_alone():
    d = rules.durations()
    at = lambda t, **kw: rules.phase_at(5, d, T0, T0 + t, **kw)   # noqa: E731
    assert at(0)['name'] == 'prep'
    assert at(d['prep'])['name'] == 'role'
    first = d['prep'] + d['role']
    for h in range(1, 7):
        ph = at(first + (h - 1) * d['hour'])
        assert (ph['name'], ph['hour']) == ('night', h)
        assert ph['ends_at'] - ph['starts_at'] == d['hour']
        assert at(first + h * d['hour'] - 0.01)['hour'] == h
    after_night = first + 6 * d['hour']
    assert at(after_night)['name'] == 'pick'
    assert at(after_night + d['pick'])['name'] == 'recheck'
    talk = after_night + d['pick'] + d['recheck']
    assert at(talk)['name'] == 'discuss'
    assert at(talk + d['discuss'] - 0.01)['name'] == 'discuss'
    assert at(talk + d['discuss'])['name'] == 'vote'
    assert at(talk + d['discuss'] + d['vote'] - 0.01)['name'] == 'vote'
    assert at(talk + d['discuss'] + d['vote'])['name'] == 'result'
    assert at(10 ** 7)['name'] == 'result'


def test_early_vote_and_early_result_only_move_boundaries_earlier():
    d = rules.durations()
    talk = sum(s['end'] - s['start'] for s in rules.schedule(6, d)[:-1])
    at = lambda t, **kw: rules.phase_at(6, d, T0, T0 + t, **kw)   # noqa: E731
    early = T0 + talk + 20
    assert at(talk + 19, vote_at=early)['name'] == 'discuss'
    assert at(talk + 19, vote_at=early)['ends_at'] == early
    assert at(talk + 20, vote_at=early)['name'] == 'vote'
    assert at(talk + 20 + d['vote'], vote_at=early)['name'] == 'result'
    assert at(talk + 25, vote_at=early, result_at=early + 4)['name'] == 'result'
    # a vote_at later than the natural end changes nothing
    assert at(talk + d['discuss'] + 1, vote_at=T0 + 10 ** 6)['name'] == 'vote'


def test_discussion_length_is_clamped():
    assert rules.durations(5)['discuss'] == rules.DISCUSS_MIN
    assert rules.durations(99999)['discuss'] == rules.DISCUSS_MAX
    assert rules.durations(120)['discuss'] == 120


# ── Waiting room and the deal ────────────────────────────────────────────────

def test_start_needs_four_and_the_host(db):
    code, names = lobby(3)
    assert ct_db.start_game(code, names[0], now=T0) == (None, 'NEED_PLAYERS')
    ct_db.join_room(code, 'di', 'Di', now=T0)
    assert ct_db.start_game(code, 'bo', now=T0) == (None, 'HOST_ONLY')
    st, err = ct_db.start_game(code, names[0], now=T0)
    assert err is None and st['status'] == 'playing' and st['round'] == 1


def test_room_holds_eight_and_closes_at_the_start(db):
    code, _ = lobby(8)
    assert ct_db.join_room(code, 'ninth', 'Ninth', now=T0) == (None, 'ROOM_FULL')
    ct_db.start_game(code, 'ann', now=T0)
    assert ct_db.join_room(code, 'late', 'Late', now=T0 + 1) == (None, 'GAME_STARTED')
    back, err = ct_db.join_room(code, 'bo', 'Bo', now=T0 + 40)       # a reload mid-round
    assert err is None and back['phase']['name'] == 'night' and len(back['players']) == 8
    assert ct_db.leave_room(code, 'bo') is False                     # no walking out mid-round


def test_unknown_room(db):
    assert ct_db.state('NOPE22', 'ann') is None
    assert ct_db.join_room('NOPE22', 'ann', 'Ann') == (None, 'ROOM_NOT_FOUND')


@pytest.mark.parametrize('n', [4, 5, 6, 7, 8])
def test_deal_has_one_thief_and_the_right_dice(db, n):
    for _ in range(12):
        code, names = lobby(n)
        ct_db.start_game(code, names[0], now=T0)
        with ct_db.Session() as s:
            room = s.get(ct_db.CTRoom, code)
            rows = s.query(ct_db.CTPlayer).filter_by(room_code=code).all()
            assert room.thief in names and room.n_players == n
            assert sorted(json.loads(room.fallback_json)) == sorted(u for u in names if u != room.thief)
            for p in rows:
                assert 1 <= p.die1 <= 6
                assert (p.die2 is not None) == (n == 4)
                if n == 4:
                    assert 1 <= p.die2 <= 6


def test_randomness_comes_from_the_system_source():
    import random
    assert isinstance(ct_db._rng, random.SystemRandom)


def test_leaving_the_waiting_room_hands_the_host_on_and_empties_out(db):
    code, _ = lobby(2)
    assert ct_db.leave_room(code, 'ann') is True
    assert ct_db.state(code, 'bo', now=T0)['host'] == 'bo'
    assert ct_db.leave_room(code, 'bo') is True
    assert ct_db.state(code, 'bo', now=T0) is None


def test_old_rooms_go_when_a_new_one_is_made(db):
    from datetime import datetime, timedelta, timezone
    code, _ = lobby(4)
    fresh, _ = lobby(4)
    with ct_db.Session() as s:
        s.get(ct_db.CTRoom, code).updated_at = datetime.now(timezone.utc) - timedelta(hours=25)
        s.commit()
    ct_db.create_room('zed', 'Zed', now=T0)
    assert ct_db.state(code, 'ann', now=T0) is None
    assert ct_db.state(fresh, 'ann', now=T0) is not None
    with ct_db.Session() as s:
        assert s.query(ct_db.CTPlayer).filter_by(room_code=code).count() == 0


# ── The night: who is up, where the cheese is ────────────────────────────────

def test_asleep_players_are_told_nothing_at_all(db):
    code, _ = game(5, 'ann', [3, 3, 1, 5, 6])
    for hour in range(1, 7):
        now = when(code, 'night', hour)
        for user, die in zip(NAMES[:5], [3, 3, 1, 5, 6]):
            me = see(code, user, now)['me']
            assert (me == {'awake': False}) == (die != hour)


def test_cheese_is_there_then_taken_in_the_thiefs_hour_then_gone(db):
    #            thief  witness early late  late
    code, _ = game(5, 'ann', [3, 3, 1, 5, 5])
    early = see(code, 'cy', when(code, 'night', 1))['me']
    assert early['cheese'] == 'here' and early['taken_by'] is None and early['others'] == []
    witness = see(code, 'bo', when(code, 'night', 3))['me']
    assert witness['cheese'] == 'taken' and witness['taken_by'] == 'ann' and witness['others'] == ['ann']
    thief = see(code, 'ann', when(code, 'night', 3))['me']
    assert thief['cheese'] == 'taken' and thief['others'] == ['bo'] and thief['can_peek'] is False
    for late in ('di', 'eve'):
        me = see(code, late, when(code, 'night', 5))['me']
        assert me['cheese'] == 'gone' and me['taken_by'] is None
        assert me['others'] == [u for u in ('di', 'eve') if u != late]
    assert see(code, 'bo', when(code, 'night', 4))['me'] == {'awake': False}
    result = see(code, 'ann', 10 ** 8)['result']
    assert [r['hour'] for r in result['night'] if r['cheese_taken']] == [3]


def test_four_players_thief_takes_it_at_the_earlier_die(db):
    code, _ = game(4, 'ann', [[5, 2], [2, 6], [5, 5], [1, 3]])
    assert see(code, 'ann', when(code, 'role'))['me'] == {'role': 'thief', 'dice': [5, 2]}
    at2 = see(code, 'bo', when(code, 'night', 2))['me']
    assert at2['cheese'] == 'taken' and at2['taken_by'] == 'ann' and at2['others'] == ['ann']
    at5 = see(code, 'cy', when(code, 'night', 5))['me']          # the thief is up again, cheese long gone
    assert at5['cheese'] == 'gone' and at5['taken_by'] is None and at5['others'] == ['ann']
    assert see(code, 'ann', when(code, 'night', 5))['me']['cheese'] == 'gone'
    assert see(code, 'di', when(code, 'night', 1))['me']['cheese'] == 'here'
    result = see(code, 'ann', 10 ** 8)['result']
    assert result['thief_hour'] == 2
    assert [r['awake'] for r in result['night']] == [['di'], ['ann', 'bo'], ['di'], [], ['ann', 'cy'], ['bo']]


def test_a_double_wakes_once(db):
    code, _ = game(4, 'bo', [[4, 4], [6, 6], [1, 2], [3, 5]])
    hours_up = [h for h in range(1, 7) if see(code, 'ann', when(code, 'night', h))['me']['awake']]
    assert hours_up == [4]
    memo = see(code, 'ann', when(code, 'discuss'))['me']['memo']
    assert [n['hour'] for n in memo['night']] == [4]
    assert see(code, 'bo', when(code, 'night', 6))['me']['cheese'] == 'taken'


# ── Peeking ──────────────────────────────────────────────────────────────────

def test_alone_and_awake_may_peek_once_and_only_once(db):
    code, _ = game(5, 'ann', [3, 3, 1, 5, 6])
    now = when(code, 'night', 1)
    assert see(code, 'cy', now)['me']['can_peek'] is True
    out, err = ct_db.night_tap(code, 'cy', 1, 'di', now=now)
    assert err is None and out == {'peek': {'target': 'di', 'die': 5}}
    again, err = ct_db.night_tap(code, 'cy', 1, 'ann', now=now + 2)      # tries for a second die
    assert err is None and again == out
    assert see(code, 'cy', now + 3)['me']['peek'] == {'target': 'di', 'die': 5}
    memo = see(code, 'cy', when(code, 'discuss'))['me']['memo']
    assert memo['night'][0]['peek'] == {'target': 'di', 'die': 5}
    result = see(code, 'cy', 10 ** 8)['result']
    assert result['night'][0]['peek'] == {'by': 'cy', 'target': 'di', 'die': 5}
    assert all(r['peek'] is None for r in result['night'][1:])


def test_no_peek_with_company_for_the_thief_or_at_four(db):
    code, _ = game(5, 'ann', [3, 3, 1, 5, 5])
    # two sleepyheads up together
    now = when(code, 'night', 5)
    assert see(code, 'di', now)['me']['can_peek'] is False
    assert ct_db.night_tap(code, 'di', 5, 'cy', now=now) == ({'peek': None}, None)
    # a sleepyhead up with the thief
    now = when(code, 'night', 3)
    assert ct_db.night_tap(code, 'bo', 3, 'cy', now=now) == ({'peek': None}, None)
    assert ct_db.night_tap(code, 'ann', 3, 'cy', now=now) == ({'peek': None}, None)
    # asleep
    assert ct_db.night_tap(code, 'cy', 3, 'ann', now=now) == ({'peek': None}, None)
    with ct_db.Session() as s:
        assert all(p.peek_target is None for p in s.query(ct_db.CTPlayer).filter_by(room_code=code))

    code, _ = game(6, 'ann', [2, 4, 4, 5, 6, 1])       # the thief alone in their hour
    now = when(code, 'night', 2)
    assert see(code, 'ann', now)['me']['can_peek'] is False
    assert ct_db.night_tap(code, 'ann', 2, 'bo', now=now) == ({'peek': None}, None)

    code, _ = game(4, 'ann', [[5, 2], [2, 6], [5, 5], [1, 3]])   # four: nobody peeks, even alone
    now = when(code, 'night', 1)
    assert see(code, 'di', now)['me']['can_peek'] is False
    assert ct_db.night_tap(code, 'di', 1, 'bo', now=now) == ({'peek': None}, None)
    assert see(code, 'di', 10 ** 8)['result']['night'][0]['peek'] is None


def test_peek_only_in_its_own_hour_and_never_at_yourself(db):
    code, _ = game(5, 'ann', [3, 3, 1, 5, 6])
    assert ct_db.night_tap(code, 'cy', 1, 'di', now=when(code, 'role')) == (None, 'WRONG_PHASE')
    assert ct_db.night_tap(code, 'cy', 1, 'di', now=when(code, 'night', 2)) == (None, 'WRONG_PHASE')
    assert ct_db.night_tap(code, 'cy', 2, 'di', now=when(code, 'night', 1)) == (None, 'WRONG_PHASE')
    assert ct_db.night_tap(code, 'cy', 1, 'cy', now=when(code, 'night', 1)) == (None, 'BAD_TARGET')
    assert ct_db.night_tap(code, 'cy', 1, 'nobody', now=when(code, 'night', 1)) == (None, 'BAD_TARGET')
    assert ct_db.night_tap(code, 'cy', 1, 'di', now=when(code, 'discuss')) == (None, 'WRONG_PHASE')
    assert ct_db.night_tap(code, 'stranger', 1, 'di', now=when(code, 'night', 1)) == (None, 'NOT_IN_ROOM')
    assert see(code, 'cy', when(code, 'discuss'))['me']['memo']['night'][0]['peek'] is None


# ── Accomplices, by table size ───────────────────────────────────────────────

def second_look(code, names):
    now = when(code, 'recheck')
    return {u: see(code, u, now)['me'] for u in names}


def test_four_players_have_no_accomplice_and_no_pick_phase(db):
    code, names = game(4, 'ann', [[5, 2], [2, 6], [5, 5], [1, 3]])
    looks = second_look(code, names)
    assert [looks[u]['role'] for u in names] == ['thief', 'sleepy', 'sleepy', 'sleepy']
    assert all(looks[u]['know'] == {'thief': None, 'accomplices': []} for u in names)
    assert ct_db.pick(code, 'ann', ['bo'], now=when(code, 'recheck')) == (None, 'WRONG_PHASE')
    result = see(code, 'ann', 10 ** 8)['result']
    assert result['accomplices'] == [] and result['accomplice_how'] == 'none'


def test_five_nobody_saw_means_no_accomplice(db):
    code, names = game(5, 'ann', [3, 1, 1, 5, 6])
    mine = see(code, 'ann', when(code, 'pick'))['me']
    assert mine == {'choose': 0, 'candidates': [], 'picked': None, 'witnesses': []}
    assert ct_db.pick(code, 'ann', ['bo'], now=when(code, 'pick')) == ({'picked': None}, None)
    looks = second_look(code, names)
    assert [looks[u]['role'] for u in names].count('accomplice') == 0
    assert see(code, 'ann', 10 ** 8)['result']['accomplice_how'] == 'none'


def test_five_a_single_witness_becomes_the_accomplice(db):
    code, names = game(5, 'ann', [3, 3, 1, 5, 6])
    mine = see(code, 'ann', when(code, 'pick'))['me']
    assert mine['choose'] == 0 and mine['witnesses'] == ['bo']
    looks = second_look(code, names)
    assert looks['bo'] == {'role': 'accomplice', 'know': {'thief': 'ann', 'accomplices': []}, 'dice': [3]}
    assert looks['ann']['know'] == {'thief': None, 'accomplices': ['bo']}
    assert see(code, 'ann', 10 ** 8)['result']['accomplice_how'] == 'witness'


def test_five_several_witnesses_the_thief_picks_one_of_them(db):
    code, names = game(5, 'ann', [3, 3, 3, 5, 6])
    now = when(code, 'pick')
    mine = see(code, 'ann', now)['me']
    assert mine['choose'] == 1 and mine['candidates'] == ['bo', 'cy'] and mine['picked'] is None
    assert ct_db.pick(code, 'ann', ['di'], now=now) == (None, 'BAD_TARGET')       # did not see it
    assert ct_db.pick(code, 'ann', ['bo', 'cy'], now=now) == (None, 'BAD_TARGET')
    assert ct_db.pick(code, 'ann', ['cy'], now=now) == ({'picked': ['cy']}, None)
    assert ct_db.pick(code, 'ann', ['bo'], now=now + 1) == ({'picked': ['cy']}, None)   # first stands
    assert see(code, 'ann', now + 2)['me']['picked'] == ['cy']
    looks = second_look(code, names)
    assert looks['cy']['role'] == 'accomplice' and looks['cy']['know']['thief'] == 'ann'
    assert looks['bo'] == {'role': 'sleepy', 'know': {'thief': None, 'accomplices': []}, 'dice': [3]}
    assert see(code, 'ann', 10 ** 8)['result']['accomplice_how'] == 'chosen'


def test_five_time_runs_out_and_the_server_picks_among_witnesses(db):
    code, names = game(5, 'ann', [3, 3, 3, 5, 6], fallback=['di', 'cy', 'eve', 'bo'])
    looks = second_look(code, names)
    assert looks['cy']['role'] == 'accomplice' and looks['bo']['role'] == 'sleepy'
    assert second_look(code, names) == looks                      # the same on every read
    result = see(code, 'ann', 10 ** 8)['result']
    assert result['accomplices'] == ['cy'] and result['accomplice_how'] == 'random'
    assert ct_db.pick(code, 'ann', ['bo'], now=when(code, 'recheck')) == (None, 'WRONG_PHASE')


def test_six_the_thief_picks_one_and_they_know_each_other(db):
    code, names = game(6, 'ann', [2, 4, 4, 5, 6, 1])
    now = when(code, 'pick')
    mine = see(code, 'ann', now)['me']
    assert mine['choose'] == 1 and mine['candidates'] == names[1:] and mine['witnesses'] is None
    assert ct_db.pick(code, 'ann', ['ann'], now=now) == (None, 'BAD_TARGET')
    assert ct_db.pick(code, 'bo', ['cy'], now=now) == ({'picked': None}, None)     # a decoy tap
    assert ct_db.pick(code, 'ann', ['eve'], now=now) == ({'picked': ['eve']}, None)
    looks = second_look(code, names)
    assert looks['eve']['role'] == 'accomplice' and looks['eve']['know'] == {'thief': 'ann', 'accomplices': []}
    assert looks['ann']['know'] == {'thief': None, 'accomplices': ['eve']}
    assert [looks[u]['role'] for u in names].count('sleepy') == 4


def test_seven_two_accomplices_know_each_other_but_not_the_thief(db):
    code, names = game(7, 'ann', [2, 4, 4, 5, 6, 1, 3])
    now = when(code, 'pick')
    assert see(code, 'ann', now)['me']['choose'] == 2
    assert ct_db.pick(code, 'ann', ['bo'], now=now) == (None, 'BAD_TARGET')
    assert ct_db.pick(code, 'ann', ['bo', 'bo'], now=now) == (None, 'BAD_TARGET')
    assert ct_db.pick(code, 'ann', ['bo', 'gus'], now=now) == ({'picked': ['bo', 'gus']}, None)
    looks = second_look(code, names)
    assert looks['bo']['know'] == {'thief': None, 'accomplices': ['gus']}
    assert looks['gus']['know'] == {'thief': None, 'accomplices': ['bo']}
    assert looks['ann']['know'] == {'thief': None, 'accomplices': ['bo', 'gus']}
    assert 'ann' not in json.dumps(looks['bo']) and 'ann' not in json.dumps(looks['gus'])


def test_eight_all_three_know_each_other(db):
    code, names = game(8, 'ann', [2, 4, 4, 5, 6, 1, 3, 3])
    ct_db.pick(code, 'ann', ['di', 'hal'], now=when(code, 'pick'))
    looks = second_look(code, names)
    assert looks['di']['know'] == {'thief': 'ann', 'accomplices': ['hal']}
    assert looks['hal']['know'] == {'thief': 'ann', 'accomplices': ['di']}
    assert looks['ann']['know'] == {'thief': None, 'accomplices': ['di', 'hal']}


@pytest.mark.parametrize('n,k', [(6, 1), (7, 2), (8, 2)])
def test_no_pick_in_time_takes_the_first_of_the_shuffled_order(db, n, k):
    dice = [2, 4, 4, 5, 6, 1, 3, 3][:n]
    order = list(reversed(NAMES[1:n]))
    code, names = game(n, 'ann', dice, fallback=order)
    result = see(code, 'ann', 10 ** 8)['result']
    assert result['accomplices'] == order[:k] and result['accomplice_how'] == 'random'
    assert sorted(u for u, me in second_look(code, names).items() if me['role'] == 'accomplice') == sorted(order[:k])


# ── The vote ─────────────────────────────────────────────────────────────────

def ballots(code, votes, now=None):
    now = now or vote_time(code)
    for voter, target in votes.items():
        st, err = ct_db.cast_vote(code, voter, target, now=now)
        assert err is None, (voter, err)
    return now


def test_thief_turned_over_means_sleepyheads_win(db):
    code, _ = game(5, 'ann', [3, 1, 1, 5, 6])
    now = ballots(code, {'ann': 'bo', 'bo': 'ann', 'cy': 'ann', 'di': 'ann', 'eve': 'bo'})
    st = see(code, 'cy', now)
    assert st['phase']['name'] == 'result'                    # everyone voted: no waiting out the clock
    res = st['result']
    assert res['winner'] == 'sleepy' and res['flipped'] == ['ann'] and res['total_votes'] == 5
    assert {p['username']: p['votes'] for p in res['players']} == {'ann': 3, 'bo': 2, 'cy': 0, 'di': 0, 'eve': 0}


def test_a_tie_turns_everyone_tied_and_a_thief_among_them_loses(db):
    code, _ = game(6, 'ann', [2, 4, 4, 5, 6, 1])
    now = ballots(code, {'ann': 'bo', 'bo': 'ann', 'cy': 'ann', 'di': 'bo', 'eve': 'cy', 'fay': 'cy'})
    res = see(code, 'ann', now)['result']
    assert res['flipped'] == ['ann', 'bo', 'cy'] and res['winner'] == 'sleepy'


def test_turning_over_the_accomplice_is_a_win_for_the_thief(db):
    code, _ = game(6, 'ann', [2, 4, 4, 5, 6, 1])
    ct_db.pick(code, 'ann', ['bo'], now=when(code, 'pick'))
    now = ballots(code, {'ann': 'bo', 'bo': 'cy', 'cy': 'bo', 'di': 'bo', 'eve': 'bo', 'fay': 'ann'})
    res = see(code, 'di', now)['result']
    assert res['flipped'] == ['bo'] and res['winner'] == 'thief'
    assert next(p for p in res['players'] if p['username'] == 'bo')['role'] == 'accomplice'


def test_a_tie_without_the_thief_is_a_win_for_the_thief(db):
    code, _ = game(4, 'ann', [[5, 2], [2, 6], [5, 5], [1, 3]])
    now = ballots(code, {'ann': 'bo', 'bo': 'cy', 'cy': 'bo', 'di': 'cy'})
    res = see(code, 'ann', now)['result']
    assert res['flipped'] == ['bo', 'cy'] and res['winner'] == 'thief'


def test_no_ballots_at_all_is_a_win_for_the_thief(db):
    code, _ = game(5, 'ann', [3, 1, 1, 5, 6])
    now = vote_time(code)
    assert see(code, 'bo', now + 28)['phase']['name'] == 'vote'
    res = see(code, 'bo', now + 31)['result']
    assert res['winner'] == 'thief' and res['flipped'] == [] and res['total_votes'] == 0
    assert all(p['vote'] is None and p['flipped'] is False for p in res['players'])


def test_abstaining_is_allowed_and_the_clock_ends_the_vote(db):
    code, _ = game(5, 'ann', [3, 1, 1, 5, 6])
    now = ballots(code, {'bo': 'ann', 'cy': 'di'})
    st = see(code, 'bo', now + 1)
    assert st['phase']['name'] == 'vote' and st['votes_in'] == 2 and st['result'] is None
    res = see(code, 'bo', now + 31)['result']
    assert res['flipped'] == ['ann', 'di'] and res['winner'] == 'sleepy' and res['total_votes'] == 2
    assert ct_db.cast_vote(code, 'di', 'ann', now=now + 31) == (None, 'WRONG_PHASE')   # too late


def test_vote_rules_no_self_first_stands_only_in_its_window(db):
    code, _ = game(5, 'ann', [3, 1, 1, 5, 6])
    assert ct_db.cast_vote(code, 'bo', 'ann', now=when(code, 'discuss')) == (None, 'WRONG_PHASE')
    now = vote_time(code)
    assert ct_db.cast_vote(code, 'bo', 'bo', now=now) == (None, 'NO_SELF_VOTE')
    assert ct_db.cast_vote(code, 'bo', 'ghost', now=now) == (None, 'BAD_TARGET')
    assert ct_db.cast_vote(code, 'ghost', 'bo', now=now) == (None, 'NOT_IN_ROOM')
    first, _ = ct_db.cast_vote(code, 'bo', 'ann', now=now)
    second, err = ct_db.cast_vote(code, 'bo', 'cy', now=now + 1)
    assert err is None and first['me']['vote'] == 'ann' and second['me']['vote'] == 'ann'
    assert second['votes_in'] == 1


def test_host_can_open_the_vote_early_and_only_the_host(db):
    code, _ = game(5, 'ann', [3, 1, 1, 5, 6])
    talk = when(code, 'discuss', into=10)
    assert ct_db.vote_now(code, 'bo', now=talk) == (None, 'HOST_ONLY')
    assert ct_db.vote_now(code, 'ann', now=when(code, 'night', 2)) == (None, 'WRONG_PHASE')
    st, err = ct_db.vote_now(code, 'ann', now=talk)
    assert err is None and st['phase']['name'] == 'discuss'
    assert st['phase']['ends_at'] == talk + ct_db.VOTE_LEAD_IN
    ct_db.vote_now(code, 'ann', now=talk + 1)                    # a second tap does not push it back
    assert see(code, 'bo', talk + 1)['phase']['ends_at'] == talk + ct_db.VOTE_LEAD_IN
    assert see(code, 'bo', talk + ct_db.VOTE_LEAD_IN)['phase']['name'] == 'vote'
    assert see(code, 'bo', talk + ct_db.VOTE_LEAD_IN + 30)['phase']['name'] == 'result'


def test_play_again_keeps_the_table_and_deals_a_clean_round(db):
    code, names = game(5, 'ann', [3, 3, 1, 5, 6])
    ct_db.night_tap(code, 'cy', 1, 'di', now=when(code, 'night', 1))
    assert ct_db.play_again(code, 'ann', now=when(code, 'discuss')) == (None, 'WRONG_PHASE')
    now = ballots(code, {u: ('bo' if u != 'bo' else 'ann') for u in names})
    assert ct_db.play_again(code, 'bo', now=now) == (None, 'HOST_ONLY')
    st, err = ct_db.play_again(code, 'ann', now=now)
    assert err is None and st['status'] == 'lobby' and [p['username'] for p in st['players']] == names
    assert st['me'] is None and st['result'] is None
    again, _ = ct_db.play_again(code, 'ann', now=now)             # a second tap changes nothing
    assert again['status'] == 'lobby' and again['round'] == 1
    st, err = ct_db.start_game(code, 'ann', now=now + 10)
    assert err is None and st['round'] == 2 and st['phase']['name'] == 'prep'
    with ct_db.Session() as s:
        room = s.get(ct_db.CTRoom, code)
        assert room.pick_json is None and room.vote_at is None and room.result_at is None
        assert all(p.vote is None and p.peek_target is None
                   for p in s.query(ct_db.CTPlayer).filter_by(room_code=code))


# ── Nothing leaks ────────────────────────────────────────────────────────────

SECRET_KEYS = {'role', 'dice', 'thief', 'accomplices', 'know', 'memo', 'taken_by', 'peek',
               'candidates', 'picked', 'witnesses', 'vote', 'votes', 'flipped', 'winner',
               'cheese', 'others', 'awake', 'night', 'die', 'die1', 'die2', 'fallback',
               'thief_hour', 'accomplice_how'}
ME_KEYS = {
    'role':    {'role', 'dice'},
    'pick':    {'choose', 'candidates', 'picked', 'witnesses'},
    'recheck': {'role', 'know', 'dice'},
    'discuss': {'memo'},
    'vote':    {'memo', 'vote'},
}


def keys_in(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from keys_in(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from keys_in(v)


def public_part(st):
    """Everything outside `me`. `config` is table size and phase lengths (its
    keys reuse words like `role` and `vote` for seconds), so it is checked for
    its exact shape here and left out of the key scan."""
    cfg = st['config']
    if cfg is not None:
        assert set(cfg) == {'n', 'dice_each', 'accomplice_count', 'durations'}
        assert set(cfg['durations']) == set(rules.DEFAULT_DURATIONS)
        assert all(isinstance(v, (int, float)) for v in cfg['durations'].values())
    return {k: v for k, v in st.items() if k not in ('me', 'config')}


LEAK_TABLES = [
    # n, thief, dice in seat order (ann is always the thief and the host)
    (4, [[5, 2], [2, 6], [5, 5], [1, 3]]),
    (5, [3, 3, 3, 5, 6]),
    (6, [2, 2, 4, 5, 6, 1]),
    (7, [2, 4, 4, 5, 6, 1, 2]),
    (8, [2, 4, 4, 5, 6, 1, 3, 3]),
]


@pytest.mark.parametrize('n,dice', LEAK_TABLES)
def test_before_the_result_the_public_part_carries_no_game_secret(db, n, dice):
    """Whatever the phase and whoever asks, everything outside `me` is the
    roster and the clock. Roles, dice, picks and votes are not in it."""
    code, names = game(n, 'ann', dice)
    ct_db.pick(code, 'ann', names[1:1 + rules.accomplice_count(n)], now=when(code, 'pick')) if n > 5 else None
    moments = [('prep', None), ('role', None), *[('night', h) for h in range(1, 7)],
               ('recheck', None), ('discuss', None)]
    if n > 4:
        moments.insert(8, ('pick', None))
    stamps = [when(code, name, hour) for name, hour in moments] + [vote_time(code)]
    ct_db.cast_vote(code, 'bo', 'ann', now=stamps[-1])
    for now in stamps:
        shapes = set()
        for user in names:
            st = see(code, user, now)
            pub = public_part(st)
            assert st['result'] is None
            assert not (set(keys_in(pub)) & SECRET_KEYS), (st['phase'], set(keys_in(pub)) & SECRET_KEYS)
            assert all(set(p) == {'username', 'display_name', 'is_host'} for p in st['players'])
            shapes.add(json.dumps(pub, sort_keys=True))
        assert len(shapes) == 1, 'the public part must be identical for every player'


@pytest.mark.parametrize('n,dice', LEAK_TABLES)
def test_me_holds_exactly_what_this_phase_allows(db, n, dice):
    code, names = game(n, 'ann', dice)
    by_name = dict(zip(names, dice))
    assert all(see(code, u, when(code, 'prep'))['me'] is None for u in names)
    for user in names:
        me = see(code, user, when(code, 'role'))['me']
        assert set(me) == ME_KEYS['role']
        assert me['role'] == ('thief' if user == 'ann' else 'sleepy')
        own = by_name[user] if isinstance(by_name[user], list) else [by_name[user]]
        assert me['dice'] == own
        for hour in range(1, 7):
            night = see(code, user, when(code, 'night', hour))['me']
            if hour not in own:
                assert night == {'awake': False}
            else:
                assert set(night) == {'awake', 'others', 'cheese', 'taken_by', 'can_peek', 'peek'}
                # the thief's name reaches only people awake in the very hour the cheese goes
                took = min(dice[0]) if isinstance(dice[0], list) else dice[0]
                text = json.dumps(night)
                if user != 'ann' and hour != took:
                    assert night['taken_by'] is None
                    assert ('"ann"' in text) == ('ann' in night['others'])
        if n > 4:
            assert set(see(code, user, when(code, 'pick'))['me']) == ME_KEYS['pick']
        assert set(see(code, user, when(code, 'recheck'))['me']) == ME_KEYS['recheck']
        assert set(see(code, user, when(code, 'discuss'))['me']) == ME_KEYS['discuss']
        assert set(see(code, user, vote_time(code))['me']) == ME_KEYS['vote']


def test_role_phase_tells_nobody_who_else_is_what(db):
    code, names = game(6, 'ann', [2, 2, 4, 5, 6, 1])
    for user in names[1:]:
        st = see(code, user, when(code, 'role'))
        assert st['me'] == {'role': 'sleepy', 'dice': [dict(zip(names, [2, 2, 4, 5, 6, 1]))[user]]}


def test_sleepyheads_never_learn_the_pick_before_the_result(db):
    code, names = game(8, 'ann', [2, 4, 4, 5, 6, 1, 3, 3])
    ct_db.pick(code, 'ann', ['di', 'eve'], now=when(code, 'pick'))    # both up alone in the night
    for user in ('bo', 'cy', 'fay', 'gus', 'hal'):
        for now in (when(code, 'pick', into=5), when(code, 'recheck'), when(code, 'discuss'), vote_time(code)):
            st = see(code, user, now)
            blob = json.dumps(st['me'])
            assert '"di"' not in blob and '"eve"' not in blob and '"ann"' not in blob, (user, st['phase'])
    # nor does a non-thief see the thief's options during the pick
    assert see(code, 'di', when(code, 'pick'))['me'] == {'choose': 0, 'candidates': [], 'picked': None, 'witnesses': None}


def test_memo_is_only_your_own_night(db):
    code, _ = game(5, 'ann', [3, 3, 1, 5, 5])
    memo = see(code, 'di', when(code, 'discuss'))['me']['memo']
    assert memo == {
        'dice': [5], 'role': 'sleepy', 'know': {'thief': None, 'accomplices': []},
        'night': [{'hour': 5, 'awake': True, 'others': ['eve'], 'cheese': 'gone',
                   'taken_by': None, 'can_peek': False, 'peek': None}],
    }
    witness = see(code, 'bo', when(code, 'discuss'))['me']['memo']
    assert witness['role'] == 'accomplice' and witness['night'][0]['taken_by'] == 'ann'


def test_votes_stay_secret_until_the_result(db):
    code, names = game(5, 'ann', [3, 1, 1, 5, 6])
    now = ballots(code, {'bo': 'ann', 'cy': 'di'})
    for user in names:
        st = see(code, user, now + 1)
        assert st['votes_in'] == 2 and st['result'] is None
        assert st['me']['vote'] == {'bo': 'ann', 'cy': 'di'}.get(user)
    res = see(code, 'eve', now + 31)['result']
    assert {p['username']: p['vote'] for p in res['players']} == {
        'ann': None, 'bo': 'ann', 'cy': 'di', 'di': None, 'eve': None}


def test_someone_outside_the_room_sees_the_roster_and_no_round(db):
    code, _ = game(5, 'ann', [3, 3, 1, 5, 6])
    for now in (when(code, 'role'), when(code, 'night', 3), vote_time(code), 10 ** 8):
        st = see(code, 'stranger', now)
        assert st['in_room'] is False and st['me'] is None and st['result'] is None
        assert st['phase']['name'] == 'playing' and st['config'] is None
        assert not (set(keys_in(st)) & (SECRET_KEYS - {'vote'}))


def test_the_result_opens_everything(db):
    code, names = game(5, 'ann', [3, 3, 1, 5, 6])
    res = see(code, 'eve', 10 ** 8)['result']
    assert res['thief'] == 'ann' and res['accomplices'] == ['bo']
    assert [p['dice'] for p in res['players']] == [[3], [3], [1], [5], [6]]
    assert [p['role'] for p in res['players']] == ['thief', 'accomplice', 'sleepy', 'sleepy', 'sleepy']


# ── Two requests at once ─────────────────────────────────────────────────────

def together(*calls):
    """Run the calls on threads released at the same instant."""
    gate = threading.Barrier(len(calls))
    out = [None] * len(calls)

    def run(i, fn):
        gate.wait()
        out[i] = fn()

    threads = [threading.Thread(target=run, args=(i, fn)) for i, fn in enumerate(calls)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def test_two_taps_on_start_deal_one_round(db):
    for _ in range(8):
        code, names = lobby(5)
        out = together(*[lambda: ct_db.start_game(code, 'ann', now=T0)] * 4)
        assert all(err is None for _, err in out)
        assert {st['round'] for st, _ in out} == {1}
        with ct_db.Session() as s:
            room = s.get(ct_db.CTRoom, code)
            assert room.round == 1 and room.status == 'playing'
            deal = [(p.username, p.die1) for p in s.query(ct_db.CTPlayer).filter_by(room_code=code)]
            thief = room.thief
        assert see(code, thief, when(code, 'role'))['me']['role'] == 'thief'
        # the dice every caller reads afterwards are the one deal
        seen = [(u, see(code, u, when(code, 'role'))['me']['dice'][0]) for u in names]
        assert sorted(seen) == sorted(deal)


def test_the_last_two_ballots_arriving_together_close_the_vote_once(db):
    for _ in range(8):
        code, names = game(5, 'ann', [3, 1, 1, 5, 6])
        now = ballots(code, {'ann': 'bo', 'bo': 'ann', 'cy': 'ann'})
        out = together(lambda: ct_db.cast_vote(code, 'di', 'ann', now=now + 1),
                       lambda: ct_db.cast_vote(code, 'eve', 'bo', now=now + 2))
        assert all(err is None for _, err in out)
        with ct_db.Session() as s:
            room = s.get(ct_db.CTRoom, code)
            assert room.result_at in (now + 1, now + 2)
            assert s.query(ct_db.CTPlayer).filter_by(room_code=code).filter(ct_db.CTPlayer.vote.is_(None)).count() == 0
        res = see(code, 'ann', now + 2)['result']
        assert res['total_votes'] == 5 and res['flipped'] == ['ann'] and res['winner'] == 'sleepy'
        assert see(code, 'bo', now + 2)['result'] == res


def test_one_voter_sending_two_ballots_at_once_casts_one(db):
    for _ in range(8):
        code, _ = game(5, 'ann', [3, 1, 1, 5, 6])
        now = vote_time(code)
        out = together(lambda: ct_db.cast_vote(code, 'bo', 'ann', now=now),
                       lambda: ct_db.cast_vote(code, 'bo', 'cy', now=now))
        assert all(err is None for _, err in out)
        st = see(code, 'bo', now + 1)
        assert st['votes_in'] == 1 and st['me']['vote'] in ('ann', 'cy')
        res = see(code, 'bo', now + 31)['result']
        assert res['total_votes'] == 1


def test_two_peeks_at_once_show_one_die(db):
    for _ in range(8):
        code, _ = game(5, 'ann', [3, 3, 1, 5, 6])
        now = when(code, 'night', 1)
        out = together(lambda: ct_db.night_tap(code, 'cy', 1, 'di', now=now),
                       lambda: ct_db.night_tap(code, 'cy', 1, 'eve', now=now))
        assert all(err is None for _, err in out)
        assert out[0][0] == out[1][0]
        assert out[0][0]['peek']['target'] in ('di', 'eve')


def test_two_picks_at_once_keep_one(db):
    for _ in range(8):
        code, _ = game(6, 'ann', [2, 4, 4, 5, 6, 1])
        now = when(code, 'pick')
        out = together(lambda: ct_db.pick(code, 'ann', ['bo'], now=now),
                       lambda: ct_db.pick(code, 'ann', ['cy'], now=now))
        assert all(err is None for _, err in out)
        assert out[0][0] == out[1][0] and out[0][0]['picked'] in (['bo'], ['cy'])
        assert see(code, 'ann', 10 ** 8)['result']['accomplices'] == out[0][0]['picked']


def test_a_join_racing_the_start_is_either_dealt_in_or_turned_away(db):
    for _ in range(8):
        code, _ = lobby(4)
        out = together(lambda: ct_db.start_game(code, 'ann', now=T0),
                       lambda: ct_db.join_room(code, 'eve', 'Eve', now=T0))
        with ct_db.Session() as s:
            room = s.get(ct_db.CTRoom, code)
            rows = s.query(ct_db.CTPlayer).filter_by(room_code=code).all()
        if room.status == 'playing':
            assert room.n_players == len(rows)
            assert all(p.die1 for p in rows)
        else:                                        # the join landed first; the start saw a changed table
            assert len(rows) == 5 and out[0][1] is None


# ── Whole rounds against the independent check ───────────────────────────────

@pytest.mark.parametrize('n', [4, 5, 6, 7, 8])
def test_simulated_rounds_match_the_independent_oracle(monkeypatch, n):
    """A short run in the suite; `python scripts/ct_simulate.py` plays 200 each."""
    engine = ct_simulate.use_temp_db()
    try:
        report = ct_simulate.run(games=int(os.environ.get('CT_SIM_GAMES', '25')), sizes=(n,), seed=n)
        assert report[n]['sleepy'] + report[n]['thief'] == report[n]['games']
    finally:
        engine.dispose()


# ── HTTP ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def client(db, monkeypatch):
    users = {f'tok-{u}': {'username': u, 'display_name': u.title(), 'role': 'user'} for u in NAMES}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    clock = {'t': T0}
    monkeypatch.setattr(ct_db.time, 'time', lambda: clock['t'])
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(ct_controller.ct_bp)
    c = app.test_client()

    def as_user(name):
        with c.session_transaction() as s:
            s['session_token'] = f'tok-{name}'
    c.as_user = as_user
    c.clock = clock
    c.as_user('ann')
    return c


def test_every_route_needs_a_login(db):
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(ct_controller.ct_bp)
    c = app.test_client()
    base = '/api/cheese-thief/rooms'
    assert c.post(base).status_code == 401
    assert c.get(f'{base}/ABC234').status_code == 401
    for action in ('join', 'start', 'night', 'pick', 'vote-now', 'vote', 'again', 'leave'):
        r = c.post(f'{base}/ABC234/{action}', json={})
        assert r.status_code == 401 and r.get_json()['code'] == 'LOGIN_REQUIRED'


def test_a_round_over_http(client):
    base = '/api/cheese-thief/rooms'
    r = client.post(base)
    assert r.status_code == 201
    code = r.get_json()['room']['code']
    assert client.post(f'{base}/{code}/start', json={}).get_json()['code'] == 'NEED_PLAYERS'
    for u in NAMES[1:5]:
        client.as_user(u)
        assert client.post(f'{base}/{code.lower()}/join').get_json()['ok'] is True
    assert client.post(f'{base}/{code}/start', json={}).get_json()['code'] == 'HOST_ONLY'
    client.as_user('ann')
    assert client.post(f'{base}/{code}/start', json={'discuss_seconds': 'long'}).status_code == 400
    room = client.post(f'{base}/{code}/start', json={'discuss_seconds': 120}).get_json()['room']
    assert room['phase']['name'] == 'prep' and room['config']['durations']['discuss'] == 120
    assert room['now'] == T0 and room['discuss_seconds'] == 120
    rig(code, 'ann', dict(zip(NAMES[:5], [3, 3, 1, 5, 6])))

    client.clock['t'] = when(code, 'night', 1)
    client.as_user('cy')
    assert client.post(f'{base}/{code}/night', json={'hour': 2, 'target': 'di'}).status_code == 409
    assert client.post(f'{base}/{code}/night', json={'hour': '1', 'target': 'di'}).status_code == 400
    assert client.post(f'{base}/{code}/night', json={'hour': 1, 'target': 'di'}).get_json() == {
        'ok': True, 'peek': {'target': 'di', 'die': 5}}
    client.as_user('di')                                   # asleep: same call, nothing back
    assert client.post(f'{base}/{code}/night', json={'hour': 1, 'target': 'ann'}).get_json() == {
        'ok': True, 'peek': None}

    client.clock['t'] = when(code, 'pick')
    assert client.post(f'{base}/{code}/pick', json={'targets': 'ann'}).status_code == 400
    assert client.post(f'{base}/{code}/pick', json={'targets': ['ann']}).get_json() == {'ok': True, 'picked': None}

    client.clock['t'] = when(code, 'discuss')
    assert client.post(f'{base}/{code}/vote-now').get_json()['code'] == 'HOST_ONLY'
    assert client.post(f'{base}/{code}/vote', json={'target': 'ann'}).get_json()['code'] == 'WRONG_PHASE'
    client.as_user('ann')
    assert client.post(f'{base}/{code}/vote-now').get_json()['ok'] is True
    client.clock['t'] += ct_db.VOTE_LEAD_IN
    assert client.post(f'{base}/{code}/vote', json={'target': 'ann'}).get_json()['code'] == 'NO_SELF_VOTE'
    assert client.post(f'{base}/{code}/vote', json={}).status_code == 400
    for u in NAMES[:5]:
        client.as_user(u)
        got = client.post(f'{base}/{code}/vote', json={'target': 'ann' if u != 'ann' else 'bo'}).get_json()
        assert got['ok'] is True
    assert got['room']['phase']['name'] == 'result' and got['room']['result']['winner'] == 'sleepy'
    assert client.post(f'{base}/{code}/again').get_json()['code'] == 'HOST_ONLY'
    assert client.post(f'{base}/{code}/leave').get_json()['code'] == 'CANNOT_LEAVE'
    client.as_user('ann')
    assert client.post(f'{base}/{code}/again').get_json()['room']['status'] == 'lobby'
    client.as_user('eve')
    assert client.post(f'{base}/{code}/leave').get_json() == {'ok': True}
    assert client.get(f'{base}/NOPE22').status_code == 404
    client.as_user('hal')
    outside = client.get(f'{base}/{code}').get_json()['room']
    assert outside['in_room'] is False and len(outside['players']) == 4
