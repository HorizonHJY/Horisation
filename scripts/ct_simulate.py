"""
ct_simulate.py
Play whole rounds of Cheese Thief against ct_db with a fake clock and check
every one against a second, independent reading of the rules.

    python scripts/ct_simulate.py            # 200 rounds each for 4..8 players,
                                             # and 200 advanced ones for 6..8
    python scripts/ct_simulate.py 500        # 500 each

The database lives in memory; nothing under _data/ is touched.
The oracle below deliberately does not import Backend/Service/cheese_thief.py:
it works from the dealt dice and the recorded actions alone, so a mistake in
the rules module cannot agree with itself.

Each round walks prep → role → six hours → (pick) → second look → talk → vote →
result, reads every player's state in every phase, and lets the players behave
badly on purpose: some skip their peek, the thief sometimes lets the pick time
out, some abstain, the host sometimes opens the vote early.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import create_engine                 # noqa: E402
from sqlalchemy.pool import StaticPool               # noqa: E402
from sqlalchemy.orm import sessionmaker              # noqa: E402

from Backend.Controller import ct_db                 # noqa: E402

NEED = {4: 0, 5: 1, 6: 1, 7: 2, 8: 2}


def use_temp_db(path=None):
    """Point ct_db at a throwaway database: a file when `path` is given, else
    one in memory (single connection, which is all a one-thread run needs and
    keeps 1,000 rounds to seconds instead of minutes)."""
    if path:
        engine = create_engine(f'sqlite:///{path}', connect_args={'check_same_thread': False})
    else:
        engine = create_engine('sqlite://', connect_args={'check_same_thread': False},
                               poolclass=StaticPool)
    ct_db.engine = engine
    ct_db.Session = sessionmaker(bind=engine)
    ct_db.init_ct_db()
    return engine


def _deal(code):
    """The dealt facts, read straight from the tables."""
    with ct_db.Session() as s:
        room = s.get(ct_db.CTRoom, code)
        rows = s.query(ct_db.CTPlayer).filter_by(room_code=code).all()
        dice = {p.username: [d for d in (p.die1, p.die2) if d] for p in rows}
        return room.thief, room.scapegoat, dice, room.started_at


# ── The oracle ───────────────────────────────────────────────────────────────

def oracle_awake(dice, hour):
    return sorted(u for u, ds in dice.items() if hour in ds)


def oracle_winner(thief, goat, votes):
    count = {}
    for v in votes.values():
        if v is not None:
            count[v] = count.get(v, 0) + 1
    if not count:
        return 'thief', [], count
    best = max(count.values())
    flipped = sorted(u for u in count if count[u] == best)
    if goat is not None and count.get(goat) == best:
        return 'scapegoat', flipped, count
    return ('sleepy' if thief in flipped else 'thief'), flipped, count


def oracle_pool(n, thief, dice):
    """Who can be an accomplice at all."""
    if n == 4:
        return []
    if n == 5:
        took = min(dice[thief])
        return sorted(u for u in dice if u != thief and took in dice[u])
    return sorted(u for u in dice if u != thief)


# ── One round ────────────────────────────────────────────────────────────────

# The host's choices, written out again here on purpose (see the top of the file).
PACE = {'hour': {'min': 5, 'max': 30, 'step': 5},
        'discuss': {'min': 120, 'max': 600, 'step': 60},
        'vote': {'min': 15, 'max': 60, 'step': 15}}


def play_round(n, rng, code=None, clock=None, advanced=False):
    """Returns a small summary dict; raises AssertionError on any mismatch.
    `advanced` is what the host asks for; below six people it must not count."""
    names = [f'p{i}' for i in range(n)]
    host = names[0]
    t = clock if clock is not None else 1_000_000.0
    if code is None:
        code = ct_db.create_room(host, host.upper(), now=t)['code']
        for u in names[1:]:
            room, err = ct_db.join_room(code, u, u.upper(), now=t)
            assert err is None, err
    # the host sets a pace for this round; the round must keep to it
    pace = {k: rng.randrange(v['min'], v['max'] + 1, v['step']) for k, v in PACE.items()}
    room, err = ct_db.set_settings(code, host, {**pace, 'advanced': int(advanced)}, now=t)
    hides_goat = advanced and n in (6, 7, 8)
    assert err is None and room['settings'] == {**pace, 'advanced': int(hides_goat)}, err
    room, err = ct_db.start_game(code, host, now=t)
    assert err is None, err
    thief, goat, dice, t0 = _deal(code)
    assert t0 == t
    assert (goat in names and goat != thief) if hides_goat else goat is None
    d = room['config']['durations']
    assert {k: d[k] for k in pace} == pace
    took = min(dice[thief])

    def at(offset):
        return t0 + offset

    def view(u, now):
        return ct_db.state(code, u, now=now)

    # prep, role
    for u in names:
        assert view(u, at(1))['phase']['name'] == 'prep'
        assert view(u, at(1))['me'] is None
    cursor = d['prep']
    for u in names:
        st = view(u, at(cursor + 1))
        assert st['phase']['name'] == 'role'
        assert st['me'] == {'role': 'thief' if u == thief else 'scapegoat' if u == goat else 'sleepy',
                            'dice': dice[u]}
    cursor += d['role']
    for u in names:
        st = view(u, at(cursor + 1))
        assert st['phase']['name'] == 'dusk' and st['me'] is None
    cursor += d['dusk']
    hour_span = d['call'] + d['hour'] + d['close']

    # six hours
    peeks = {}
    for hour in range(1, 7):
        now = at(cursor + rng.uniform(0.2, hour_span - 0.2))     # any moment of the hour
        awake = oracle_awake(dice, hour)
        for u in names:
            st = view(u, now)
            ph = st['phase']
            assert ph['name'] == 'night' and ph['hour'] == hour
            assert abs(ph['ends_at'] - ph['starts_at'] - hour_span) < 1e-6   # same length, awake or not
            assert abs(ph['act_ends_at'] - ph['act_starts_at'] - d['hour']) < 1e-6
            me = st['me']
            if u not in awake:
                assert me == {'awake': False}, me
                if rng.random() < 0.8:
                    continue                              # eyes closed, phone down
                out, err = ct_db.night_tap(code, u, hour, rng.choice([x for x in names if x != u]), now=now)
                assert err is None and out == {'peek': None}
                continue
            assert me['awake'] is True
            assert sorted(me['others']) == [x for x in awake if x != u]
            want = 'here' if hour < took else ('taken' if hour == took else 'gone')
            assert me['cheese'] == want
            assert me['taken_by'] == (thief if hour == took else None)
            may = n != 4 and u != thief and awake == [u]
            assert me['can_peek'] is may
            target = rng.choice([x for x in names if x != u])
            if may and rng.random() < 0.25:
                continue                                  # let the hour pass
            out, err = ct_db.night_tap(code, u, hour, target, now=now)
            assert err is None, err
            if may:
                assert out == {'peek': {'target': target, 'die': dice[target][0]}}
                peeks[u] = target
                other = rng.choice([x for x in names if x != u])
                again, _ = ct_db.night_tap(code, u, hour, other, now=now)
                assert again == out                       # a second look changes nothing
            else:
                assert out == {'peek': None}
        cursor += hour_span

    # the accomplice step
    pool = oracle_pool(n, thief, dice)
    chosen = None
    if n > 4:
        now = at(cursor + 1)
        need = NEED[n] if n >= 6 else (1 if len(pool) > 1 else 0)
        for u in names:
            st = view(u, now)
            assert st['phase']['name'] == 'pick'
            if u != thief:
                assert st['me'] == {'choose': 0, 'candidates': [], 'picked': None, 'witnesses': None}
            else:
                assert st['me']['choose'] == need
        for u in names:
            if u == thief and need and rng.random() < 0.7:
                chosen = rng.sample(pool, need)
                out, err = ct_db.pick(code, u, chosen, now=now)
                assert err is None and out == {'picked': chosen}
            elif u != thief:
                decoy = rng.sample([x for x in names if x != u], max(1, NEED[n]))
                out, err = ct_db.pick(code, u, decoy, now=now)
                assert err is None and out == {'picked': None}
        cursor += d['call'] + d['pick'] + d['close']

    # dawn, then the second look
    assert all(view(u, at(cursor + 1))['phase']['name'] == 'dawn' and view(u, at(cursor + 1))['me'] is None
               for u in names)
    cursor += d['dawn']
    now = at(cursor + 1)
    roles = {u: view(u, now)['me'] for u in names}
    assert all(view(u, now)['phase']['name'] == 'recheck' for u in names)
    accomplices = sorted(roles[thief]['know']['accomplices'])
    # a picked scapegoat is still the scapegoat, and the thief is told a name, not that
    final = {u: 'thief' if u == thief else 'scapegoat' if u == goat
             else 'accomplice' if u in accomplices else 'sleepy' for u in names}
    assert {u: roles[u]['role'] for u in names} == final
    assert all('scapegoat' not in str(roles[u]) for u in names if u != goat)
    if n == 4 or not pool:
        assert accomplices == []
    elif n == 5 and len(pool) == 1:
        assert accomplices == pool
    else:
        assert len(accomplices) == NEED[n] and set(accomplices) <= set(pool)
        if chosen is not None:
            assert accomplices == sorted(chosen)
    for a in accomplices:
        know = roles[a]['know']
        assert sorted(know['accomplices']) == [x for x in accomplices if x != a]
        assert know['thief'] == (None if n == 7 else thief)
    for u in names:
        if u != thief and u not in accomplices:
            assert roles[u]['know'] == {'thief': None, 'accomplices': []}
    cursor += d['recheck']

    # talk, then the vote
    now = at(cursor + 1)
    assert all(view(u, now)['phase']['name'] == 'discuss' for u in names)
    added = 0
    for _ in range(rng.choice([0, 0, 1, 2])):             # the host asks for more time
        st, err = ct_db.extend(code, host, added, now=now)
        assert err is None, err
        added += 60
        assert st['extend']['used'] == added
    assert abs(view(host, now)['phase']['ends_at'] - at(cursor + d['discuss'] + added)) < 1e-6
    if rng.random() < 0.5:
        st, err = ct_db.vote_now(code, host, now=now)
        assert err is None
        now = now + ct_db.VOTE_LEAD_IN + 0.5
    else:
        assert view(host, at(cursor + d['discuss'] + added - 0.5))['phase']['name'] == 'discuss'
        now = at(cursor + d['discuss'] + added + 0.5)
    votes = {}
    style = rng.random()
    for u in names:
        assert view(u, now)['phase']['name'] == 'vote'
        if style < 0.08 or (style < 0.6 and rng.random() < 0.2):
            votes[u] = None                               # abstains
            continue
        votes[u] = rng.choice([x for x in names if x != u])
        st, err = ct_db.cast_vote(code, u, votes[u], now=now)
        assert err is None, err
        assert st['me']['vote'] == votes[u]
        assert st['result'] is None or all(v is not None for v in votes.values()) and len(votes) == n
    everyone = all(v is not None for v in votes.values())
    end = now + 0.1 if everyone else now + d['vote'] + 0.5
    if not everyone:
        assert view(host, now + 1)['phase']['name'] == 'vote'

    # result
    winner, flipped, count = oracle_winner(thief, goat, votes)
    for u in names:
        st = view(u, end)
        assert st['phase']['name'] == 'result', st['phase']
        res = st['result']
        assert res['winner'] == winner, (res['winner'], winner, votes, thief)
        assert res['flipped'] == flipped
        assert res['thief'] == thief and res['thief_hour'] == took
        assert sorted(res['accomplices']) == accomplices
        assert res['total_votes'] == sum(count.values())
        for row in res['players']:
            name = row['username']
            assert row['dice'] == dice[name] and row['vote'] == votes[name]
            assert row['votes'] == count.get(name, 0)
            assert row['flipped'] is (name in flipped)
            assert row['role'] == final[name]
        for row in res['night']:
            assert sorted(row['awake']) == oracle_awake(dice, row['hour'])
            assert row['cheese_taken'] is (row['hour'] == took)
            if row['peek']:
                assert peeks[row['peek']['by']] == row['peek']['target']
        assert sorted(r['peek']['by'] for r in res['night'] if r['peek']) == sorted(peeks)
    return {'code': code, 'winner': winner, 'accomplices': len(accomplices), 'goat_picked': goat in accomplices,
            'end': end, 'host': host, 'abstain_all': not count}


def run(games=200, sizes=(4, 5, 6, 7, 8), seed=20261224, advanced=False):
    rng = random.Random(seed)
    report = {}
    for n in sizes:
        wins = {'sleepy': 0, 'thief': 0, 'scapegoat': 0}
        code, clock, replays, picked = None, 1_000_000.0, 0, 0
        for _ in range(games):
            summary = play_round(n, rng, code=code, clock=clock, advanced=advanced)
            wins[summary['winner']] += 1
            picked += summary['goat_picked']
            # Every third round continues in the same room ("play again").
            if rng.random() < 0.33:
                st, err = ct_db.play_again(summary['code'], summary['host'], now=summary['end'])
                assert err is None and st['status'] == 'lobby' and len(st['players']) == n
                code, clock, replays = summary['code'], summary['end'] + 5, replays + 1
            else:
                code, clock = None, 1_000_000.0
        report[n] = {'games': games, **wins, 'replays': replays, 'goat_picked': picked}
    return report


if __name__ == '__main__':
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    engine = use_temp_db()
    for label, result in (('plain', run(count)), ('advanced', run(count, sizes=(6, 7, 8), advanced=True))):
        for size, row in result.items():
            print(f"{size} players, {label}: {row['games']} rounds finished, "
                  f"sleepyheads {row['sleepy']}, thief {row['thief']}, scapegoat {row['scapegoat']}, "
                  f"{row['replays']} continued in the same room, scapegoat picked {row['goat_picked']} times")
    engine.dispose()
    print('all rounds reached a result and matched the independent check')
