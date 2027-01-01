"""Seven durian cycles: free sapling, growth, missed fruit and per-cycle items."""
from datetime import timedelta

import pytest
from sqlalchemy import select

from tests.test_farm_plots import farm, client, social, fund, set_xp
from tests.test_farm_steal import failure
from Backend.Controller import farm_db as db


def tree():
    set_xp('a', 30000)
    return db.plant('a', 13, 'durian')


def test_free_sapling_one_time_then_paid_and_limit(social):
    first = tree()
    assert first['free_seeds']['durian'] == 0 and first['coins'] == 0
    p = first['planted']
    assert p['seconds_to_ready'] == 48 * 3600 and p['wither_at'] is None
    failure(lambda: db.plant('a', 1, 'durian'), 'TREE_NEEDS_PIT', 400)
    failure(lambda: db.plant('a', 12, 'durian'), 'PIT_WRONG_CROP', 400)
    social['now'] += timedelta(days=30)
    assert db.get_me('a')['plots'][-1]['state'] == 'empty'
    failure(lambda: db.plant('a', 13, 'durian'), 'INSUFFICIENT_COINS', 402)
    fund(amount=500)
    assert db.plant('a', 13, 'durian')['coins'] == 0
    with db.Session() as s:
        seeds = list(s.scalars(select(db.FarmCoinLedger).where(db.FarmCoinLedger.kind == 'buy_seed').order_by(db.FarmCoinLedger.id)))
        assert [(r.delta, r.ref) for r in seeds] == [(0, 'durian:free'), (-500, 'durian')]


def test_exact_growth_and_all_seven_harvest_cycles(social):
    tree()
    social['now'] += timedelta(hours=48) - timedelta(microseconds=1)
    failure(lambda: db.harvest('a', 13), 'NOT_RIPE', 400)
    social['now'] += timedelta(microseconds=1)
    for cycle in range(7):
        before = db.get_me('a')['plots'][-1]
        assert before['state'] == 'ripe' and before['durian']['fruits_taken'] == cycle
        result = db.harvest('a', 13)
        assert result['gained'] == 10 and result['warehouse_count'] == (cycle + 1) * 10
        plot = result['plots'][-1]
        assert plot['crop_seq'] == cycle + 2
        if cycle < 6:
            assert plot['state'] == 'growing' and plot['durian']['fruits_taken'] == cycle + 1
            assert plot['seconds_to_ready'] == 24 * 3600 and plot['yield_left'] == 10
            social['now'] += timedelta(hours=24)
        else:
            assert plot['state'] == 'empty' and plot['crop'] is None


@pytest.mark.parametrize(('hours', 'missed', 'state'), [(48, 0, 'ripe'), (95.99, 0, 'ripe'),
    (96, 1, 'ripe'), (120, 2, 'ripe'), (215.99, 5, 'ripe'), (216, 6, 'ripe'), (240, 7, 'empty'), (720, 7, 'empty')])
def test_missed_cycle_table_and_pure_projection(social, hours, missed, state):
    tree()
    social['now'] += timedelta(hours=hours)
    with db.Session() as s:
        row = s.get(db.FarmPlot, ('a', 13))
        assert db.plot_state(row, social['now']) == ('withered_cleared' if missed == 7 else state)
    me = db.get_me('a')
    plot = me['plots'][-1]
    assert plot['state'] == state and me['warehouse_count'] == 0
    assert plot['crop_seq'] == 1 + missed
    if state != 'empty':
        assert plot['durian']['fruits_taken'] == missed and plot['yield_left'] == 10
    assert db.get_me('a') == me  # settling again cannot skip another cycle


@pytest.mark.parametrize(('hours', 'steal_count'), [(48.1, 0), (48.5, 1), (95.99, 1), (96, 1), (120, 1), (215.99, 1), (240, 0)])
def test_friends_overview_counts_what_the_farm_allows_without_settling(social, hours, steal_count):
    tree()
    social['now'] += timedelta(hours=hours)
    with db.Session() as s:
        before = s.execute(select(db.FarmPlot.__table__)).all()
    friend = db.friends_overview('b')['friends'][0]
    assert friend['steal_count'] == steal_count
    with db.Session() as s:
        assert s.execute(select(db.FarmPlot.__table__)).all() == before
    assert sum(plot['stealable'] for plot in db.friend_farm('b', 'a')['plots']) == steal_count


def test_friend_can_steal_each_cycle_and_half_keep_remains(social):
    tree()
    social['now'] += timedelta(hours=48, minutes=30)
    for cycle in range(2):
        for thief in 'bcdef':
            assert db.steal(thief, 'a', 13)['crop'] == 'durian'
        failure(lambda: db.steal('b', 'a', 13), 'ALREADY_STOLEN', 409)
        failure(lambda: db.steal('g', 'a', 13), 'OWNER_PROTECTED', 409)
        assert db.harvest('a', 13)['gained'] == 5
        social['now'] += timedelta(hours=24)


def test_late_harvest_keeps_anchored_schedule(social):
    tree()
    social['now'] += timedelta(hours=79)
    result = db.harvest('a', 13)
    assert result['plots'][-1]['state'] == 'ripe'
    assert result['plots'][-1]['durian']['next_fruit_at'] == '2026-12-22T18:00:00Z'
    assert db.harvest('a', 13)['gained'] == 10  # next anchored cycle is already ripe


def test_fertilizer_sapling_and_cycle_wait_resets(social):
    tree()
    fund(amount=100)
    db.buy_fertilizer('a', 4)
    first = db.use_fertilizer('a', 13)['plots'][-1]
    assert first['ready_at'] == first['durian']['next_fruit_at'] == '2026-12-21T17:00:00Z'
    failure(lambda: db.use_fertilizer('a', 13), 'ITEM_ALREADY_USED', 400)
    social['now'] += timedelta(hours=47)
    assert db.harvest('a', 13)['plots'][-1]['fertilizer_used'] == 0
    next_cycle = db.use_fertilizer('a', 13)['plots'][-1]
    assert next_cycle['ready_at'] == '2026-12-21T17:00:00Z'
    assert next_cycle['durian']['next_fruit_at'] == '2026-12-22T16:00:00Z'
    assert next_cycle['fertilizer_used'] == 1
    social['now'] += timedelta(hours=71)
    settled = db.get_me('a')['plots'][-1]
    assert settled['durian']['fruits_taken'] == 2 and settled['fertilizer_used'] == 0
