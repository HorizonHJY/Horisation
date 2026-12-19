"""Actual SQLite file/thread races; no in-memory DB or single shared session."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier

from sqlalchemy import func, insert, select

from tests.test_farm_plots import farm, social, ripe, fund, set_xp
from Backend.Controller import farm_db as db


def race(calls):
    barrier = Barrier(len(calls))

    def run(call):
        barrier.wait(timeout=10)
        try:
            return call(), None
        except db.FarmError as exc:
            return None, exc.code
    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        return list(pool.map(run, calls))


def test_six_thieves_exactly_five_credits_and_half_kept(social):
    ripe(social)
    results = race([lambda t=t: db.steal(t, 'a', 0) for t in 'bcdefg'])
    assert sum(error is None for _, error in results) == 5
    assert [error for _, error in results if error] == ['OWNER_PROTECTED']
    with db.Session() as s:
        assert s.get(db.FarmPlot, ('a', 0)).yield_left == 5
        assert s.scalar(select(func.count()).select_from(db.FarmSteal)) == 5
        assert s.scalar(select(func.sum(db.FarmWarehouse.quantity))) == 5
        assert s.scalar(select(func.count()).select_from(db.FarmLog)) == 5


def test_harvest_racing_three_thieves_conserves_all_ten(social):
    ripe(social)
    results = race([lambda: db.harvest('a', 0)] + [lambda t=t: db.steal(t, 'a', 0) for t in 'bcd'])
    assert results[0][1] is None
    assert all(error in (None, 'NOT_RIPE') for _, error in results)
    with db.Session() as s:
        assert s.scalar(select(func.sum(db.FarmWarehouse.quantity))) == 10
        assert s.get(db.FarmPlot, ('a', 0)).crop is None


def test_duplicate_thief_race_is_unique_with_one_credit(social):
    ripe(social)
    results = race([lambda: db.steal('b', 'a', 0)] * 2)
    assert sorted(error or 'OK' for _, error in results) == ['ALREADY_STOLEN', 'OK']
    assert db.get_me('b')['warehouse_count'] == 1
    with db.Session() as s:
        assert s.get(db.FarmPlot, ('a', 0)).yield_left == 9


def test_plant_same_slot_consumes_one_seed_debit(farm):
    fund(amount=100)
    db.unlock_crop('a', 'wheat')
    results = race([lambda: db.plant('a', 0, 'wheat')] * 2)
    assert sorted(error or 'OK' for _, error in results) == ['OK', 'PLOT_NOT_EMPTY']
    assert db.get_me('a')['coins'] == 48
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmCoinLedger).where(db.FarmCoinLedger.kind == 'buy_seed')) == 1


def test_two_plants_at_same_crop_limit_only_one_wins(farm):
    db.plant('a', 0, 'carrot')
    db.plant('a', 1, 'carrot')
    results = race([lambda: db.plant('a', 2, 'carrot'), lambda: db.plant('a', 3, 'carrot')])
    assert sorted(error or 'OK' for _, error in results) == ['CROP_LIMIT_EXCEEDED', 'OK']


def test_two_harvests_do_not_duplicate_produce(farm):
    ripe(farm[1])
    results = race([lambda: db.harvest('a', 0)] * 2)
    assert sorted(error or 'OK' for _, error in results) == ['OK', 'PLOT_EMPTY']
    assert db.get_me('a')['warehouse_count'] == 10


def test_harvests_at_warehouse_cap_only_one_wins(farm):
    ripe(farm[1], slots=(0, 1))
    with db._write_session() as s:
        s.execute(insert(db.FarmWarehouse).values(owner='a', crop='wheat', quantity=190))
    results = race([lambda: db.harvest('a', 0), lambda: db.harvest('a', 1)])
    assert sorted(error or 'OK' for _, error in results) == ['OK', 'WAREHOUSE_FULL']
    assert db.get_me('a')['warehouse_count'] == 200
    assert sum(p['state'] == 'ripe' for p in db.get_me('a')['plots']) == 1


def test_fertilizer_race_consumes_one_item(farm):
    fund(amount=100)
    db.unlock_crop('a', 'wheat')
    db.buy_fertilizer('a', 2)
    db.plant('a', 0, 'wheat')
    results = race([lambda: db.use_fertilizer('a', 0)] * 2)
    assert sorted(error or 'OK' for _, error in results) == ['ITEM_ALREADY_USED', 'OK']
    assert db.get_me('a')['items']['fertilizer'] == 1


def test_durian_free_sapling_race_grants_one_tree(farm):
    set_xp('a', 30000)
    results = race([lambda: db.plant('a', 0, 'durian'), lambda: db.plant('a', 1, 'durian')])
    assert sorted(error or 'OK' for _, error in results) == ['CROP_LIMIT_EXCEEDED', 'OK']
    assert db.get_me('a')['free_seeds']['durian'] == 0


def test_stolen_notification_decision_is_bound_to_exact_log_id(social):
    ripe(social, slots=(0, 1, 2))
    results = race([lambda slot=slot: db.steal('b', 'a', slot) for slot in range(3)])
    assert all(error is None for _, error in results)
    decisions = [db.should_notify_stolen('a', 'b', result['_stolen_at'], result['_log_id']) for result, _ in results]
    assert sum(decisions) == 1


def test_parallel_steals_at_daily_cap_only_one_counts(social):
    ripe(social, slots=(0, 1))
    with db._write_session() as s:
        for seq in range(9):
            s.execute(insert(db.FarmSteal).values(thief='b', owner='a', slot=5, crop_seq=100 + seq,
                crop='carrot', day=social['day'], created_at=social['now']))
    results = race([lambda slot=slot: db.steal('b', 'a', slot) for slot in (0, 1)])
    assert sorted(error or 'OK' for _, error in results) == ['DAILY_LIMIT', 'OK']
    assert db.get_me('b')['steals_today'] == 10 and db.get_me('b')['warehouse_count'] == 1
    with db.Session() as s:
        assert s.scalar(select(func.sum(db.FarmPlot.yield_left)).where(db.FarmPlot.owner == 'a')) == 19


def test_two_durian_harvests_only_advance_one_cycle(farm):
    set_xp('a', 30000)
    db.plant('a', 0, 'durian')
    farm[1]['now'] += timedelta(hours=48)
    results = race([lambda: db.harvest('a', 0)] * 2)
    assert sorted(error or 'OK' for _, error in results) == ['NOT_RIPE', 'OK']
    me = db.get_me('a')
    assert me['warehouse_count'] == 10
    assert me['plots'][0]['durian']['fruits_taken'] == 1 and me['plots'][0]['crop_seq'] == 2


def test_parallel_reads_settle_missed_cycles_once(farm):
    set_xp('a', 30000)
    db.plant('a', 0, 'durian')
    farm[1]['now'] += timedelta(hours=120)
    results = race([lambda: db.get_me('a')] * 3)
    assert all(error is None for _, error in results)
    assert all(result['plots'][0]['durian']['fruits_taken'] == 2 for result, _ in results)
    assert all(result['plots'][0]['crop_seq'] == 3 for result, _ in results)
