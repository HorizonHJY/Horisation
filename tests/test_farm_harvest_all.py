"""POST /harvest_all: one batch is exactly N single harvests, and never pays twice."""
from datetime import timedelta

import pytest
from sqlalchemy import func, insert, select, update

from tests.test_farm_concurrency import race
from tests.test_farm_plots import farm, client, social, ripe, fund, set_xp
from Backend.Controller import farm_config as cfg, farm_controller as routes, farm_db as db, xp_db

TABLES = (db.FarmPlot, db.FarmCoins, db.FarmCoinLedger, db.FarmWarehouse, db.FarmItem,
          db.FarmCropUnlock, db.FarmSteal, db.FarmLog, db.FarmDailyPrice)


def rows(owner='a'):
    """Every farm row plus XP, without wall-clock-only columns."""
    out = {}
    with db.Session() as s:
        for model in TABLES:
            columns = [c for c in model.__table__.columns if c.name not in ('id', 'updated_at', 'created_at')]
            out[model.__tablename__] = sorted(map(repr, s.execute(select(*columns)).all()))
    with xp_db.Session() as s:
        out['xp'] = sorted(map(repr, s.execute(select(
            xp_db.XPEvent.username, xp_db.XPEvent.kind, xp_db.XPEvent.ref, xp_db.XPEvent.delta)).all()))
    return out, xp_db.get_xp(owner)


def reset():
    for module, bases in ((db, db.Base), (xp_db, xp_db.Base)):
        with module.Session.begin() as s:
            for table in bases.metadata.sorted_tables:
                s.execute(table.delete())


def stock(quantity, owner='a', crop='wheat'):
    with db._write_session() as s:
        s.execute(insert(db.FarmWarehouse).values(owner=owner, crop=crop, quantity=quantity))


def test_batch_equals_single_harvests_on_the_same_farm(client, social):
    """Stolen-from plots, a durian and a still-growing plot; same rows either way."""
    start = social['now']

    def fixture():
        social['now'] = start
        set_xp('a', 30000)
        fund(amount=10)
        db.plant('a', 13, 'durian')
        social['now'] += timedelta(hours=43)
        db.plant('a', 0, 'carrot')
        db.plant('a', 1, 'carrot')
        db.plant('a', 2, 'strawberry')
        social['now'] += timedelta(hours=5, minutes=31)
        db.plant('a', 4, 'carrot')
        db.steal('b', 'a', 0)
        db.steal('c', 'a', 0)
        db.steal('b', 'a', 13)

    fixture()
    singles = [client.post('/api/farm/harvest', json={'slot': slot}).json for slot in (0, 1, 2, 13)]
    assert all(r['ok'] for r in singles)
    expected = rows()

    reset()
    fixture()
    batch = client.post('/api/farm/harvest_all').json
    assert batch['ok'] and rows() == expected
    assert batch['harvested'] == [{'slot': slot, 'crop': r['crop'], 'gained': r['gained']}
                                  for slot, r in zip((0, 1, 2, 13), singles)]
    assert [plot['gained'] for plot in batch['harvested']] == [8, 10, 10, 9]
    assert batch['gained'] == 37 and batch['skipped'] == []
    # The Me part is the same snapshot the last single harvest returned.
    assert {k: batch[k] for k in ('plots', 'coins', 'level', 'warehouse_count', 'items')} == \
        {k: singles[-1][k] for k in ('plots', 'coins', 'level', 'warehouse_count', 'items')}
    assert batch['farm_xp_awarded'] is True and batch['xp_delta'] == 5
    assert batch['plots'][4]['state'] == 'growing'


def test_nothing_ripe_is_a_coded_400_without_xp(client, social):
    empty = client.post('/api/farm/harvest_all')
    assert empty.status_code == 400 and empty.json['code'] == 'NOTHING_RIPE'
    db.plant('a', 0, 'carrot')
    growing = client.post('/api/farm/harvest_all', json={'slots': [0]})
    assert growing.status_code == 400 and growing.json['code'] == 'NOTHING_RIPE'
    assert xp_db.get_xp('a') == 0
    social['now'] += timedelta(hours=49)  # withered: nothing left to collect
    assert client.post('/api/farm/harvest_all').json['code'] == 'NOTHING_RIPE'
    assert db.get_me('a')['warehouse_count'] == 0


def test_cap_mid_batch_takes_whole_plots_only_and_reports_the_rest(client, social):
    ripe(social, slots=(0, 1, 2))
    db.steal('b', 'a', 2)  # 9 left: fits where a full plot does not
    stock(181)             # room for 19
    result = client.post('/api/farm/harvest_all').json
    assert result['harvested'] == [{'slot': 0, 'crop': 'carrot', 'gained': 10}, {'slot': 2, 'crop': 'carrot', 'gained': 9}]
    assert result['skipped'] == [{'slot': 1, 'code': 'WAREHOUSE_FULL'}]
    assert result['gained'] == 19 and result['warehouse_count'] == cfg.WAREHOUSE_CAP
    left = result['plots'][1]
    assert (left['state'], left['yield_left'], left['crop_seq']) == ('ripe', 10, 1)


def test_no_room_for_any_plot_is_the_single_harvest_error(client, farm):
    ripe(farm[1], slots=(0, 1))
    stock(195)
    single = client.post('/api/farm/harvest', json={'slot': 0})
    batch = client.post('/api/farm/harvest_all')
    assert (batch.status_code, batch.json) == (single.status_code, single.json)
    assert batch.status_code == 409 and batch.json['params'] == {'space': 5}
    assert xp_db.get_xp('a') == 0
    assert [p['yield_left'] for p in db.get_me('a')['plots'][:2]] == [10, 10]


def test_durian_gives_one_cycle_per_call_and_ends_after_seven(client, farm):
    clock = farm[1]
    set_xp('a', 30000)
    db.plant('a', 13, 'durian')
    clock['now'] += timedelta(hours=48 + 25)  # the second cycle is also due by now
    first = client.post('/api/farm/harvest_all').json
    assert first['harvested'] == [{'slot': 13, 'crop': 'durian', 'gained': 10}]
    plot = first['plots'][-1]
    assert (plot['durian']['fruits_taken'], plot['crop_seq'], plot['state']) == (1, 2, 'ripe')
    for taken in range(2, 7):
        plot = client.post('/api/farm/harvest_all').json['plots'][-1]
        assert plot['durian']['fruits_taken'] == taken
        clock['now'] += timedelta(hours=24)
    last = client.post('/api/farm/harvest_all').json
    assert last['plots'][-1]['state'] == 'empty' and last['warehouse_count'] == 70


def test_xp_is_paid_once_per_chicago_day(client, farm):
    clock = farm[1]
    ripe(clock, slots=(0, 1))
    assert client.post('/api/farm/harvest_all').json['xp_delta'] == 5
    ripe(clock, slots=(0, 1))
    again = client.post('/api/farm/harvest_all').json
    assert again['farm_xp_awarded'] is False and again['xp_delta'] == 0
    clock['day'] = '2026-12-20'
    ripe(clock, slots=(0,))
    assert client.post('/api/farm/harvest_all').json['farm_xp_awarded'] is True
    assert xp_db.get_xp('a') == 10


def test_only_own_plots_and_one_rate_limited_write(client, farm, monkeypatch):
    db.plant('b', 0, 'carrot')
    ripe(farm[1], slots=(0,))
    result = client.post('/api/farm/harvest_all', json={'owner': 'b', 'slot': 0}).json
    assert [p['slot'] for p in result['harvested']] == [0]
    assert db.get_me('b')['plots'][0]['state'] == 'ripe' and db.get_me('b')['warehouse_count'] == 0
    monkeypatch.setattr(routes, '_allow_write', lambda owner: False)
    limited = client.post('/api/farm/harvest_all')
    assert limited.status_code == 429 and limited.json['code'] == 'RATE_LIMITED'


def test_an_unexpected_plot_failure_rolls_the_whole_batch_back(farm, monkeypatch):
    ripe(farm[1], slots=(0, 1))
    collect = db._collect

    def second_fails(s, row, now):
        if row.slot == 1:
            raise db.FarmError('ALREADY_HARVESTED', 'This plot has already changed.', 409)
        return collect(s, row, now)
    monkeypatch.setattr(db, '_collect', second_fails)
    with pytest.raises(db.FarmError) as err:
        db.harvest_all('a')
    assert err.value.code == 'ALREADY_HARVESTED'
    me = db.get_me('a')
    assert me['warehouse_count'] == 0 and [p['yield_left'] for p in me['plots'][:2]] == [10, 10]


# ── Races: real threads on a real SQLite file ────────────────────────────────

ROUNDS = pytest.mark.parametrize('round_', range(8))


def total(owner=None):
    query = select(func.coalesce(func.sum(db.FarmWarehouse.quantity), 0))
    with db.Session() as s:
        return s.scalar(query if owner is None else query.where(db.FarmWarehouse.owner == owner))


@ROUNDS
def test_two_batches_pay_every_fruit_once(farm, round_):
    ripe(farm[1], slots=(0, 1, 2))
    results = race([lambda: db.harvest_all('a')] * 4)
    assert sorted(error or 'OK' for _, error in results) == ['NOTHING_RIPE'] * 3 + ['OK']
    assert total() == 30


@ROUNDS
def test_batch_racing_single_harvests(farm, round_):
    ripe(farm[1], slots=(0, 1, 2))
    results = race([lambda: db.harvest_all('a')] + [lambda slot=slot: db.harvest('a', slot) for slot in range(3)])
    assert all(error in (None, 'NOTHING_RIPE', 'PLOT_EMPTY') for _, error in results)
    assert total() == 30
    assert sum(result['gained'] for result, _ in results if result) == 30


@ROUNDS
def test_batch_racing_thieves_conserves_every_fruit(social, round_):
    ripe(social, slots=(0, 1))
    results = race([lambda: db.harvest_all('a')] + [lambda t=t, slot=slot: db.steal(t, 'a', slot)
                                                    for t in 'bcd' for slot in (0, 1)])
    assert results[0][1] is None
    assert all(error in (None, 'NOT_RIPE') for _, error in results[1:])
    stolen = sum(result['gained'] for result, _ in results[1:] if result)
    assert results[0][0]['gained'] == 20 - stolen == total('a')
    assert total() == 20


@ROUNDS
def test_two_batches_advance_a_durian_one_cycle_each_at_most(farm, round_):
    set_xp('a', 30000)
    db.plant('a', 13, 'durian')
    farm[1]['now'] += timedelta(hours=48)
    results = race([lambda: db.harvest_all('a')] * 2)
    assert sorted(error or 'OK' for _, error in results) == ['NOTHING_RIPE', 'OK']
    plot = db.get_me('a')['plots'][-1]
    assert plot['durian']['fruits_taken'] == 1 and plot['crop_seq'] == 2 and total() == 10


@ROUNDS
def test_xp_race_through_the_route_pays_once(client, farm, round_):
    ripe(farm[1], slots=(0, 1))
    app = client.application

    def call():
        with app.test_client() as c:
            with c.session_transaction() as session:
                session['session_token'] = 'a'
            return c.post('/api/farm/harvest_all').json
    results = [result for result, _ in race([call] * 3)]
    assert sum(bool(r.get('farm_xp_awarded')) for r in results) == 1
    assert xp_db.get_xp('a') == 5 and total() == 20


@ROUNDS
def test_batch_racing_a_sale_loses_no_fruit_and_no_coin(farm, round_):
    """The warehouse is full until the sale lands, so either order is legal, but
    fruit, stock, coins and ledger must agree with the one that happened."""
    ripe(farm[1], slots=(0, 1, 2))
    stock(180)
    price = db.get_shop('a') and db.ensure_prices(db.today_key())['wheat']['price']
    (batch, batch_error), (sale, sale_error) = race([
        lambda: db.harvest_all('a'), lambda: db.sell('a', [{'crop': 'wheat', 'quantity': 180}])])
    assert batch_error is None and sale_error is None
    assert len(batch['harvested']) in (2, 3) and len(batch['harvested']) + len(batch['skipped']) == 3
    assert sale['coins_gained'] == 180 * price
    assert total() == batch['gained'] == 10 * len(batch['harvested'])
    me = db.get_me('a')
    assert me['coins'] == 180 * price
    assert sum(p['yield_left'] or 0 for p in me['plots'][:3] if p['crop']) == 30 - batch['gained']
    with db.Session() as s:
        assert s.scalar(select(func.sum(db.FarmCoinLedger.delta))) == me['coins']
