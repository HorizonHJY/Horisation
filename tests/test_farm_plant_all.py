"""POST /plant_all: one batch is exactly N single plantings, and never charges twice."""
from datetime import timedelta

import pytest
from sqlalchemy import update

from tests.test_farm_concurrency import race
from tests.test_farm_harvest_all import reset, rows
from tests.test_farm_plots import farm, client, social, fund, set_xp
from Backend.Controller import farm_config as cfg, farm_controller as routes, farm_db as db

SEED = cfg.CROPS['strawberry']['seed']


def field(coins=100, xp=30000):
    """Strawberries were sown last, on the plot before the last; 5 more are empty."""
    set_xp('a', xp)
    fund(amount=coins + SEED)
    db.plant('a', 4, 'strawberry')
    assert db.get_me('a')['coins'] == coins


def planted(me):
    return [p['slot'] for p in me['plots'] if p['crop']]


def test_batch_equals_single_plantings_on_the_same_farm(client, social):
    """Better soil, a withered plot and a growing one; same rows, coins and ledger either way."""
    start = social['now']

    def fixture():
        social['now'] = start
        set_xp('a', 30000)
        fund(amount=100)
        db.plant('a', 1, 'strawberry')
        social['now'] += timedelta(hours=100)
        db.plant('a', 3, 'strawberry')
        with db._write_session() as s:
            s.execute(update(db.FarmPlot).where(db.FarmPlot.owner == 'a', db.FarmPlot.slot == 2).values(soil=2))

    fixture()
    singles = [client.post('/api/farm/plant', json={'slot': slot, 'crop': 'strawberry'}).json for slot in (0, 1, 2, 4, 5)]
    assert all(r['ok'] for r in singles)
    expected = rows()

    reset()
    fixture()
    before = db.get_me('a')['coins']
    batch = client.post('/api/farm/plant_all').json
    assert batch['ok'] and rows() == expected
    assert (batch['crop'], batch['planted'], batch['skipped']) == ('strawberry', [0, 1, 2, 4, 5], [])
    assert batch['cost'] == before - batch['coins'] == 5 * SEED
    assert batch['plots'] == singles[-1]['plots']


def test_a_new_farm_gets_carrots_and_only_the_first_is_quick(client, farm):
    batch = client.post('/api/farm/plant_all').json
    assert (batch['crop'], batch['planted'], batch['cost']) == ('carrot', [0, 1, 2, 3, 4, 5], 0)
    ready = [p['ready_at'] for p in batch['plots'][:6]]
    assert ready[0] < ready[1] and len(set(ready[1:])) == 1


def test_it_is_the_crop_sown_last_even_when_it_is_gone_and_never_a_tree(client, farm):
    field()
    db.uproot('a', 4, db.get_me('a')['plots'][4]['crop_seq'])
    db.plant('a', 13, 'durian')
    batch = client.post('/api/farm/plant_all').json
    assert batch['crop'] == 'strawberry' and planted(batch) == [0, 1, 2, 3, 4, 5, 13]  # the mango pit stays empty


def test_short_coins_plant_what_they_pay_for_and_report_the_rest(client, farm):
    field(coins=2 * SEED + 1)
    batch = client.post('/api/farm/plant_all').json
    assert (batch['planted'], batch['cost'], batch['coins']) == ([0, 1], 2 * SEED, 1)
    assert batch['skipped'] == [{'slot': slot, 'code': 'INSUFFICIENT_COINS'} for slot in (2, 3, 5)]
    single = client.post('/api/farm/plant', json={'slot': 2, 'crop': 'strawberry'})
    again = client.post('/api/farm/plant_all')
    assert (again.status_code, again.json) == (single.status_code, single.json)
    assert again.json['code'] == 'INSUFFICIENT_COINS' and db.get_me('a')['coins'] == 1


def test_a_repeat_finds_nothing_empty_and_does_not_pay(client, farm):
    field()
    first = client.post('/api/farm/plant_all').json
    again = client.post('/api/farm/plant_all')
    assert again.status_code == 400 and again.json['code'] == 'PLOT_NOT_EMPTY'
    assert db.get_me('a')['coins'] == first['coins'] == 100 - 5 * SEED


def test_parallel_batches_and_singles_charge_each_plot_once(farm):
    field()
    results = race([lambda: db.plant_all('a')] * 3 + [lambda slot=slot: db.plant('a', slot, 'strawberry') for slot in range(3)])
    me = db.get_me('a')
    assert planted(me) == list(range(6)) and me['coins'] == 100 - 5 * SEED
    assert all(p['crop_seq'] == 1 for p in me['plots'][:6])
    assert {getattr(r, 'code', 'PLOT_NOT_EMPTY') for r in results} == {'PLOT_NOT_EMPTY'}


def test_only_own_plots_and_one_rate_limited_write(client, farm, monkeypatch):
    client.post('/api/farm/plant_all', json={'owner': 'b'})
    assert planted(db.get_me('b')) == [] and planted(db.get_me('a')) == list(range(6))
    monkeypatch.setattr(routes, '_allow_write', lambda owner: False)
    assert client.post('/api/farm/plant_all').status_code == 429


def test_an_unexpected_failure_rolls_the_whole_batch_back(farm, monkeypatch):
    field()
    plant = db._plant

    def third_fails(s, owner, level, row, slug, now):
        if row.slot == 2:
            raise db.FarmError('PLOT_NOT_EMPTY', 'This plot was just planted.')
        plant(s, owner, level, row, slug, now)
    monkeypatch.setattr(db, '_plant', third_fails)
    with pytest.raises(db.FarmError):
        db.plant_all('a')
    me = db.get_me('a')
    assert me['coins'] == 100 and planted(me) == [4]
