"""Farm soil levels: price, order, crops, races and the migration of old rows."""
from datetime import timedelta

import pytest
from sqlalchemy import func, inspect, select, text, update

from tests.test_farm_concurrency import race
from tests.test_farm_plots import client, farm, fund, ripe, set_xp, social  # noqa: F401
from Backend.Controller import farm_config as cfg, farm_db as db

URL = '/api/farm/upgrade_plot'


def own_field(owner='a', coins=0, soil=None):
    """All twelve field plots, exactly `coins` left, and optional {slot: soil}."""
    fund(owner, sum(cfg.PLOT_PRICES.values()) + coins)
    for _ in cfg.PLOT_PRICES:
        db.buy_plot(owner)
    for slot, level in (soil or {}).items():
        set_soil(owner, slot, level)


def set_soil(owner, slot, level):
    with db._write_session() as s:
        s.execute(update(db.FarmPlot).where(db.FarmPlot.owner == owner, db.FarmPlot.slot == slot).values(soil=level))


def plot(slot=0, owner='a'):
    with db.Session() as s:
        return s.get(db.FarmPlot, (owner, slot))


def coins(owner='a'):
    with db.Session() as s:
        return s.get(db.FarmCoins, owner).balance


def upgrades(owner='a'):
    with db.Session() as s:
        return s.execute(select(db.FarmCoinLedger.delta, db.FarmCoinLedger.ref).where(
            db.FarmCoinLedger.owner == owner, db.FarmCoinLedger.kind == 'upgrade_plot')).all()


def test_approved_soil_table():
    assert [(s['price'], cfg.CROPS['carrot']['yield'] + s['bonus'], s['hours_pct']) for s in cfg.SOILS] == [
        (0, 7, 100), (2500, 8, 100), (8000, 9, 90), (25000, 10, 80)]
    assert cfg.MAX_PLOTS * sum(s['price'] for s in cfg.SOILS) == 426000


def test_one_plot_climbs_every_level_in_order(client):
    own_field(coins=40000)
    left = 40000
    for level in (1, 2, 3):
        body = client.post(URL, json={'slot': 4, 'soil': level - 1}).json
        left -= cfg.SOILS[level]['price']
        assert body['ok'] and body['upgraded'] == {'slot': 4, 'soil': level} and body['cost'] == cfg.SOILS[level]['price']
        assert body['coins'] == left == coins()
        assert {p['slot']: p['soil'] for p in body['plots'] if p['soil']} == {4: level}
    assert upgrades() == [(-2500, '4:1'), (-8000, '4:2'), (-25000, '4:3')]
    top = client.post(URL, json={'slot': 4, 'soil': 3})
    assert (top.status_code, top.json['code'], coins()) == (400, 'SOIL_MAX', left)
    assert client.get('/api/farm/me').json['soils'] == list(cfg.SOILS)


@pytest.mark.parametrize('soil', [0, 1, 2, 3])
def test_yield_and_ready_time_follow_the_soil(farm, soil):
    own_field(coins=1000, soil={0: soil})
    db.unlock_crop('a', 'wheat')
    db.plant('a', 0, 'wheat')
    row, spec = plot(), cfg.SOILS[soil]
    assert row.yield_total == row.yield_left == 10 + spec['bonus']
    assert row.ready_at - row.planted_at == timedelta(minutes=120 * spec['hours_pct'] / 100)
    assert row.wither_at - row.ready_at == timedelta(hours=cfg.WITHER_HOURS)
    farm[1]['now'] = row.ready_at
    assert db.harvest('a', 0)['gained'] == 10 + spec['bonus']


def test_first_carrot_still_takes_one_minute(farm):
    own_field(soil={0: 3})
    db.plant('a', 0, 'carrot')
    row = plot()
    assert (row.ready_at - row.planted_at, row.yield_total) == (timedelta(seconds=60), 13)


@pytest.mark.parametrize(('slot', 'soil', 'status', 'code'), [
    (0, 1, 409, 'PLOT_CHANGED'), (0, 2, 409, 'PLOT_CHANGED'), (0, -1, 409, 'PLOT_CHANGED'),
    (0, None, 409, 'PLOT_CHANGED'), (0, '0', 409, 'PLOT_CHANGED'), (0, False, 409, 'PLOT_CHANGED'),
    (0, 0.0, 409, 'PLOT_CHANGED'), (0, [], 409, 'PLOT_CHANGED'), (0, 10**30, 409, 'PLOT_CHANGED'),
    (12, 0, 400, 'PIT_NO_SOIL'), (13, 0, 400, 'PIT_NO_SOIL'), (14, 0, 400, 'BAD_SLOT'), (True, 0, 400, 'BAD_SLOT'),
])
def test_wrong_level_or_place_is_refused_without_charge(client, slot, soil, status, code):
    set_xp('a', 100000)
    own_field(coins=99999)
    response = client.post(URL, json={'slot': slot, 'soil': soil})
    assert (response.status_code, response.json['code']) == (status, code)
    assert coins() == 99999 and not upgrades()
    assert {p['soil'] for p in client.get('/api/farm/me').json['plots']} == {0}


def test_one_coin_short_changes_nothing(client):
    own_field(coins=2499)
    response = client.post(URL, json={'slot': 0, 'soil': 0})
    assert (response.status_code, response.json['code']) == (402, 'INSUFFICIENT_COINS')
    assert response.json['params'] == {'need': 2500, 'have': 2499}
    assert (coins(), plot().soil, upgrades()) == (2499, 0, [])


def test_all_twelve_field_plots_come_first(client):
    fund(amount=50000)
    assert client.post(URL, json={'slot': 11, 'soil': 0}).json['code'] == 'PLOT_LOCKED'
    response = client.post(URL, json={'slot': 0, 'soil': 0})
    assert (response.json['code'], response.json['params']) == ('NEED_ALL_PLOTS', {'n': 6})
    # Tree pits come with a level, not with coins: they never count as field plots.
    set_xp('a', 100000)
    assert len(client.get('/api/farm/me').json['plots']) == 8
    assert client.post(URL, json={'slot': 0, 'soil': 0}).json['params'] == {'n': 6}
    assert coins() == 50000 and not upgrades()


def test_two_taps_at_once_pay_once(farm):
    own_field(coins=20000)
    results = race([lambda: db.upgrade_plot('a', 0, 0)] * 6)
    assert sorted(str(error) for _, error in results) == ['None'] + ['PLOT_CHANGED'] * 5
    assert (coins(), plot().soil, upgrades()) == (17500, 1, [(-2500, '0:1')])


def test_two_plots_at_once_cannot_overspend(farm):
    own_field(coins=2500)
    results = race([lambda slot=slot: db.upgrade_plot('a', slot, 0) for slot in range(4)])
    assert sorted(str(error) for _, error in results) == ['INSUFFICIENT_COINS'] * 3 + ['None']
    assert coins() == 0 and len(upgrades()) == 1


def test_a_failure_after_the_debit_returns_the_coins(farm, monkeypatch):
    own_field(coins=2500)
    monkeypatch.setattr(db, '_me_snapshot', lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        db.upgrade_plot('a', 0, 0)
    assert (coins(), plot().soil, upgrades()) == (2500, 0, [])


def test_fertilizer_cuts_at_most_half_of_the_growing_time(farm):
    own_field(coins=100, soil={0: 3})
    with db._write_session() as s:
        s.get(db.FarmPlot, ('a', 0)).crop_seq = 1  # past the first carrot
        s.add(db.FarmItem(owner='a', item_type='fertilizer', quantity=1))
    db.plant('a', 0, 'carrot')
    assert plot().ready_at - plot().planted_at == timedelta(minutes=48)
    farm[1]['now'] += timedelta(minutes=10)
    db.use_fertilizer('a', 0)
    assert plot().ready_at - plot().planted_at == timedelta(minutes=24)
    assert plot().wither_at - plot().ready_at == timedelta(hours=cfg.WITHER_HOURS)


def test_growing_crop_is_untouched_and_the_next_one_gains(farm):
    own_field(coins=12000, soil={0: 1})
    db.unlock_crop('a', 'wheat')
    db.plant('a', 0, 'wheat')
    keys = ('crop', 'planted_at', 'ready_at', 'wither_at', 'yield_total', 'yield_left', 'crop_seq')
    before = {key: getattr(plot(), key) for key in keys}
    db.upgrade_plot('a', 0, 1)
    assert {key: getattr(plot(), key) for key in keys} == before and plot().soil == 2
    farm[1]['now'] = before['ready_at']
    assert db.harvest('a', 0)['gained'] == 11
    db.plant('a', 0, 'wheat')
    assert (plot().yield_total, plot().ready_at - plot().planted_at) == (12, timedelta(minutes=108))


@pytest.mark.parametrize('end', ['harvest', 'harvest_all', 'uproot', 'wither'])
def test_soil_outlives_the_crop(farm, end):
    own_field(soil={0: 2})
    db.plant('a', 0, 'carrot')
    if end == 'uproot':
        db.uproot('a', 0, plot().crop_seq)
    else:
        farm[1]['now'] = plot().wither_at if end == 'wither' else plot().ready_at
        {'harvest': lambda: db.harvest('a', 0), 'harvest_all': lambda: db.harvest_all('a'),
         'wither': lambda: db.get_me('a')}[end]()
    assert plot().crop is None and plot().soil == 2


def test_friend_sees_the_soil_and_theft_rules_stand(social):
    own_field(soil={0: 3, 1: 1})
    ripe(social)
    seen = {p['slot']: p for p in db.friend_farm('b', 'a')['plots']}
    assert (seen[0]['soil'], seen[1]['soil'], seen[2]['soil']) == (3, 1, 0)
    assert not {'yield_left', 'yield_total', 'fertilizer_used'} & seen[0].keys()
    results = race([lambda t=t: db.steal(t, 'a', 0) for t in 'bcdefghi'])
    # Thirteen on the plot, half (seven) stays with the owner: six thefts of one.
    assert sum(error is None for _, error in results) == 6
    assert {error for _, error in results if error} == {'OWNER_PROTECTED'}
    assert db.harvest('a', 0)['gained'] == 7


def test_a_full_field_of_the_best_soil_fits_the_warehouse(farm):
    own_field(soil={slot: 3 for slot in range(cfg.MAX_PLOTS)})
    for slot in range(cfg.MAX_PLOTS):
        db.plant('a', slot, 'carrot')
    farm[1]['now'] += timedelta(hours=1)
    db.harvest_all('a')
    with db.Session() as s:
        assert s.scalar(select(func.sum(db.FarmWarehouse.quantity))) == 156


def test_old_database_gains_the_column_and_keeps_every_row(farm):
    own_field(coins=777)
    db.plant('a', 3, 'carrot')
    engine = farm[0]
    with engine.begin() as c:  # The table as it stood before soil existed.
        c.execute(text('ALTER TABLE farm_plots DROP COLUMN soil'))
        old = c.execute(text('SELECT * FROM farm_plots ORDER BY owner, slot')).mappings().all()
        ledger = c.execute(text('SELECT * FROM farm_coin_ledger ORDER BY id')).all()
    assert 'soil' not in old[0]
    db.init_farm_db()
    db.init_farm_db()
    column = next(c for c in inspect(engine).get_columns('farm_plots') if c['name'] == 'soil')
    assert column['nullable'] is False
    with engine.begin() as c:
        new = [dict(row) for row in c.execute(text('SELECT * FROM farm_plots ORDER BY owner, slot')).mappings()]
        assert [row.pop('soil') for row in new] == [0] * 12
        assert new == [dict(row) for row in old]
        assert c.execute(text('SELECT * FROM farm_coin_ledger ORDER BY id')).all() == ledger
        # Rolling back: the previous version inserts plots without naming soil.
        c.execute(text("INSERT INTO farm_plots (owner, slot, yield_total, yield_left, crop_seq, fertilizer_used, fruits_taken, "
                       "notified_ready_seq, updated_at) SELECT 'old', slot, yield_total, yield_left, crop_seq, fertilizer_used, "
                       "fruits_taken, notified_ready_seq, updated_at FROM farm_plots WHERE owner = 'a' AND slot = 0"))
        assert c.scalar(text("SELECT soil FROM farm_plots WHERE owner = 'old'")) == 0
    assert coins() == 777


def test_upgrade_requires_login(client):
    client.as_user(None)
    assert client.post(URL, json={'slot': 0, 'soil': 0}).status_code == 401
