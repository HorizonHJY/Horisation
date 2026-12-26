"""Farm PR1: isolated SQLite economy, route contracts and real writer races."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Barrier
from uuid import uuid4

import pytest
from flask import Flask
from sqlalchemy import create_engine, event, func, inspect, select, text, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Controller import auth_controller, farm_config as cfg, farm_controller, farm_db as db, xp_db


@pytest.fixture
def farm(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/farm.db', connect_args={'check_same_thread': False, 'timeout': 30})
    event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
    for module in (db, xp_db):
        monkeypatch.setattr(module, 'engine', engine)
        monkeypatch.setattr(module, 'Session', sessionmaker(bind=engine))
    clock = {'now': datetime(2026, 12, 19, 18), 'day': '2026-12-19', 'mono': 1000.0}
    monkeypatch.setattr(db, '_utcnow', lambda: clock['now'])
    monkeypatch.setattr(db, 'today_key', lambda: clock['day'])
    monkeypatch.setattr(farm_controller, 'monotonic', lambda: clock['mono'])
    monkeypatch.setattr(farm_controller, '_write_times', {})
    monkeypatch.setattr(farm_controller, '_last_prune', 0)
    db.init_farm_db()
    xp_db.init_xp_db()
    yield engine, clock
    # Every scenario, including failure/race scenarios, must preserve the full
    # ledger chain, not just the final SUM(delta) == balance invariant.
    with db.Session() as s:
        for coins in s.scalars(select(db.FarmCoins)):
            running = 0
            for row in s.scalars(select(db.FarmCoinLedger).where(
                    db.FarmCoinLedger.owner == coins.owner).order_by(db.FarmCoinLedger.id)):
                running += row.delta
                assert row.balance_after == running
                assert running >= 0
            assert running == coins.balance
    engine.dispose()


@pytest.fixture
def client(farm, monkeypatch):
    users = {'a': {'username': 'a', 'role': 'horizon'}, 'b': {'username': 'b', 'role': 'horizon'}}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    app = Flask(__name__)
    app.secret_key = 'farm-test'
    app.register_blueprint(farm_controller.farm_bp)
    client = app.test_client()

    def as_user(user):
        with client.session_transaction() as session:
            session['session_token'] = user
    client.as_user = as_user
    as_user('a')
    return client


def numbered(item):
    """A purchase as the page sends it, with its own number."""
    return {**item, 'token': uuid4().hex}


def fund(owner='a', amount=1000):
    with db._write_session() as s:
        db._credit(s, owner, amount, 'sell', 'test-funding')


def set_xp(owner, amount):
    with xp_db.Session() as s:
        s.merge(xp_db.UserXP(username=owner, xp=amount))
        s.commit()


def test_schema_is_additive_idempotent_and_indexed(farm):
    db.init_farm_db()
    inspector = inspect(farm[0])
    assert set(db.Base.metadata.tables) == {
        'farm_plots', 'farm_coins', 'farm_coin_ledger', 'farm_warehouse', 'farm_items',
        'farm_crop_unlocks', 'farm_steals', 'farm_log', 'farm_daily_prices',
        'farm_purchases',
    }
    assert 'farm_daily_xp' not in inspector.get_table_names()
    assert inspector.get_pk_constraint('farm_plots')['constrained_columns'] == ['owner', 'slot']
    assert inspector.get_pk_constraint('farm_daily_prices')['constrained_columns'] == ['day', 'crop']
    indexes = {i['name'] for table in db.Base.metadata.tables for i in inspector.get_indexes(table)}
    assert indexes == {'ix_farm_plots_ready', 'ix_farm_ledger_owner', 'uq_farm_steal',
                       'ix_farm_steals_thief_day', 'ix_farm_log_owner'}
    with farm[0].connect() as c:
        assert c.scalar(text('PRAGMA journal_mode')) == 'wal'


@pytest.mark.parametrize(('method', 'path'), [('get', '/me'), ('get', '/shop'), ('get', '/warehouse'), ('post', '/buy')])
def test_auth_required(client, method, path):
    client.as_user(None)
    assert getattr(client, method)('/api/farm' + path).status_code == 401


def test_new_farm_snapshot_and_lazy_initialization(client):
    me = client.get('/api/farm/me').get_json()
    assert me['ok'] and me['coins'] == 0 and me['level'] == 1
    assert [p['slot'] for p in me['plots']] == list(range(6))
    assert all(p['state'] == 'empty' and p['yield_left'] == 0 for p in me['plots'])
    assert all(p['ready_at'] is None and p['seconds_to_ready'] == 0 for p in me['plots'])
    assert me['unlocked'] == ['carrot'] and me['free_seeds'] == {'durian': 0}
    assert (me['warehouse_count'], me['warehouse_cap'], me['steals_today'], me['steal_cap']) == (0, 200, 0, 10)
    assert me['items'] == {'fertilizer': 0} and me['today'] == '2026-12-19'
    assert client.get('/api/farm/me').get_json() == me


def test_shop_categories_fields_level_unlock_and_counts(client):
    set_xp('a', 450)
    with db._write_session() as s:
        s.execute(insert(db.FarmPlot).values(owner='a', slot=0, crop='carrot'))
    shop = client.get('/api/farm/shop').get_json()
    assert [c['key'] for c in shop['categories']] == cfg.SHOP_CATEGORIES
    assert shop['prices_day'] == '2026-12-19'
    items = {i['slug']: i for c in shop['categories'] for i in c['items']}
    assert items['carrot']['planted_now'] == 1 and items['carrot']['limit'] is None and not items['carrot']['tree']
    assert items['durian']['limit'] is None and items['durian']['tree'] and items['durian']['unlock_level'] == 6
    assert items['watermelon']['unlocked'] and items['watermelon']['unlock_price'] is None
    assert not items['grape']['unlocked'] and items['wheat']['unlock_price'] == 50
    assert items['plot'] == {'slug': 'plot', 'next_slot': 6, 'price': 100}
    assert items['fertilizer'] == {'slug': 'fertilizer', 'category': 'items', 'price': 20, 'minutes': 60}
    assert sum(i['is_hot'] for i in items.values() if 'is_hot' in i) == 1


def test_warehouse_prices_stock_and_owner_isolation(client):
    assert client.get('/api/farm/warehouse').get_json() == {'ok': True, 'items': [], 'total': 0, 'cap': 200}
    with db._write_session() as s:
        s.execute(insert(db.FarmWarehouse), [
            {'owner': 'a', 'crop': 'wheat', 'quantity': 17},
            {'owner': 'a', 'crop': 'carrot', 'quantity': 0},
            {'owner': 'b', 'crop': 'wheat', 'quantity': 199},
        ])
        s.execute(update(db.FarmDailyPrice).where(db.FarmDailyPrice.day == '2026-12-19',
            db.FarmDailyPrice.crop == 'wheat').values(price=37, is_hot=1))
    warehouse = client.get('/api/farm/warehouse').get_json()
    assert warehouse == {'ok': True, 'items': [{'crop': 'wheat', 'quantity': 17, 'today_price': 37, 'is_hot': True}], 'total': 17, 'cap': 200}
    assert client.get('/api/farm/me').get_json()['warehouse_count'] == 17
    client.as_user('b')
    assert client.get('/api/farm/warehouse').get_json()['total'] == 199


def test_buy_all_plots_exact_costs_and_max(client):
    fund(amount=sum(cfg.PLOT_PRICES.values()))
    for slot, cost in cfg.PLOT_PRICES.items():
        response = client.post('/api/farm/buy', json=numbered({'item_type': 'plot'}))
        result = response.get_json()
        assert response.status_code == 200 and result['cost'] == cost
        assert result['bought'] == {'item_type': 'plot', 'slot': slot}
        assert len(result['plots']) == slot + 1
    response = client.post('/api/farm/buy', json=numbered({'item_type': 'plot'}))
    assert response.status_code == 400 and response.get_json()['code'] == 'MAX_PLOTS'
    assert client.get('/api/farm/me').get_json()['coins'] == 0
    plot = client.get('/api/farm/shop').get_json()['categories'][-1]['items'][-1]
    assert plot['next_slot'] is None and plot['price'] is None


@pytest.mark.parametrize('body', [{'item_type': 'plot'}, {'item_type': 'unlock', 'crop': 'soybean'}, {'item_type': 'fertilizer', 'quantity': 2}])
def test_insufficient_coins_roll_back_every_side_effect(client, body):
    client.get('/api/farm/me')
    before = client.get('/api/farm/me').get_json()
    response = client.post('/api/farm/buy', json=numbered(body))
    assert response.status_code == 402 and response.get_json()['code'] == 'INSUFFICIENT_COINS'
    assert response.get_json()['params']['have'] == 0
    assert client.get('/api/farm/me').get_json() == before
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmCoinLedger)) == 0
        assert s.scalar(select(func.count()).select_from(db.FarmItem)) == 0


def test_unlock_is_once_and_fruit_never_sold_for_coins(client):
    fund(amount=200)
    response = client.post('/api/farm/buy', json=numbered({'item_type': 'unlock', 'crop': 'soybean'}))
    assert response.status_code == 200
    assert response.get_json()['cost'] == 150 and response.get_json()['coins'] == 50
    assert response.get_json()['unlocked'] == ['carrot', 'soybean']
    for slug in ('carrot', 'soybean'):
        response = client.post('/api/farm/buy', json=numbered({'item_type': 'unlock', 'crop': slug}))
        assert response.status_code == 400 and response.get_json()['code'] == 'ALREADY_UNLOCKED'
    for slug in ('strawberry', 'watermelon', 'grape', 'mango', 'durian'):
        response = client.post('/api/farm/buy', json=numbered({'item_type': 'unlock', 'crop': slug}))
        assert response.status_code == 403 and response.get_json()['code'] == 'LEVEL_ONLY_CROP'
    with db.Session() as s:
        row = s.get(db.FarmCropUnlock, ('a', 'soybean'))
        assert row.source == 'coins' and row.free_seeds == 0


def test_fertilizer_default_bulk_and_updated_me(client):
    fund(amount=100)
    first = client.post('/api/farm/buy', json=numbered({'item_type': 'fertilizer'})).get_json()
    assert first['cost'] == 20 and first['items']['fertilizer'] == 1
    again = client.post('/api/farm/buy', json=numbered({'item_type': 'fertilizer', 'quantity': 4})).get_json()
    assert again['coins'] == 0 and again['items']['fertilizer'] == 5 and again['cost'] == 80
    assert again['bought'] == {'item_type': 'fertilizer', 'quantity': 4}
    assert len(again['plots']) == 6 and again['warehouse_count'] == 0


@pytest.mark.parametrize('body', [None, [], 'plot', 1, True, {}, {'item_type': []}, {'item_type': 'seed'},
    {'item_type': 'unlock'}, {'item_type': 'unlock', 'crop': []}, {'item_type': 'unlock', 'crop': 'nope'}])
def test_invalid_buy_objects(client, body):
    response = client.post('/api/farm/buy', data=json.dumps(numbered(body) if isinstance(body, dict) else body), content_type='application/json')
    assert response.status_code == 400 and response.get_json()['code'] == 'BAD_ITEM'


@pytest.mark.parametrize('quantity', [0, -1, True, 1.5, '2', None, [], {}, 10**100])
def test_invalid_fertilizer_quantity(client, quantity):
    response = client.post('/api/farm/buy', json=numbered({'item_type': 'fertilizer', 'quantity': quantity}))
    assert response.status_code == 400 and response.get_json()['code'] == 'BAD_ITEM'


def test_owner_from_session_not_body(client):
    fund('b', 1000)
    response = client.post('/api/farm/buy', json=numbered({'item_type': 'plot', 'owner': 'b'}))
    assert response.status_code == 402
    client.as_user('b')
    assert client.get('/api/farm/me').get_json()['coins'] == 1000


@pytest.mark.parametrize(('xp', 'expected'), [(0, []), (100, ['strawberry']), (450, ['strawberry', 'watermelon']),
    (1500, ['strawberry', 'watermelon', 'grape']), (4000, ['strawberry', 'watermelon', 'grape', 'mango']),
    (30000, ['strawberry', 'watermelon', 'grape', 'mango', 'durian'])])
def test_level_unlocks(client, xp, expected):
    set_xp('a', xp)
    result = client.get('/api/farm/me').get_json()
    assert result['unlocked'] == ['carrot', *expected]
    assert result['free_seeds']['durian'] == int(xp >= 30000)


def test_level_grants_never_replenish_consumed_sapling_or_revoke(farm):
    db.ensure_level_unlocks('a', 6)
    with db._write_session() as s:
        s.execute(update(db.FarmCropUnlock).where(db.FarmCropUnlock.owner == 'a',
            db.FarmCropUnlock.crop == 'durian', db.FarmCropUnlock.free_seeds > 0).values(free_seeds=0))
    db.ensure_level_unlocks('a', 6)
    db.ensure_level_unlocks('a', 1)
    me = db.get_me('a')
    assert 'durian' in me['unlocked'] and me['free_seeds']['durian'] == 0


def test_prices_day_bounds_hot_and_persistence(farm):
    prices = db.ensure_prices('2026-12-19')
    assert prices == db.ensure_prices('2026-12-19') and set(prices) == set(cfg.CROPS)
    assert sum(p['is_hot'] for p in prices.values()) == 1
    for slug, p in prices.items():
        base = cfg.crop(slug)['base_price']
        assert type(p['price']) is int and p['price'] >= 1
        if p['is_hot']:
            assert p['price'] == cfg._rhu(base * 1.2)
        else:
            assert math.floor(base * 0.9) <= p['price'] <= math.ceil(base * 1.1)
    hots = {next(slug for slug, p in db.ensure_prices(f'2026-12-{day:02d}').items() if p['is_hot']) for day in range(1, 20)}
    assert len(hots) > 1


def test_prices_deterministic_across_python_hash_seeds(tmp_path, farm):
    code = '''
import json, sys
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from Backend.Controller import farm_db as db
db.engine = create_engine('sqlite:///' + sys.argv[1])
db.Session = sessionmaker(bind=db.engine)
db.init_farm_db()
print(json.dumps(db.ensure_prices('2026-12-19'), sort_keys=True))
'''
    results = []
    for seed in ('1', '98765'):
        proc = subprocess.run([sys.executable, '-c', code, str(tmp_path / f'{seed}.db')],
            cwd=Path(__file__).resolve().parents[1], env={**os.environ, 'PYTHONHASHSEED': seed},
            capture_output=True, text=True, check=True)
        results.append(json.loads(proc.stdout))
    assert results[0] == results[1] == db.ensure_prices('2026-12-19')


def test_chicago_business_day_used_consistently(client, farm):
    farm[1]['now'] = datetime(2026, 12, 20, 0, 30)  # Still Dec 19 in Chicago.
    assert client.get('/api/farm/me').get_json()['today'] == '2026-12-19'
    assert client.get('/api/farm/shop').get_json()['prices_day'] == '2026-12-19'
    farm[1]['now'] += timedelta(hours=6)
    farm[1]['day'] = '2026-12-20'
    assert client.get('/api/farm/me').get_json()['today'] == '2026-12-20'
    assert client.get('/api/farm/shop').get_json()['prices_day'] == '2026-12-20'


def test_rate_limit_shared_per_user_expires_and_does_not_limit_reads(client, farm):
    for _ in range(20):
        assert client.post('/api/farm/buy', json=numbered({'item_type': 'bad'})).status_code == 400
    assert client.post('/api/farm/buy', json=numbered({'item_type': 'plot'})).status_code == 429
    assert client.get('/api/farm/me').status_code == 200
    client.as_user('b')
    assert client.post('/api/farm/buy', json=numbered({})).status_code == 400
    client.as_user('a')
    farm[1]['mono'] += 60
    assert client.post('/api/farm/buy', json=numbered({})).status_code == 400
    farm[1]['mono'] += 61
    client.post('/api/farm/buy', json=numbered({}))
    assert 'b' not in farm_controller._write_times


def test_write_transaction_starts_immediate_before_reads(farm):
    statements = []
    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)
    event.listen(farm[0], 'before_cursor_execute', capture)
    try:
        db.ensure_prices('2026-12-19')
    finally:
        event.remove(farm[0], 'before_cursor_execute', capture)
    assert statements[0] == 'BEGIN IMMEDIATE'


def race(count, action):
    barrier = Barrier(count)
    def run(_):
        barrier.wait(timeout=10)
        try:
            return action()
        except db.FarmError as error:
            return error.code
    with ThreadPoolExecutor(max_workers=count) as pool:
        return list(pool.map(run, range(count)))


def test_ten_debits_cannot_double_spend(farm):
    fund(amount=50)
    def debit():
        with db._write_session() as s:
            db._debit(s, 'a', 10, 'buy_seed', 'wheat')
        return 'ok'
    results = race(10, debit)
    assert results.count('ok') == 5 and results.count('INSUFFICIENT_COINS') == 5
    assert db.get_me('a')['coins'] == 0
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmCoinLedger).where(db.FarmCoinLedger.delta < 0)) == 5


def test_concurrent_prices_one_hot_and_twelve_rows(farm):
    results = race(4, lambda: db.ensure_prices('2026-12-19'))
    assert all(result == results[0] for result in results)
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmDailyPrice)) == 12
        assert s.scalar(select(func.sum(db.FarmDailyPrice.is_hot))) == 1


def test_concurrent_last_plot_never_over_cap(farm):
    fund(amount=10000)
    for _ in range(5):
        db.buy_plot('a')
    results = race(2, lambda: db.buy_plot('a'))
    assert sum(isinstance(result, dict) for result in results) == 1
    assert results.count('MAX_PLOTS') == 1
    me = db.get_me('a')
    assert len(me['plots']) == 12 and me['coins'] == 4000


def test_concurrent_unlock_only_charged_once(farm):
    fund(amount=100)
    results = race(2, lambda: db.unlock_crop('a', 'wheat'))
    assert results.count('ALREADY_UNLOCKED') == 1
    assert db.get_me('a')['coins'] == 50


def test_concurrent_fertilizer_cannot_double_spend(farm):
    fund(amount=20)
    results = race(2, lambda: db.buy_fertilizer('a'))
    assert results.count('INSUFFICIENT_COINS') == 1
    me = db.get_me('a')
    assert me['coins'] == 0 and me['items']['fertilizer'] == 1


def test_concurrent_level_grants_one_free_sapling(farm):
    race(4, lambda: db.ensure_level_unlocks('a', 6))
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmCropUnlock)) == 5
        assert s.get(db.FarmCropUnlock, ('a', 'durian')).free_seeds == 1


def test_failure_after_debit_rolls_back_ledger_and_balance(farm, monkeypatch):
    fund(amount=100)
    original = db._me_snapshot
    def fail(*args):
        raise RuntimeError('simulate failure after all writes')
    monkeypatch.setattr(db, '_me_snapshot', fail)
    with pytest.raises(RuntimeError):
        db.buy_fertilizer('a')
    monkeypatch.setattr(db, '_me_snapshot', original)
    me = db.get_me('a')
    assert me['coins'] == 100 and me['items']['fertilizer'] == 0


def test_farm_xp_rule_registered_but_pr1_never_awards(client):
    assert xp_db.RULES['farm_daily'] == (5, 1)
    fund(amount=20)
    client.post('/api/farm/buy', json=numbered({'item_type': 'fertilizer'}))
    with xp_db.Session() as s:
        assert s.scalar(select(func.count()).select_from(xp_db.XPEvent)) == 0


def test_concurrent_first_plot_cannot_double_spend(farm):
    fund(amount=100)
    results = race(2, lambda: db.buy_plot('a'))
    assert results.count('INSUFFICIENT_COINS') == 1
    me = db.get_me('a')
    assert len(me['plots']) == 7 and me['coins'] == 0


def test_steal_count_is_scoped_to_caller_and_business_day(client):
    with db._write_session() as s:
        s.execute(insert(db.FarmSteal), [
            {'thief': 'a', 'owner': 'b', 'slot': 0, 'crop_seq': 1, 'crop': 'carrot', 'day': '2026-12-19'},
            {'thief': 'a', 'owner': 'b', 'slot': 1, 'crop_seq': 1, 'crop': 'carrot', 'day': '2026-12-18'},
            {'thief': 'b', 'owner': 'a', 'slot': 0, 'crop_seq': 1, 'crop': 'carrot', 'day': '2026-12-19'},
        ])
    assert client.get('/api/farm/me').get_json()['steals_today'] == 1


def test_zero_debit_is_auditable_and_negative_amounts_rejected(farm):
    with db._write_session() as s:
        assert db._debit(s, 'a', 0, 'buy_seed', 'durian:free') == 0
    for value in (-1, True, 1.5, 1 << 63):
        with pytest.raises(ValueError), db._write_session() as s:
            db._debit(s, 'a', value, 'buy_seed', 'invalid')
    with db.Session() as s:
        rows = list(s.scalars(select(db.FarmCoinLedger)))
        assert len(rows) == 1 and rows[0].delta == 0 and rows[0].balance_after == 0


def test_integer_overflow_cannot_corrupt_ledger(farm):
    fund(amount=(1 << 63) - 1)
    with pytest.raises(ValueError), db._write_session() as s:
        db._credit(s, 'a', 1, 'sell', 'overflow')
    assert db.get_me('a')['coins'] == (1 << 63) - 1
