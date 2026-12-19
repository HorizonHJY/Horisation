"""Atomic farm sales, request validation, prices and ledger conservation."""
import pytest
from sqlalchemy import func, insert, select, update

from tests.test_farm_economy import farm, client, fund
from tests.test_farm_concurrency import race
from Backend.Controller import farm_db as db


def stock(owner='a', **crops):
    with db._write_session() as s:
        for crop, quantity in crops.items():
            s.execute(insert(db.FarmWarehouse).values(owner=owner, crop=crop, quantity=quantity))


def test_sale_returns_snapshot_and_today_price(client, farm):
    stock(carrot=10)
    fund(amount=7)
    price = db.ensure_prices(farm[1]['day'])['carrot']['price']
    result = client.post('/api/farm/sell', json={'items': [{'crop': 'carrot', 'quantity': 4}], 'owner': 'b'})
    assert result.status_code == 200
    data = result.json
    assert data['ok'] and data['sold'] == [{'crop': 'carrot', 'quantity': 4, 'unit_price': price, 'coins': 4 * price}]
    assert data['coins_gained'] == 4 * price and data['coins'] == 7 + 4 * price
    assert data['warehouse_count'] == 6 and data['today'] == farm[1]['day']
    assert len(data['plots']) == 6 and data['warehouse_cap'] == 200
    assert db.get_me('b')['coins'] == 0 and db.get_me('b')['warehouse_count'] == 0
    with db.Session() as s:
        assert s.get(db.FarmWarehouse, ('a', 'carrot')).quantity == 6
        rows = list(s.scalars(select(db.FarmCoinLedger).where(db.FarmCoinLedger.ref == 'carrot')))
        assert len(rows) == 1 and rows[0].kind == 'sell'
        assert rows[0].delta == 4 * price and rows[0].balance_after == data['coins']


def test_batch_mixed_persisted_prices_one_ledger_row_per_crop_and_zero_cleanup(client, farm):
    day = farm[1]['day']
    stock(carrot=3, wheat=4, durian=2)
    stock('b', carrot=1)
    db.ensure_prices(day)
    with db._write_session() as s:
        for crop, price in [('carrot', 2), ('wheat', 7), ('durian', 73)]:
            s.execute(update(db.FarmDailyPrice).where(db.FarmDailyPrice.day == day,
                db.FarmDailyPrice.crop == crop).values(price=price))
    items = [{'crop': 'carrot', 'quantity': 3}, {'crop': 'wheat', 'quantity': 2}, {'crop': 'durian', 'quantity': 2}]
    response = client.post('/api/farm/sell', json={'items': items})
    data = response.json
    assert response.status_code == 200 and data['coins_gained'] == data['coins'] == 166
    assert [item['unit_price'] for item in data['sold']] == [2, 7, 73]
    with db.Session() as s:
        rows = list(s.scalars(select(db.FarmCoinLedger).order_by(db.FarmCoinLedger.id)))
        assert [(r.kind, r.ref, r.delta, r.balance_after) for r in rows] == [
            ('sell', 'carrot', 6, 6), ('sell', 'wheat', 14, 20), ('sell', 'durian', 146, 166)]
        assert s.get(db.FarmWarehouse, ('a', 'carrot')) is None
        assert s.get(db.FarmWarehouse, ('a', 'durian')) is None
        assert s.get(db.FarmWarehouse, ('a', 'wheat')).quantity == 2
        assert s.get(db.FarmWarehouse, ('b', 'carrot')).quantity == 1
    warehouse = client.get('/api/farm/warehouse').json
    assert warehouse['items'] == [{'crop': 'wheat', 'quantity': 2, 'today_price': 7, 'is_hot': db.ensure_prices(day)['wheat']['is_hot']}]
    assert warehouse['total'] == 2


@pytest.mark.parametrize('have', [0, 1])
def test_insufficient_batch_rolls_back_earlier_stock_credits_and_price_initialization(client, farm, have):
    stock(carrot=3, wheat=have)
    result = client.post('/api/farm/sell', json={'items': [
        {'crop': 'carrot', 'quantity': 3}, {'crop': 'wheat', 'quantity': 2}]})
    assert result.status_code == 400 and result.json['code'] == 'NOT_ENOUGH_STOCK'
    assert result.json['params'] == {'crop': 'wheat', 'have': have}
    with db.Session() as s:
        assert s.get(db.FarmWarehouse, ('a', 'carrot')).quantity == 3
        assert s.get(db.FarmWarehouse, ('a', 'wheat')).quantity == have
        assert s.scalar(select(func.count()).select_from(db.FarmCoinLedger)) == 0
        assert s.scalar(select(func.count()).select_from(db.FarmDailyPrice)) == 0
        assert s.get(db.FarmCoins, 'a') is None


def test_missing_stock_is_not_enough(client):
    response = client.post('/api/farm/sell', json={'items': [{'crop': 'carrot', 'quantity': 1}]})
    assert response.status_code == 400 and response.json['params'] == {'crop': 'carrot', 'have': 0}


@pytest.mark.parametrize('items', [None, [], {}, 'carrot', [None], [True], [{}],
    [{'crop': 'carrot', 'quantity': 0}], [{'crop': 'carrot', 'quantity': -1}],
    [{'crop': 'carrot', 'quantity': True}], [{'crop': 'carrot', 'quantity': 1.5}],
    [{'crop': 'carrot', 'quantity': '1'}], [{'crop': 'carrot', 'quantity': 10**100}],
    [{'crop': 'unknown', 'quantity': 1}], [{'crop': [], 'quantity': 1}],
    [{'crop': {}, 'quantity': 1}], [{'crop': None, 'quantity': 1}],
    [{'crop': 'carrot', 'quantity': 1}, {'crop': 'carrot', 'quantity': 2}]])
def test_bad_items_400_and_no_writes(client, items):
    stock(carrot=5)
    response = client.post('/api/farm/sell', json={'items': items})
    assert response.status_code == 400 and response.json['code'] == 'BAD_ITEMS'
    with db.Session() as s:
        assert s.get(db.FarmWarehouse, ('a', 'carrot')).quantity == 5
        assert s.scalar(select(func.count()).select_from(db.FarmCoinLedger)) == 0


@pytest.mark.parametrize('body', ['', '{', 'null', '[]', 'true', '"carrot"'])
def test_invalid_json_or_nonobject_400(client, body):
    response = client.post('/api/farm/sell', data=body, content_type='application/json')
    assert response.status_code == 400 and response.json['code'] == 'BAD_ITEMS'


def test_sell_requires_login(client):
    client.as_user(None)
    assert client.post('/api/farm/sell', json={'items': []}).status_code == 401


def test_sell_rate_limit_shared_with_other_writes_and_recovers(client, farm):
    for _ in range(19):
        assert client.post('/api/farm/sell', json={'items': []}).status_code == 400
    assert client.post('/api/farm/event', json={'kind': 'market_click'}).status_code == 204
    response = client.post('/api/farm/sell', json={'items': []})
    assert response.status_code == 429 and response.json['code'] == 'RATE_LIMITED'
    farm[1]['mono'] += 60
    assert client.post('/api/farm/sell', json={'items': []}).status_code == 400


def test_sales_use_new_chicago_day_prices(farm):
    stock(wheat=2)
    old_day = farm[1]['day']
    db.ensure_prices(old_day)
    with db._write_session() as s:
        s.execute(update(db.FarmDailyPrice).where(db.FarmDailyPrice.day == old_day,
            db.FarmDailyPrice.crop == 'wheat').values(price=99))
    farm[1]['day'] = '2026-12-20'
    result = db.sell('a', [{'crop': 'wheat', 'quantity': 2}])
    assert result['sold'][0]['unit_price'] == db.ensure_prices('2026-12-20')['wheat']['price'] != 99
    assert result['today'] == '2026-12-20'


def test_parallel_sales_cannot_double_spend_stock(farm):
    stock(wheat=5)
    results = race([lambda: db.sell('a', [{'crop': 'wheat', 'quantity': 4}])] * 2)
    assert sorted(error or 'OK' for _, error in results) == ['NOT_ENOUGH_STOCK', 'OK']
    assert db.get_me('a')['warehouse_count'] == 1
    assert db.get_me('a')['coins'] == 4 * db.ensure_prices(farm[1]['day'])['wheat']['price']
