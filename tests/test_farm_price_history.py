"""GET /prices/history: stored rows equal the recomputation, gaps are filled,
the series starts with the farm, nothing after today is reachable and the read writes nothing."""
from datetime import date, timedelta

import pytest
from sqlalchemy import event, func, insert, select, update

from tests.test_farm_economy import farm, client
from Backend.Controller import farm_config as cfg, farm_db as db

TODAY = '2026-12-19'


def day(offset, today=TODAY):
    return (date.fromisoformat(today) + timedelta(days=offset)).isoformat()


def open_farm(offset=-40):
    """The first day anybody opened the farm."""
    db.ensure_prices(day(offset))


def history(client, **params):
    return client.get('/api/farm/prices/history', query_string=params)


def test_every_stored_price_equals_its_recomputation(farm):
    """Stored through the normal path (/me, /shop and /warehouse all end here),
    one farm day at a time, over a year with a leap day, both DST changes and a
    new year in it. This is what makes a computed gap day trustworthy."""
    for offset in range(400):
        key = day(offset, '2027-09-01')
        farm[1]['day'] = key
        (db.get_me, db.get_shop, db.get_warehouse)[offset % 3]('a')
    with db.Session() as s:
        stored = {}
        for row in s.scalars(select(db.FarmDailyPrice)):
            stored.setdefault(row.day, {})[row.crop] = {'price': row.price, 'is_hot': bool(row.is_hot)}
    assert len(stored) == 400
    assert stored == {key: db.daily_prices(key) for key in stored}


@pytest.mark.parametrize('days', [7, 30])
def test_oldest_to_newest_ending_today_with_gaps_filled(client, farm, days):
    for offset in (0, -2, -5, -29, -40):  # the only days anybody opened the farm
        db.ensure_prices(day(offset))
    response = history(client, crop='grape', days=days)
    assert response.status_code == 200
    body = response.json
    assert {key: body[key] for key in ('ok', 'crop', 'days', 'today')} == {'ok': True, 'crop': 'grape', 'days': days, 'today': TODAY}
    assert body['points'] == [{'day': day(offset), 'price': db.daily_prices(day(offset))['grape']['price']}
                              for offset in range(1 - days, 1)]
    board = {item['slug']: item for item in client.get('/api/farm/prices').json['items']}['grape']
    assert [p['price'] for p in body['points'][-2:]] == [board['prev_price'], board['price']]


def test_a_stored_row_wins_over_the_computation(client, farm):
    db.ensure_prices(day(-3))
    with db._write_session() as s:
        s.execute(update(db.FarmDailyPrice).where(db.FarmDailyPrice.crop == 'corn').values(price=99))
    points = {p['day']: p['price'] for p in history(client, crop='corn').json['points']}
    assert points[day(-3)] == 99 and points[day(-2)] == db.daily_prices(day(-2))['corn']['price']


@pytest.mark.parametrize('days', [7, 30])
@pytest.mark.parametrize('first', [0, -1, -3, -6, -7])
def test_the_series_starts_on_the_first_stored_day(client, farm, days, first):
    open_farm(first)
    points = history(client, crop='corn', days=days).json['points']
    assert [p['day'] for p in points] == [day(o) for o in range(max(first, 1 - days), 1)]


def test_an_unopened_farm_has_only_today(client, farm):
    with db._write_session() as s:  # a stray later day is not a first day
        s.execute(insert(db.FarmDailyPrice).values(day=day(1), crop='corn', price=777, is_hot=0))
    assert history(client, crop='corn', days=30).json['points'] == [
        {'day': TODAY, 'price': db.daily_prices(TODAY)['corn']['price']}]


def test_board_shop_sale_and_history_show_one_price(client, farm):
    """Rows that differ from the recomputation, as after a change of base price."""
    for offset in (-1, 0):
        open_farm(offset)
        with db._write_session() as s:
            s.execute(update(db.FarmDailyPrice).where(
                db.FarmDailyPrice.day == day(offset), db.FarmDailyPrice.crop == 'corn').values(price=500 + offset, is_hot=0))
    item = next(i for i in client.get('/api/farm/prices').json['items'] if i['slug'] == 'corn')
    assert (item['price'], item['prev_price'], item['is_hot']) == (500, 499, False)
    assert [p['price'] for p in history(client, crop='corn').json['points']] == [499, 500]
    shop = [i for c in client.get('/api/farm/shop').json['categories'] for i in c['items'] if i['slug'] == 'corn']
    assert shop[0]['today_price'] == 500
    with db._write_session() as s:
        s.execute(insert(db.FarmWarehouse).values(owner='a', crop='corn', quantity=1))
    assert db.sell('a', [{'crop': 'corn', 'quantity': 1}])['coins_gained'] == 500


def test_seven_days_is_the_default_and_the_tail_of_thirty(client, farm):
    open_farm()
    week, month = history(client, crop='wheat').json, history(client, crop='wheat', days=30).json
    assert week['days'] == 7 and week['points'] == month['points'][-7:]


@pytest.mark.parametrize('days', ['', '0', '1', '8', '31', '-7', '+7', '07', ' 7', '7.0', '7e1', '٧', 'true', '999999999999', 'null'])
def test_only_the_two_ranges_are_accepted(client, days):
    response = history(client, crop='carrot', days=days)
    assert response.status_code == 400 and response.json['code'] == 'BAD_RANGE'


@pytest.mark.parametrize('crop', [None, '', 'nope', 'Carrot', 'fertilizer', "carrot' OR 1=1"])
def test_unknown_crop(client, crop):
    response = history(client, **({'crop': crop} if crop is not None else {}))
    assert response.status_code == 400 and response.json['code'] == 'UNKNOWN_CROP'


@pytest.mark.parametrize('days', [7, 30])
def test_no_future_day_even_when_one_is_stored_or_asked_for(client, farm, days):
    open_farm()
    tomorrow = day(1)
    with db._write_session() as s:
        s.execute(insert(db.FarmDailyPrice).values(day=tomorrow, crop='mango', price=777, is_hot=0))
    response = history(client, crop='mango', days=days, day=tomorrow, today=tomorrow, end=tomorrow, offset=-1)
    points = response.json['points']
    assert len(points) == days and max(p['day'] for p in points) == TODAY
    assert tomorrow not in response.text and '777' not in response.text
    assert set(response.json) == {'ok', 'crop', 'days', 'today', 'points'}
    assert all(set(p) == {'day', 'price'} for p in points)


def test_read_path_only_selects(client, farm):
    statements = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)
    event.listen(farm[0], 'before_cursor_execute', capture)
    try:
        for days in (7, 30):
            assert history(client, crop='durian', days=days).status_code == 200
    finally:
        event.remove(farm[0], 'before_cursor_execute', capture)
    assert len(statements) == 4 and all(s.lstrip().upper().startswith('SELECT') for s in statements)
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmDailyPrice)) == 0
        assert s.scalar(select(func.count()).select_from(db.FarmPlot)) == 0


def test_the_query_uses_the_primary_key(farm):
    with farm[0].connect() as c:
        plan = ' '.join(r[-1] for r in c.exec_driver_sql(
            "EXPLAIN QUERY PLAN SELECT day, price FROM farm_daily_prices "
            "WHERE day BETWEEN '2026-11-20' AND '2026-12-19' AND crop = 'corn'"))
    assert 'SEARCH' in plan and 'SCAN' not in plan


def test_login_is_required(client):
    client.as_user(None)
    assert history(client, crop='carrot').status_code == 401
