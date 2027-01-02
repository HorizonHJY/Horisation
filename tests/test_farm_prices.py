"""Read-only daily board, historical price compatibility and calendar boundaries."""
from datetime import date, timedelta

import pytest
from sqlalchemy import event, func, insert, select

from tests.test_farm_economy import farm, client
from Backend.Controller import farm_config as cfg, farm_db as db


@pytest.mark.parametrize(('day', 'hot', 'prices'), [
    ('2026-12-18', 'grape', [2, 3, 7, 14, 20, 27, 49, 5, 11, 29, 34, 66]),
    ('2026-12-19', 'sunflower', [2, 3, 7, 16, 22, 45, 47, 5, 12, 18, 42, 61]),
    ('2026-12-20', 'grape', [2, 3, 7, 14, 20, 32, 49, 5, 11, 29, 41, 65]),
])
def test_daily_prices_match_original_persisted_algorithm(farm, day, hot, prices):
    # Golden values of the original algorithm on the base prices of 2027-01-02.
    expected = {slug: {'price': price, 'is_hot': slug == hot}
                for slug, price in zip(cfg.CROPS, prices)}
    assert db.daily_prices(day) == db.daily_prices(day) == expected
    assert db.ensure_prices(day) == expected


@pytest.mark.parametrize('day', ['2026-12-20', '2027-01-01', '2028-03-01', '2026-03-08'])
def test_board_is_deterministic_read_only_and_matches_both_days(farm, day):
    farm[1]['day'] = day
    previous = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
    statements = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(farm[0], 'before_cursor_execute', capture)
    try:
        board = db.get_price_board()
        assert board == db.get_price_board()
    finally:
        event.remove(farm[0], 'before_cursor_execute', capture)
    assert statements and all(s.lstrip().upper().startswith('SELECT') for s in statements), 'A price board read must not write prices'
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmDailyPrice)) == 0
    today_prices, yesterday_prices = db.ensure_prices(day), db.ensure_prices(previous)
    assert board['day'] == day
    assert [item['slug'] for item in board['items']] == list(cfg.CROPS)
    assert sum(item['is_hot'] for item in board['items']) == 1
    for item in board['items']:
        slug = item['slug']
        assert item == {'slug': slug, 'zh': cfg.CROPS[slug]['zh'], 'en': cfg.CROPS[slug]['en'],
                        'category': cfg.CROPS[slug]['category'], **today_prices[slug],
                        'prev_price': yesterday_prices[slug]['price']}


def test_prices_api_returns_board_without_initializing_prices(client, farm):
    response = client.get('/api/farm/prices')
    assert response.status_code == 200
    assert response.json == {'ok': True, **db.get_price_board()}
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmDailyPrice)) == 0
    farm[1]['day'] = '2026-12-20'
    tomorrow = client.get('/api/farm/prices').json
    assert tomorrow['day'] == '2026-12-20'
    assert [item['prev_price'] for item in tomorrow['items']] == [item['price'] for item in response.json['items']]


def test_legacy_market_log_rows_remain_readable(client, monkeypatch):
    monkeypatch.setattr(db.market_db, 'identities', lambda users: {})
    with db._write_session() as s:
        s.execute(insert(db.FarmLog).values(owner='a', actor='a', kind='market_click', amount=0,
                                           created_at=db._utcnow()))
    events = client.get('/api/farm/log').json['events']
    assert len(events) == 1 and events[0]['kind'] == 'market_click'
    assert not hasattr(db, 'record_event')
    assert all(rule.rule != '/api/farm/event' for rule in client.application.url_map.iter_rules())
