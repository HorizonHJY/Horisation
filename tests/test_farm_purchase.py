"""A purchase number is charged once, whatever happens to the answer."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import event, func, select, text

from tests.test_farm_economy import farm, client, fund, numbered
from Backend.Controller import farm_config as cfg, farm_db as db

ITEMS = [{'item_type': 'plot'}, {'item_type': 'unlock', 'crop': 'wheat'}, {'item_type': 'fertilizer', 'quantity': 3}]


def buy(client, body):
    return client.post('/api/farm/buy', json=body)


def purchases(owner='a'):
    with db.Session() as s:
        spent = s.scalar(select(func.count()).select_from(db.FarmCoinLedger).where(
            db.FarmCoinLedger.owner == owner, db.FarmCoinLedger.kind.like('buy_%') | (db.FarmCoinLedger.kind == 'unlock_crop')))
        rows = s.scalar(select(func.count()).select_from(db.FarmPurchase).where(db.FarmPurchase.owner == owner))
    return spent, rows


@pytest.mark.parametrize('item', ITEMS)
def test_repeat_returns_the_first_result_and_charges_nothing(client, item):
    fund(amount=5000)
    body = numbered(item)
    first = buy(client, body)
    assert first.status_code == 200 and first.json['replayed'] is False
    for _ in range(3):
        again = buy(client, body)
        assert again.status_code == 200 and again.json['replayed'] is True
        for key in ('bought', 'cost', 'coins', 'items', 'unlocked'):
            assert again.json[key] == first.json[key], key
        assert len(again.json['plots']) == len(first.json['plots'])
    assert purchases() == (1, 1)


def test_repeat_succeeds_even_when_the_coins_are_gone(client):
    fund(amount=20)
    body = numbered({'item_type': 'fertilizer'})
    assert buy(client, body).json['coins'] == 0
    assert buy(client, body).json['replayed'] is True


def test_a_new_number_is_a_new_purchase(client):
    fund(amount=100)
    for _ in range(2):
        assert buy(client, numbered({'item_type': 'fertilizer'})).json['replayed'] is False
    assert client.get('/api/farm/me').json['items']['fertilizer'] == 2 and purchases() == (2, 2)


def test_a_refused_purchase_keeps_its_number_usable(client):
    body = numbered({'item_type': 'fertilizer'})
    assert buy(client, body).status_code == 402
    assert purchases() == (0, 0)
    fund(amount=20)
    result = buy(client, body)
    assert result.status_code == 200 and result.json['replayed'] is False and purchases() == (1, 1)


def test_a_number_belongs_to_one_item_and_one_player(client):
    fund(amount=5000)
    fund('b', 5000)
    body = numbered({'item_type': 'plot'})
    assert buy(client, body).status_code == 200
    other = buy(client, {'item_type': 'fertilizer', 'token': body['token']})
    assert other.status_code == 409 and other.json['code'] == 'PURCHASE_TOKEN_REUSED'
    client.as_user('b')
    assert buy(client, body).json['replayed'] is False
    assert purchases('a') == purchases('b') == (1, 1)


@pytest.mark.parametrize('token', [None, '', 'short', 'x' * 65, 'a' * 20 + '\n', '购' * 20, 12345678901234567890, [], {}])
def test_a_purchase_without_a_proper_number_is_refused(client, token):
    fund(amount=100)
    response = buy(client, {'item_type': 'fertilizer', 'token': token})
    assert response.status_code == 400 and response.json['code'] == 'BAD_PURCHASE_TOKEN'
    assert buy(client, {'item_type': 'fertilizer'}).json['code'] == 'BAD_PURCHASE_TOKEN'
    assert purchases() == (0, 0)


@pytest.mark.parametrize('table', ['farm_items', 'farm_purchases'])
def test_coins_goods_and_record_commit_or_roll_back_together(client, farm, table):
    fund(amount=100)
    client.get('/api/farm/me')

    def fail(conn, cursor, statement, *_):
        if statement.startswith('INSERT') and table in statement:
            raise RuntimeError('disk error')
    event.listen(farm[0], 'before_cursor_execute', fail)
    with pytest.raises(RuntimeError):
        db.buy_fertilizer('a', 1, 't' * 32)
    event.remove(farm[0], 'before_cursor_execute', fail)
    me = db.get_me('a')
    assert me['coins'] == 100 and me['items']['fertilizer'] == 0 and purchases() == (0, 0)
    assert db.buy_fertilizer('a', 1, 't' * 32)['replayed'] is False


def test_same_number_at_the_same_moment_is_charged_once(farm):
    fund(amount=5000)
    db.get_me('a')
    barrier = Barrier(6)

    def go(_):
        barrier.wait()
        return db.buy_plot('a', 'c' * 32)
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(go, range(6)))
    assert sorted(r['replayed'] for r in results) == [False] + [True] * 5
    assert {(r['bought']['slot'], r['coins']) for r in results} == {(cfg.START_PLOTS, 5000 - cfg.PLOT_PRICES[cfg.START_PLOTS])}
    assert purchases() == (1, 1)


def test_the_table_is_added_without_touching_existing_rows(farm):
    """A database from before this change: every older farm row survives as it was."""
    fund(amount=500)
    db.buy_plot('a')
    db.plant('a', 0, 'carrot')
    older = [t for t in db.Base.metadata.tables if t != 'farm_purchases']
    with farm[0].begin() as c:
        c.execute(text('DROP TABLE farm_purchases'))
        before = {t: c.execute(text(f'SELECT * FROM {t}')).all() for t in older}
        schema = c.execute(text("SELECT name, sql FROM sqlite_master ORDER BY name")).all()
    db.init_farm_db()
    with farm[0].connect() as c:
        assert {t: c.execute(text(f'SELECT * FROM {t}')).all() for t in older} == before
        after = c.execute(text("SELECT name, sql FROM sqlite_master WHERE tbl_name != 'farm_purchases' ORDER BY name")).all()
        assert after == schema and c.scalar(text('SELECT count(*) FROM farm_purchases')) == 0


def test_workers_starting_together_all_boot(farm, monkeypatch):
    """Another worker creates the table between this one's check and its CREATE."""
    with farm[0].begin() as c:
        c.execute(text('DROP TABLE farm_purchases'))
    raced = []

    def other_worker(conn, cursor, statement, *_):
        if 'CREATE TABLE farm_purchases' in statement and not raced:
            raced.append(True)
            cursor.execute(statement)
    event.listen(farm[0], 'before_cursor_execute', other_worker)
    db.init_farm_db()
    event.remove(farm[0], 'before_cursor_execute', other_worker)
    assert raced and purchases() == (0, 0)
