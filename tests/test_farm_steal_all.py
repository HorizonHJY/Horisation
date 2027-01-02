"""POST /steal_all: one batch is exactly N single thefts, under every existing rule."""
from datetime import timedelta

import pytest
from sqlalchemy import func, insert, select, update

from tests.test_farm_concurrency import race
from tests.test_farm_harvest_all import reset, rows, stock, total
from tests.test_farm_plots import farm, client, social, ripe, set_xp
from tests.test_farm_steal import failure
from Backend.Controller import farm_config as cfg, farm_controller as routes, farm_db as db, moderation_db, xp_db

HIDDEN = {'yield_left', 'yield_total', 'fertilizer_used'}


def codes(result):
    return {plot['slot']: plot['code'] for plot in result['skipped']}


def left(owner='a'):
    with db.Session() as s:
        return dict(s.execute(select(db.FarmPlot.slot, db.FarmPlot.yield_left).where(
            db.FarmPlot.owner == owner, db.FarmPlot.crop.isnot(None))).all())


def stolen_before(count, thief='b'):
    """`count` thefts by this thief today, on crop cycles that are gone."""
    with db._write_session() as s:
        for seq in range(count):
            s.execute(insert(db.FarmSteal).values(thief=thief, owner='a', slot=5, crop_seq=100 + seq,
                                                  crop='carrot', day=db.today_key(), created_at=db._utcnow()))


def test_batch_equals_single_thefts_on_the_same_farm(client, social):
    """Field plots, a durian, a protected plot and a growing one; same rows either way."""
    start = social['now']

    def fixture():
        social['now'] = start
        set_xp('a', 30000)
        db.plant('a', 13, 'durian')
        social['now'] += timedelta(hours=46)
        for slot in (0, 1):
            db.plant('a', slot, 'carrot')
        social['now'] += timedelta(hours=1, minutes=1)
        db.plant('a', 2, 'carrot')  # ripe for 29 minutes at the end: protected
        social['now'] += timedelta(hours=1, minutes=28)
        db.plant('a', 3, 'carrot')  # still growing
        social['now'] += timedelta(minutes=1)
        db.steal('c', 'a', 0)
        client.as_user('b')

    fixture()
    singles = [client.post('/api/farm/steal', json={'owner': 'a', 'slot': slot}).json for slot in (0, 1, 13)]
    assert all(r['ok'] for r in singles)
    expected = rows('b')

    reset()
    fixture()
    batch = client.post('/api/farm/steal_all', json={'owner': 'a'}).json
    assert batch['ok'] and rows('b') == expected
    assert batch['stolen'] == [{'slot': 0, 'crop': 'carrot', 'gained': 1}, {'slot': 1, 'crop': 'carrot', 'gained': 1},
                               {'slot': 13, 'crop': 'durian', 'gained': 1}]
    assert batch['skipped'] == [{'slot': 2, 'code': 'PROTECTED'}]
    assert (batch['gained'], batch['steals_today'], batch['warehouse_count']) == (3, 3, 3)
    assert batch['farm_xp_awarded'] is True and batch['xp_delta'] == 5


def test_answer_carries_no_owner_yield_and_no_private_keys(client, social):
    ripe(social, slots=(0, 1))
    client.as_user('b')
    result = client.post('/api/farm/steal_all', json={'owner': 'a'}).json
    assert set(result) == {'ok', 'stolen', 'skipped', 'gained', 'steals_today', 'warehouse_count',
                           'farm_xp_awarded', 'xp_delta'}
    assert all(set(plot) == {'slot', 'crop', 'gained'} for plot in result['stolen'])
    farm_view = client.get('/api/farm/u/a').json
    assert not any(HIDDEN & set(plot) for plot in farm_view['plots'])


def test_one_per_plot_per_cycle(client, social):
    ripe(social, slots=(0, 1))
    client.as_user('b')
    assert client.post('/api/farm/steal_all', json={'owner': 'a'}).json['gained'] == 2
    again = client.post('/api/farm/steal_all', json={'owner': 'a'})
    assert again.status_code == 400 and again.json['code'] == 'NOTHING_TO_STEAL'
    assert left() == {0: 9, 1: 9} and total('b') == 2
    db.harvest('a', 0)
    ripe(social, slots=(0,))
    mixed = client.post('/api/farm/steal_all', json={'owner': 'a'}).json
    assert [p['slot'] for p in mixed['stolen']] == [0] and codes(mixed) == {1: 'ALREADY_STOLEN'}


def test_protection_ends_at_exactly_thirty_minutes(social):
    db.plant('a', 0, 'carrot')  # the first carrot ever is ripe after a minute
    social['now'] += timedelta(minutes=31) - timedelta(microseconds=1)
    failure(lambda: db.steal_all('b', 'a'), 'NOTHING_TO_STEAL', 400)
    social['now'] += timedelta(microseconds=1)
    assert db.steal_all('b', 'a')['gained'] == 1


def test_owner_keeps_half_of_every_plot(social):
    ripe(social, slots=(0, 1))
    for thief in 'cdefg':
        db.steal(thief, 'a', 0)
    result = db.steal_all('b', 'a')
    assert [p['slot'] for p in result['stolen']] == [1] and codes(result) == {0: 'OWNER_PROTECTED'}
    assert left() == {0: 5, 1: 9}
    with db.Session() as s:  # the refused plot does not count as a theft, nor against the daily cap
        assert s.scalar(select(func.count()).select_from(db.FarmSteal).where(db.FarmSteal.thief == 'b')) == 1
        assert s.scalar(select(func.count()).select_from(db.FarmLog).where(db.FarmLog.actor == 'b')) == 1


def test_daily_cap_stops_inside_the_batch(client, social):
    ripe(social, slots=(0, 1, 2, 3))
    stolen_before(8)
    client.as_user('b')
    result = client.post('/api/farm/steal_all', json={'owner': 'a'}).json
    assert [p['slot'] for p in result['stolen']] == [0, 1] and result['steals_today'] == cfg.STEAL_DAILY_CAP
    assert codes(result) == {2: 'DAILY_LIMIT', 3: 'DAILY_LIMIT'}
    assert left() == {0: 9, 1: 9, 2: 10, 3: 10}
    refused = client.post('/api/farm/steal_all', json={'owner': 'a'})
    assert refused.status_code == 429 and refused.json['code'] == 'DAILY_LIMIT'
    assert refused.json['params'] == {'cap': 10} and db.friend_farm('b', 'a')['steals_today'] == 10


def test_warehouse_cap_stops_inside_the_batch(client, social):
    ripe(social, slots=(0, 1))
    stock(cfg.WAREHOUSE_CAP - 1, owner='b')
    client.as_user('b')
    result = client.post('/api/farm/steal_all', json={'owner': 'a'}).json
    assert result['gained'] == 1 and result['warehouse_count'] == cfg.WAREHOUSE_CAP
    assert codes(result) == {1: 'WAREHOUSE_FULL'} and result['steals_today'] == 1
    assert left() == {0: 9, 1: 10}
    refused = client.post('/api/farm/steal_all', json={'owner': 'a'})
    assert refused.status_code == 409 and refused.json['code'] == 'WAREHOUSE_FULL'


def test_nothing_ripe_withered_or_never_opened(client, social):
    client.as_user('b')
    never = client.post('/api/farm/steal_all', json={'owner': 'a'})
    assert never.status_code == 400 and never.json['code'] == 'NOTHING_TO_STEAL'
    db.plant('a', 0, 'carrot')
    assert client.post('/api/farm/steal_all', json={'owner': 'a'}).json['code'] == 'NOTHING_TO_STEAL'
    social['now'] += timedelta(hours=49)
    assert client.post('/api/farm/steal_all', json={'owner': 'a'}).json['code'] == 'NOTHING_TO_STEAL'
    assert xp_db.get_xp('b') == 0


@pytest.mark.parametrize('owner', [None, 'c', 'nobody', 5, ['a']])
def test_friends_only(client, social, owner):
    ripe(social)
    client.as_user('b')
    response = client.post('/api/farm/steal_all', json={'owner': owner})
    assert response.status_code == 404 and response.json['code'] == 'FARM_NOT_VISIBLE'


def test_self_strangers_and_blocks(client, social):
    ripe(social)
    own = client.post('/api/farm/steal_all', json={'owner': 'a'})
    assert own.status_code == 403 and own.json['code'] == 'SELF_STEAL'
    failure(lambda: db.steal_all('outsider', 'a'), 'FARM_NOT_VISIBLE', 404)
    moderation_db.block('a', 'b')
    client.as_user('b')
    assert client.post('/api/farm/steal_all', json={'owner': 'a'}).status_code == 404
    assert left() == {0: 10}


def test_one_notice_for_the_batch_and_merged_with_the_next(client, social, monkeypatch):
    emitted, pushes = [], []
    monkeypatch.setattr(routes.socketio, 'emit', lambda *a, **kw: emitted.append((a, kw)))
    monkeypatch.setattr(routes, '_push_if_offline', lambda *a, **kw: pushes.append((a, kw)))
    ripe(social, slots=(0, 1, 2))
    client.as_user('b')
    assert client.post('/api/farm/steal_all', json={'owner': 'a'}).json['gained'] == 3
    assert emitted == [(('farm_stolen', {'thief': 'b', 'thief_display': 'Member b', 'count': 3, 'slot': 0,
                                         'crop': 'carrot'}), {'room': 'user_a'})]
    assert len(pushes) == 1 and pushes[0][0][1]['body'] == 'Member b took 3 crops from your farm.'
    # One line in the owner's log.
    assert [(e['amount'], e['crops']) for e in db.list_log('a')['events']] == [(3, [{'crop': 'carrot', 'n': 3}])]
    ripe(social, slots=(3,))
    social['now'] -= timedelta(minutes=45)  # inside the window of the batch, plot 3 made ripe by hand
    with db._write_session() as s:
        s.execute(update(db.FarmPlot).where(db.FarmPlot.slot == 3).values(ready_at=social['now'] - timedelta(hours=1)))
    assert client.post('/api/farm/steal_all', json={'owner': 'a'}).json['gained'] == 1
    assert len(emitted) == len(pushes) == 1


def test_an_unexpected_failure_rolls_the_whole_batch_back(social, monkeypatch):
    ripe(social, slots=(0, 1))
    take = db._take_one

    def second_breaks(s, thief, owner, slot, now, day):
        if slot == 1:
            raise RuntimeError('disk')
        return take(s, thief, owner, slot, now, day)
    monkeypatch.setattr(db, '_take_one', second_breaks)
    with pytest.raises(RuntimeError):
        db.steal_all('b', 'a')
    assert left() == {0: 10, 1: 10} and total('b') == 0 and db.friend_farm('b', 'a')['steals_today'] == 0


def test_one_rate_limited_write(client, social, monkeypatch):
    ripe(social)
    client.as_user('b')
    monkeypatch.setattr(routes, '_allow_write', lambda owner: False)
    assert client.post('/api/farm/steal_all', json={'owner': 'a'}).status_code == 429


@pytest.mark.parametrize('round_', range(8))
def test_batches_racing_each_other_singles_and_the_owner(social, round_):
    ripe(social, slots=(0, 1, 2))
    results = race([lambda: db.steal_all('b', 'a')] * 2 + [lambda: db.steal('b', 'a', 1),
                   lambda: db.steal_all('c', 'a'), lambda: db.harvest_all('a')])
    assert results[-1][1] is None
    assert all(error in (None, 'NOTHING_TO_STEAL', 'ALREADY_STOLEN', 'NOT_RIPE') for _, error in results)
    assert total('b') <= 3 and total('c') <= 3
    assert total() == 30  # every fruit is in exactly one warehouse
