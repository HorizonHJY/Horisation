"""Farm PR2 route contracts, UTC state boundaries, inventory and daily XP."""
from datetime import timedelta

import pytest
from sqlalchemy import func, insert, select, update
from sqlalchemy.orm import sessionmaker

from tests.test_farm_economy import farm, client, fund, set_xp
from Backend.Controller import farm_db as db, farm_controller as routes, market_db, moderation_db, xp_db


@pytest.fixture
def social(farm, monkeypatch):
    engine, clock = farm
    for module in (market_db, moderation_db):
        monkeypatch.setattr(module, 'engine', engine)
        monkeypatch.setattr(module, 'Session', sessionmaker(bind=engine))
    market_db.Base.metadata.create_all(engine, tables=[market_db.User.__table__, market_db.Friendship.__table__])
    moderation_db.Base.metadata.create_all(engine, tables=[moderation_db.Block.__table__])
    names = list('abcdefghijkl') + ['outsider']
    with market_db.Session.begin() as s:
        s.add_all(market_db.User(username=n, password='test', display_name=f'Member {n}', avatar_url=f'/{n}.png') for n in names)
        s.add_all(market_db.Friendship(user_a='a', user_b=n) for n in names[1:-1])
    return clock


def ripe(clock, owner='a', slots=(0,), crop='carrot'):
    for slot in slots:
        db.plant(owner, slot, crop)
    clock['now'] += timedelta(hours=db.cfg.CROPS[crop]['hours'], minutes=30)


@pytest.mark.parametrize(('offset', 'state'), [(0, 'growing'), (3599, 'growing'), (3600, 'ripe'),
    (176399, 'ripe'), (176400, 'withered_cleared')])
def test_pure_normal_state_table(farm, offset, state):
    now = farm[1]['now']
    row = db.FarmPlot(crop='carrot', ready_at=now + timedelta(hours=1), wither_at=now + timedelta(hours=49))
    assert db.plot_state(row, now + timedelta(seconds=offset)) == state
    assert row.crop == 'carrot'  # projection has no mutation
    assert db.plot_state(db.FarmPlot(), now) == 'empty'


@pytest.mark.parametrize(('method', 'path'), [('post', '/plant'), ('post', '/harvest'), ('post', '/steal'),
    ('post', '/use_item'), ('post', '/plant_all'), ('post', '/harvest_all'), ('post', '/steal_all'), ('get', '/prices'), ('get', '/friends'), ('get', '/u/b'), ('get', '/log')])
def test_new_routes_require_login(client, method, path):
    client.as_user(None)
    assert getattr(client, method)('/api/farm' + path).status_code == 401


@pytest.mark.parametrize('slot', [None, -1, 14, True, 1.5, '0', [], {}, 10**100])
def test_slot_validation_on_all_writes(client, slot):
    for route, fields in [('plant', {'crop': 'carrot'}), ('harvest', {}), ('steal', {'owner': 'b'}),
                          ('use_item', {'item_type': 'fertilizer'})]:
        response = client.post('/api/farm/' + route, json={'slot': slot, **fields})
        assert response.status_code == 400 and response.json['code'] == 'BAD_SLOT'


def test_plant_snapshot_sequence_cost_and_owner_isolation(client, farm):
    fund(amount=100)
    db.unlock_crop('a', 'wheat')
    result = client.post('/api/farm/plant', json={'slot': 0, 'crop': 'wheat', 'owner': 'b'}).json
    assert result['ok'] and result['coins'] == 49
    plot = result['planted']
    assert (plot['state'], plot['yield_left'], plot['crop_seq'], plot['seconds_to_ready']) == ('growing', 10, 1, 7200)
    assert plot['wither_at'] == '2026-12-21T20:00:00Z' and plot['protected_until'] == '2026-12-19T20:30:00Z'
    assert all(p['state'] == 'empty' for p in db.get_me('b')['plots'])
    assert client.post('/api/farm/plant', json={'slot': 0, 'crop': 'carrot'}).json['code'] == 'PLOT_NOT_EMPTY'
    assert client.post('/api/farm/plant', json={'slot': 6, 'crop': 'carrot'}).status_code == 404
    assert client.post('/api/farm/harvest', json={'slot': 0}).json['code'] == 'NOT_RIPE'
    assert client.post('/api/farm/harvest', json={'slot': 1}).json['code'] == 'PLOT_EMPTY'


@pytest.mark.parametrize('crop', [None, 'nope', [], {}, True])
def test_unknown_crop(client, crop):
    r = client.post('/api/farm/plant', json={'slot': 0, 'crop': crop})
    assert r.status_code == 400 and r.json['code'] == 'UNKNOWN_CROP'


@pytest.mark.parametrize('crop', ['wheat', 'strawberry', 'watermelon', 'grape', 'mango', 'durian'])
def test_locked_crops_reject_even_with_coins(client, crop):
    fund(amount=10000)
    r = client.post('/api/farm/plant', json={'slot': 0, 'crop': crop})
    assert r.status_code == 403 and r.json['code'] == 'CROP_LOCKED'
    assert db.get_me('a')['coins'] == 10000


def test_fruit_level_rechecked_when_prior_unlock_remains(farm):
    set_xp('a', 100)
    fund(amount=10)
    db.get_me('a')
    set_xp('a', 0)
    with pytest.raises(db.FarmError, match='not unlocked'):
        db.plant('a', 0, 'strawberry')


def test_no_same_crop_limit_and_expired_settle(farm):
    clock = farm[1]
    for slot in range(6):
        db.plant('a', slot, 'carrot')  # every plot of the field, no cap
    assert db.get_shop('a')['categories'][0]['items'][0]['planted_now'] == 6
    clock['now'] += timedelta(hours=49)
    assert db.get_shop('a')['categories'][0]['items'][0]['planted_now'] == 0
    assert db.plant('a', 3, 'carrot')['planted']['crop_seq'] == 2
    assert db.get_me('a')['plots'][0]['crop'] is None
    with db.Session() as s:
        assert s.get(db.FarmPlot, ('a', 0)).crop is None
    assert db.plant('a', 0, 'carrot')['planted']['crop_seq'] == 2


def test_harvest_capacity_rollback_and_upsert(client, farm):
    ripe(farm[1], slots=(0, 1))
    with db._write_session() as s:
        s.execute(insert(db.FarmWarehouse).values(owner='a', crop='wheat', quantity=191))
    blocked = client.post('/api/farm/harvest', json={'slot': 0})
    assert blocked.status_code == 409 and blocked.json['params'] == {'space': 9}
    assert xp_db.get_xp('a') == 0 and db.get_me('a')['plots'][0]['yield_left'] == 10
    with db._write_session() as s:
        s.execute(update(db.FarmWarehouse).values(quantity=180))
    for slot in (0, 1):
        response = client.post('/api/farm/harvest', json={'slot': slot})
        assert response.status_code == 200 and response.json['gained'] == 10
    assert db.get_me('a')['warehouse_count'] == 200
    with db.Session() as s:
        assert s.get(db.FarmWarehouse, ('a', 'carrot')).quantity == 20


def test_daily_xp_shared_by_harvest_and_steal_and_day_rollover(client, social):
    ripe(social)
    first = client.post('/api/farm/harvest', json={'slot': 0}).json
    assert first['farm_xp_awarded'] and first['xp_delta'] == 5
    # Align the XP event with the simulated farm day, not the machine's date.
    with xp_db.Session.begin() as s:
        s.execute(update(xp_db.XPEvent).values(created_at=social['now']))
    ripe(social, owner='b')
    second = client.post('/api/farm/steal', json={'owner': 'b', 'slot': 0}).json
    assert not second['farm_xp_awarded'] and second['xp_delta'] == 0
    social['day'] = '2026-12-20'
    social['now'] += timedelta(hours=24)
    ripe(social, slots=(1,))
    third = client.post('/api/farm/harvest', json={'slot': 1}).json
    assert third['farm_xp_awarded'] and xp_db.get_xp('a') == 10
    with xp_db.Session() as s:
        assert s.scalar(select(func.count()).select_from(xp_db.XPEvent).where(xp_db.XPEvent.kind == 'farm_daily')) == 2


def test_fertilizer_shortens_timestamps_and_protection(client, social):
    fund(amount=60)
    db.buy_fertilizer('a', 3)
    # This test exercises normal growth, not the first-carrot tutorial.
    with db._write_session() as s:
        s.execute(update(db.FarmPlot).where(db.FarmPlot.owner == 'a', db.FarmPlot.slot == 0).values(crop_seq=1))
    db.plant('a', 0, 'carrot')
    social['now'] += timedelta(minutes=30)
    result = client.post('/api/farm/use_item', json={'item_type': 'fertilizer', 'slot': 0}).json
    assert result['items']['fertilizer'] == 2 and result['new_ready_at'] == '2026-12-19T18:30:00Z'
    assert result['plots'][0]['state'] == 'ripe' and result['plots'][0]['wither_at'] == '2026-12-21T18:30:00Z'
    r = client.post('/api/farm/use_item', json={'item_type': 'fertilizer', 'slot': 0})
    assert r.json['code'] == 'ALREADY_RIPE'
    client.as_user('b')
    assert client.post('/api/farm/steal', json={'owner': 'a', 'slot': 0}).json['code'] == 'PROTECTED'
    social['now'] += timedelta(minutes=30)
    assert client.post('/api/farm/steal', json={'owner': 'a', 'slot': 0}).status_code == 200
    assert db.get_me('a')['items']['fertilizer'] == 2


def test_fertilizer_errors_do_not_consume_item(client):
    db.plant('a', 0, 'carrot')
    assert client.post('/api/farm/use_item', json={'item_type': 'water', 'slot': 0}).json['code'] == 'BAD_ITEM'
    assert client.post('/api/farm/use_item', json={'item_type': 'fertilizer', 'slot': 1}).json['code'] == 'PLOT_EMPTY'
    assert client.post('/api/farm/use_item', json={'item_type': 'fertilizer', 'slot': 0}).json['code'] == 'NO_ITEM'
    fund(amount=100)
    db.unlock_crop('a', 'wheat')
    db.buy_fertilizer('a', 2)
    db.plant('a', 1, 'wheat')
    db.use_fertilizer('a', 1)
    r = client.post('/api/farm/use_item', json={'item_type': 'fertilizer', 'slot': 1})
    assert r.json['code'] == 'ITEM_ALREADY_USED' and db.get_me('a')['items']['fertilizer'] == 1


def test_log_identity_retention_and_limit(client, social):
    ripe(social, owner='a')
    with db._write_session() as s:
        for days in (31, 30, 0):
            s.execute(insert(db.FarmLog).values(owner='a', actor='b', kind='steal', slot=0,
                crop='carrot', amount=1, created_at=social['now'] - timedelta(days=days)))
        s.execute(insert(db.FarmSteal).values(thief='b', owner='a', slot=0, crop_seq=99, crop='carrot',
            day='2026-11-18', created_at=social['now'] - timedelta(days=31)))
    events = client.get('/api/farm/log').json['events']
    assert [e['amount'] for e in events] == [1, 1] and events[0]['actor_display'] == 'Member b'
    assert len(client.get('/api/farm/log?limit=1').json['events']) == 1
    assert len(client.get('/api/farm/log?limit=bad').json['events']) == 2
    client.as_user('b')
    assert client.post('/api/farm/steal', json={'owner': 'a', 'slot': 0}).status_code == 200
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmLog)) == 3
        assert s.scalar(select(func.count()).select_from(db.FarmSteal)) == 1
        assert s.scalar(select(db.FarmSteal.day)) == social['day']
    client.as_user('b')
    assert client.get('/api/farm/log').json['events'] == []
    with market_db.Session.begin() as s:
        s.execute(update(market_db.User).where(market_db.User.username == 'b').values(display_name=''))
    assert db.list_log('a')['events'][1]['actor_display'] == 'Member'


def test_log_is_one_line_per_person_day_and_kind(client, social):
    def add(actor, kind, crop, hour, amount=1):  # hours from noon, Chicago
        with db._write_session() as s:
            s.execute(insert(db.FarmLog).values(owner='a', actor=actor, kind=kind, slot=0, crop=crop, amount=amount,
                                                created_at=social['now'] + timedelta(hours=hour)))

    add('b', 'steal', 'wheat', -13)  # 23:00 the evening before
    for crop in ('wheat', 'carrot', 'carrot', 'wheat', 'carrot'):
        add('b', 'steal', crop, -11)  # 01:00, the same day as noon
    add('c', 'steal', 'wheat', -2)
    add('b', 'help', None, -1, amount=3)
    add('b', 'steal', 'wheat', 0)
    log = client.get('/api/farm/log').json
    lines = [(e['actor'], e['day'], e['kind'], e['amount'], [(c['crop'], c['n']) for c in e['crops']]) for e in log['events']]
    today, before = log['today'], '2026-12-18'
    assert today == social['day'] and sorted(lines) == sorted([
        ('b', today, 'steal', 6, [('wheat', 3), ('carrot', 3)]), ('b', today, 'help', 3, []),
        ('c', today, 'steal', 1, [('wheat', 1)]), ('b', before, 'steal', 1, [('wheat', 1)])])
    assert [e['created_at'] for e in log['events']] == sorted((e['created_at'] for e in log['events']), reverse=True)
    # The limit counts lines, and a line is whole: 60 thefts do not push the evening before out.
    for _ in range(60):
        add('c', 'steal', 'carrot', 0)
    limited = client.get('/api/farm/log?limit=4').json['events']
    assert len(limited) == 4 and limited[0]['amount'] == 61
    # What is new since the page last looked, summed the same way.
    newest = max(e['id'] for e in limited)
    assert client.get(f'/api/farm/log?since={newest}').json['events'] == []
    add('b', 'steal', 'carrot', 0)
    assert [(e['actor'], e['amount']) for e in client.get(f'/api/farm/log?since={newest}').json['events']] == [('b', 1)]


def test_first_carrot_ready_in_sixty_seconds(farm):
    now = farm[1]['now']
    planted = db.plant('a', 0, 'carrot')['planted']
    assert planted['seconds_to_ready'] == 60
    assert planted['ready_at'] == db._iso(now + timedelta(seconds=60))
    assert planted['wither_at'] == db._iso(now + timedelta(seconds=60, hours=48))
    farm[1]['now'] += timedelta(seconds=59)
    assert db.get_me('a')['plots'][0]['state'] == 'growing'
    farm[1]['now'] += timedelta(seconds=1)
    assert db.get_me('a')['plots'][0]['state'] == 'ripe'


def test_later_carrots_keep_one_hour_after_harvest(farm):
    db.plant('a', 0, 'carrot')
    assert db.plant('a', 1, 'carrot')['planted']['seconds_to_ready'] == 3600
    farm[1]['now'] += timedelta(hours=1)
    db.harvest('a', 0)
    assert db.plant('a', 0, 'carrot')['planted']['seconds_to_ready'] == 3600


def test_other_crops_and_established_users_keep_normal_growth(farm):
    fund(amount=100)
    db.unlock_crop('a', 'wheat')
    assert db.plant('a', 0, 'wheat')['planted']['seconds_to_ready'] == 7200
    assert db.plant('a', 1, 'carrot')['planted']['seconds_to_ready'] == 3600
    db.get_me('b')
    with db._write_session() as s:
        s.execute(update(db.FarmPlot).where(db.FarmPlot.owner == 'b', db.FarmPlot.slot == 0).values(crop_seq=1))
    assert db.plant('b', 1, 'carrot')['planted']['seconds_to_ready'] == 3600
    assert db.plant('c', 0, 'carrot')['planted']['seconds_to_ready'] == 60


def test_tree_pits_open_by_level_and_take_only_their_tree(farm):
    me = db.get_me('a')
    assert [p['slot'] for p in me['plots']] == list(range(6)) and all(p['kind'] == 'field' for p in me['plots'])
    assert me['tree_pits'] == [{'slot': 12, 'level': 5, 'crops': ['mango'], 'unlocked': False},
                               {'slot': 13, 'level': 6, 'crops': ['durian'], 'unlocked': False}]
    with pytest.raises(db.FarmError) as err:
        db.plant('a', 12, 'carrot')
    assert err.value.code == 'PLOT_LOCKED'
    set_xp('a', 4000)
    fund(amount=200)
    me = db.get_me('a')
    assert [(p['slot'], p['kind']) for p in me['plots']][-1] == (12, 'tree') and len(me['plots']) == 7
    assert [pit['unlocked'] for pit in me['tree_pits']] == [True, False]
    for slot, crop, code in [(0, 'mango', 'TREE_NEEDS_PIT'), (12, 'carrot', 'PIT_WRONG_CROP'), (13, 'mango', 'PLOT_LOCKED')]:
        with pytest.raises(db.FarmError) as err:
            db.plant('a', slot, crop)
        assert err.value.code == code
    planted = db.plant('a', 12, 'mango')
    assert planted['planted']['kind'] == 'tree' and planted['coins'] == 150
    # A pit is not a field plot: the next plot for sale is still the seventh.
    items = {i['slug']: i for c in db.get_shop('a')['categories'] for i in c['items']}
    assert items['plot']['next_slot'] == 6 and items['mango']['tree'] and items['mango']['planted_now'] == 1
    bought = db.buy_plot('a')
    assert bought['bought'] == {'item_type': 'plot', 'slot': 6} and bought['coins'] == 50
    assert [p['slot'] for p in bought['plots']] == [0, 1, 2, 3, 4, 5, 6, 12]
