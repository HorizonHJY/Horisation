"""Friend visibility, per-cycle steals, half-keep, Chicago caps and notifications."""
from datetime import timedelta

import pytest
from sqlalchemy import event, func, insert, select, update

from tests.test_farm_plots import farm, client, social, ripe
from Backend.Controller import farm_db as db, farm_controller as routes, market_db, moderation_db


def failure(call, code, status):
    with pytest.raises(db.FarmError) as exc:
        call()
    assert (exc.value.code, exc.value.status) == (code, status)
    return exc.value


@pytest.mark.parametrize('owner', ['a', 'outsider', 'ghost', None, [], {}])
def test_friend_view_hides_other_farms(client, social, owner):
    if isinstance(owner, str):
        response = client.get('/api/farm/u/' + owner)
        assert response.status_code == 404 and response.json['code'] == 'FARM_NOT_VISIBLE'
    failure(lambda: db.friend_farm('a', owner), 'FARM_NOT_VISIBLE', 404)
    failure(lambda: db.steal('a', owner, 0), 'SELF_STEAL' if owner == 'a' else 'FARM_NOT_VISIBLE',
            403 if owner == 'a' else 404)


@pytest.mark.parametrize('blocker,blocked', [('a', 'b'), ('b', 'a')])
def test_block_either_way_hides_farm_and_excludes_overview(client, social, blocker, blocked):
    ripe(social)
    moderation_db.block(blocker, blocked)
    client.as_user('b')
    assert client.get('/api/farm/u/a').status_code == 404
    assert client.post('/api/farm/steal', json={'owner': 'a', 'slot': 0}).status_code == 404
    assert not client.get('/api/farm/friends').json['friends']
    assert 'b' not in {r['username'] for r in db.friends_overview('a')['friends']}


def test_protection_boundaries_no_rows_on_failure(social):
    db.plant('a', 0, 'carrot')
    failure(lambda: db.steal('b', 'a', 0), 'NOT_RIPE', 400)
    social['now'] += timedelta(seconds=60)
    until = failure(lambda: db.steal('b', 'a', 0), 'PROTECTED', 403).params['until']
    assert until == '2026-12-19T18:31:00Z'
    social['now'] += timedelta(minutes=30) - timedelta(microseconds=1)
    failure(lambda: db.steal('b', 'a', 0), 'PROTECTED', 403)
    social['now'] += timedelta(microseconds=1)
    assert db.steal('b', 'a', 0)['gained'] == 1
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmSteal)) == 1
    failure(lambda: db.steal('c', 'a', 7), 'NOT_RIPE', 400)


def test_five_friends_take_one_sixth_blocked_and_harvest_remainder(social):
    ripe(social)
    for thief in 'bcdef':
        result = db.steal(thief, 'a', 0)
        assert result['gained'] == 1 and result['yield_left_hidden']
        assert 'yield_left' not in result
    failure(lambda: db.steal('g', 'a', 0), 'OWNER_PROTECTED', 409)
    failure(lambda: db.steal('b', 'a', 0), 'ALREADY_STOLEN', 409)
    assert db.harvest('a', 0)['gained'] == 5
    with db.Session() as s:
        assert s.scalar(select(func.sum(db.FarmWarehouse.quantity))) == 10
        assert s.scalar(select(func.count()).select_from(db.FarmSteal)) == 5
        assert s.scalar(select(func.count()).select_from(db.FarmLog)) == 5
    ripe(social)
    assert db.steal('b', 'a', 0)['gained'] == 1  # a new crop_seq


def test_odd_yield_keeps_ceiling_half(social):
    ripe(social)
    with db._write_session() as s:
        s.execute(update(db.FarmPlot).where(db.FarmPlot.owner == 'a', db.FarmPlot.slot == 0).values(yield_total=9, yield_left=9))
    for thief in 'bcde':
        db.steal(thief, 'a', 0)
    failure(lambda: db.steal('f', 'a', 0), 'OWNER_PROTECTED', 409)
    assert db.harvest('a', 0)['gained'] == 5


def test_daily_limit_reset_and_full_warehouse_roll_back_unique_row(social):
    for _ in range(10):
        ripe(social)
        db.steal('b', 'a', 0)
        db.harvest('a', 0)
    ripe(social)
    error = failure(lambda: db.steal('b', 'a', 0), 'DAILY_LIMIT', 429)
    assert error.params == {'cap': 10} and db.friend_farm('b', 'a')['steals_today'] == 10
    with db.Session() as s:
        assert s.get(db.FarmPlot, ('a', 0)).yield_left == 10
    social['day'] = '2026-12-20'
    social['now'] += timedelta(hours=24)
    assert db.steal('b', 'a', 0)['steals_today'] == 1
    with db._write_session() as s:
        s.execute(insert(db.FarmWarehouse).values(owner='c', crop='wheat', quantity=200))
    failure(lambda: db.steal('c', 'a', 0), 'WAREHOUSE_FULL', 409)
    assert db.friend_farm('c', 'a')['steals_today'] == 0
    with db._write_session() as s:
        s.execute(update(db.FarmWarehouse).where(db.FarmWarehouse.owner == 'c').values(quantity=199))
    assert db.steal('c', 'a', 0)['warehouse_count'] == 200


def test_daily_cap_is_counted_for_each_friend_alone(social):
    """Ten from `a` leave the ten from `c` untouched, and every view says so."""
    with market_db.Session.begin() as s:
        s.add(market_db.Friendship(user_a='b', user_b='c'))
    ripe(social, slots=(0, 1))
    ripe(social, owner='c')
    with db._write_session() as s:
        for seq in range(9):
            s.execute(insert(db.FarmSteal).values(thief='b', owner='a', slot=5, crop_seq=100 + seq,
                crop='carrot', day=social['day'], created_at=social['now']))
    counts = lambda: {f['username']: f['steal_count'] for f in db.friends_overview('b')['friends']}
    assert counts() == {'a': 1, 'c': 1}  # two plots are ripe at a, one more theft is left there
    assert db.steal('b', 'a', 0)['steals_today'] == 10
    failure(lambda: db.steal('b', 'a', 1), 'DAILY_LIMIT', 429)
    assert counts() == {'a': 0, 'c': 1}
    there = db.friend_farm('b', 'c')
    assert there['steals_today'] == 0 and there['plots'][0]['stealable']
    assert not any(plot['stealable'] for plot in db.friend_farm('b', 'a')['plots'])
    assert db.steal_all('b', 'c')['steals_today'] == 1


def test_wither_boundary_cannot_be_stolen(social):
    db.plant('a', 0, 'carrot')
    social['now'] += timedelta(hours=49)
    failure(lambda: db.steal('b', 'a', 0), 'NOT_RIPE', 400)
    assert db.get_me('a')['plots'][0]['crop'] is None


def test_friends_steal_count_privacy_and_stolen_flag(client, social):
    ripe(social, slots=(0, 1))
    overview = db.friends_overview('b')['friends']
    assert overview == [{'username': 'a', 'display_name': 'Member a', 'avatar_url': '/a.png', 'steal_count': 2}]
    client.as_user('b')
    before = client.get('/api/farm/u/a').json
    assert before['owner'] == {'username': 'a', 'display_name': 'Member a'}
    assert before['plots'][0]['stealable'] and not before['plots'][0]['stolen_by_me']
    assert all(not {'yield_left', 'yield_total', 'fertilizer_used'} & p.keys() for p in before['plots'])
    db.steal('b', 'a', 0)
    after = client.get('/api/farm/u/a').json['plots'][0]
    assert not after['stealable'] and after['stolen_by_me']
    assert [db.friends_overview(who)['friends'][0]['steal_count'] for who in 'bc'] == [1, 2]
    social['now'] += timedelta(hours=48)
    assert not db.friends_overview('b')['friends'][0]['steal_count']


def test_friends_steal_count_follows_protection_and_the_owners_half(social):
    count = lambda who: db.friends_overview(who)['friends'][0]['steal_count']
    db.plant('a', 0, 'carrot')
    social['now'] += timedelta(seconds=60) + timedelta(minutes=30) - timedelta(microseconds=1)
    assert count('b') == 0
    social['now'] += timedelta(microseconds=1)
    assert count('b') == 1
    for thief in 'bcdef':
        db.steal(thief, 'a', 0)
    assert count('g') == 0


@pytest.mark.parametrize(('offset', 'steal_count'), [(-1, 2), (0, 0), (1, 0)])
def test_friends_overview_projects_wither_without_writes(social, offset, steal_count):
    db.get_me('a')
    with db._write_session() as s:
        s.execute(update(db.FarmPlot).where(db.FarmPlot.owner == 'a', db.FarmPlot.slot == 0).values(crop_seq=1))
    ripe(social, slots=(0, 1))
    with db.Session() as s:
        social['now'] = s.get(db.FarmPlot, ('a', 0)).wither_at + timedelta(seconds=offset)
        before = s.execute(select(db.FarmPlot.__table__)).all()
    statements = []

    def record_sql(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(db.engine, 'before_cursor_execute', record_sql)
    try:
        friend = db.friends_overview('b')['friends'][0]
    finally:
        event.remove(db.engine, 'before_cursor_execute', record_sql)
    assert friend['steal_count'] == steal_count
    assert statements and all(sql.lstrip().upper().startswith('SELECT') for sql in statements)
    with db.Session() as s:
        assert s.execute(select(db.FarmPlot.__table__)).all() == before


def test_stolen_socket_push_payload_merge_window_and_per_pair(client, social, monkeypatch):
    emitted, pushes = [], []
    monkeypatch.setattr(routes.socketio, 'emit', lambda *a, **kw: emitted.append((a, kw)))
    monkeypatch.setattr(routes, '_push_if_offline', lambda *a, **kw: pushes.append((a, kw)))
    ripe(social, slots=(0, 1, 2))
    client.as_user('b')
    for slot in (0, 1, 2):
        r = client.post('/api/farm/steal', json={'owner': 'a', 'slot': slot})
        assert r.status_code == 200 and not any(k.startswith('_') for k in r.json)
        social['now'] += timedelta(minutes=5)
    assert len(emitted) == len(pushes) == 1
    assert emitted[0] == (('farm_stolen', {'thief': 'b', 'thief_display': 'Member b', 'count': 1, 'slot': 0, 'crop': 'carrot'}), {'room': 'user_a'})
    assert pushes[0][0][0] == 'a' and pushes[0][1] == {'sender': 'b'}
    assert pushes[0][0][1] == {'title': 'Farm · Arch Bay', 'body': 'Member b took one crop from your farm.', 'url': '/farm', 'tag': 'farm-stolen-b'}
    # Another thief is its own collapse key.
    db_result = db.steal('c', 'a', 0)
    assert db.should_notify('a', 'c', 'steal', social['now'], db_result['_log_id'])
    social['now'] += timedelta(minutes=61)
    db.harvest('a', 0)
    ripe(social)
    assert client.post('/api/farm/steal', json={'owner': 'a', 'slot': 0}).status_code == 200
    assert len(emitted) == len(pushes) == 2


def test_offline_helper_skips_online_and_forwards_sender(monkeypatch):
    from Backend.Controller import friends_socket
    pushes = []
    monkeypatch.setattr(friends_socket, '_schedule_push', lambda *a, **kw: pushes.append((a, kw)))
    monkeypatch.setattr(friends_socket.online_registry, 'is_online', lambda _: True)
    friends_socket._push_if_offline('a', {'url': '/farm'}, sender='b')
    assert not pushes
    monkeypatch.setattr(friends_socket.online_registry, 'is_online', lambda _: False)
    friends_socket._push_if_offline('a', {'url': '/farm'}, sender='b')
    assert pushes == [(('a', {'url': '/farm'}), {'sender': 'b'})]


def test_notification_failure_does_not_fail_committed_steal(client, social, monkeypatch):
    def broken(*a, **kw):
        raise RuntimeError('offline transport')
    monkeypatch.setattr(routes.socketio, 'emit', broken)
    ripe(social)
    client.as_user('b')
    response = client.post('/api/farm/steal', json={'owner': 'a', 'slot': 0})
    assert response.status_code == 200 and db.get_me('b')['warehouse_count'] == 1


def test_daily_cap_changes_at_chicago_midnight_not_utc(social, monkeypatch):
    from datetime import datetime, timezone
    from Backend.Service.ai import service

    class ClockDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = social['now'].replace(tzinfo=timezone.utc)
            return value.astimezone(tz) if tz else value.replace(tzinfo=None)

    monkeypatch.setattr(service, 'datetime', ClockDatetime)
    monkeypatch.setattr(db, 'today_key', service.today_key)
    ripe(social, slots=(0, 1))
    social['now'] = datetime(2026, 12, 20, 5, 59)  # Still December 19 in Chicago.
    with db._write_session() as s:
        for seq in range(9):
            s.execute(insert(db.FarmSteal).values(thief='b', owner='a', slot=5, crop_seq=100 + seq,
                crop='carrot', day='2026-12-19', created_at=social['now']))
    assert db.steal('b', 'a', 0)['steals_today'] == 10
    failure(lambda: db.steal('b', 'a', 1), 'DAILY_LIMIT', 429)
    social['now'] += timedelta(minutes=1)
    result = db.steal('b', 'a', 1)
    assert result['steals_today'] == 1 and result['_day'] == '2026-12-20'
