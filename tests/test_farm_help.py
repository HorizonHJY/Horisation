"""POST /help: a friend's growing crops 6% sooner, free, from three friends at most, once from each."""
from datetime import timedelta

import pytest
from sqlalchemy import func, select

from tests.test_farm_concurrency import race
from tests.test_farm_plots import farm, client, social, fund, ripe, set_xp
from tests.test_farm_steal import failure
from Backend.Controller import farm_config as cfg, farm_controller as routes, farm_db as db, moderation_db


def sow(slots=(0, 1), crop='carrot', soil=0):
    """Growing crops on `a`'s farm, none of them the 60-second first carrot."""
    db.get_me('a')
    with db._write_session() as s:
        for slot in slots:
            s.get(db.FarmPlot, ('a', slot)).crop_seq = 1
            s.get(db.FarmPlot, ('a', slot)).soil = soil
    for slot in slots:
        db.plant('a', slot, crop)


def plot(slot=0):
    with db.Session() as s:
        row = s.get(db.FarmPlot, ('a', slot))
        s.expunge(row)
        return row


def log_rows():
    with db.Session() as s:
        return s.execute(select(db.FarmLog.actor, db.FarmLog.kind, db.FarmLog.slot, db.FarmLog.amount)).all()


def test_every_growing_plot_is_sooner_and_nothing_is_spent_or_paid(client, social):
    sow()
    client.as_user('b')
    before = client.get('/api/farm/u/a').json
    assert [p['helpable'] for p in before['plots'][:3]] == [True, True, False]
    wallet = db.get_me('b')
    answer = client.post('/api/farm/help', json={'owner': 'a'})
    assert answer.status_code == 200 and answer.json == {'ok': True, 'helped': [0, 1], 'percent': 6}
    for slot in (0, 1):
        row = plot(slot)
        assert row.ready_at == social['now'] + timedelta(minutes=56, seconds=24)
        assert row.wither_at == row.ready_at + timedelta(hours=cfg.WITHER_HOURS)
        assert row.fertilizer_used == 0
    me = db.get_me('b')
    assert (me['coins'], me['items']) == (wallet['coins'], wallet['items'])
    assert not any(p['helpable'] for p in client.get('/api/farm/u/a').json['plots'])
    assert log_rows() == [('b', 'help', None, 2)]


def helpable(viewer, slot=0):
    return db.friend_farm(viewer, 'a')['plots'][slot]['helpable']


def test_three_friends_once_each_and_the_next_crop_again(social):
    sow(slots=(0,))
    full = plot().ready_at
    db.help_grow('b', 'a')
    assert not helpable('b') and helpable('c')
    failure(lambda: db.help_grow('b', 'a'), 'NOTHING_TO_HELP', 400)
    db.help_grow('c', 'a')
    db.help_grow('d', 'a')
    assert full - plot().ready_at == timedelta(hours=1) * .18 and not helpable('e')
    failure(lambda: db.help_grow('e', 'a'), 'NOTHING_TO_HELP', 400)
    assert full - plot().ready_at == timedelta(hours=1) * .18 and len(log_rows()) == 3
    db.plant('a', 1, 'carrot')
    assert db.help_grow('e', 'a')['helped'] == [1]
    social['now'] += timedelta(hours=1)
    db.harvest('a', 0)
    db.plant('a', 0, 'carrot')
    assert db.help_grow('b', 'a')['helped'] == [0]
    with db.Session() as s:  # the three of the crop before went with it
        assert s.scalars(select(db.FarmHelp.helper).where(db.FarmHelp.slot == 0)).all() == ['b']


def test_the_owners_own_fertilizer_still_works(social):
    fund(amount=100)
    db.unlock_crop('a', 'wheat')
    db.buy_fertilizer('a', 1)
    sow(slots=(0,), crop='wheat')
    full = plot().ready_at
    db.help_grow('b', 'a')
    db.use_fertilizer('a', 0)
    hours = cfg.CROPS['wheat']['hours']
    assert full - plot().ready_at == timedelta(hours=hours) * .06 + timedelta(minutes=cfg.FERTILIZER['minutes'])


def test_the_share_is_of_the_time_on_that_soil(social):
    sow(slots=(0,), soil=3)
    full = timedelta(hours=1) * cfg.SOILS[3]['hours_pct'] / 100
    assert plot().ready_at == social['now'] + full
    db.help_grow('b', 'a')
    assert plot().ready_at == social['now'] + full * .94


def test_never_past_ripe_so_the_owner_keeps_the_whole_protection(social):
    sow(slots=(0,))
    social['now'] += timedelta(minutes=57)
    db.help_grow('b', 'a')
    assert plot().ready_at == social['now']
    until = failure(lambda: db.steal('b', 'a', 0), 'PROTECTED', 403).params['until']
    assert until == db._iso(social['now'] + timedelta(minutes=cfg.PROTECT_MINUTES))


def test_a_tree_is_helped_once_for_each_fruit(social):
    set_xp('a', 30000)
    db.plant('a', 13, 'durian')
    c, sown = cfg.CROPS['durian'], social['now']
    assert db.help_grow('b', 'a')['helped'] == [13]
    first = sown + timedelta(hours=c['hours']) * .94
    assert (plot(13).next_fruit_at, plot(13).ready_at) == (first, first)
    social['now'] = first
    db.harvest('a', 13)
    later = plot(13).next_fruit_at
    db.help_grow('b', 'a')
    assert later - plot(13).next_fruit_at == timedelta(hours=c['fruit_every_hours']) * .06
    assert plot(13).ready_at == first


def test_ripe_withered_and_empty_plots_are_left_alone(client, social):
    client.as_user('b')
    assert client.post('/api/farm/help', json={'owner': 'a'}).json['code'] == 'NOTHING_TO_HELP'
    ripe(social)
    ready = plot().ready_at
    failure(lambda: db.help_grow('b', 'a'), 'NOTHING_TO_HELP', 400)
    db.plant('a', 1, 'carrot')
    assert db.help_grow('b', 'a')['helped'] == [1] and plot().ready_at == ready
    social['now'] += timedelta(hours=60)
    failure(lambda: db.help_grow('b', 'a'), 'NOTHING_TO_HELP', 400)


@pytest.mark.parametrize('owner', ['b', 'outsider', 'ghost', None, [], {}])
def test_only_a_friend_may_help(client, social, owner):
    client.as_user('b')
    answer = client.post('/api/farm/help', json={'owner': owner})
    assert answer.status_code == 404 and answer.json['code'] == 'FARM_NOT_VISIBLE'


@pytest.mark.parametrize('blocker,blocked', [('a', 'b'), ('b', 'a')])
def test_a_block_either_way_ends_it(social, blocker, blocked):
    sow()
    ready = plot().ready_at
    moderation_db.block(blocker, blocked)
    failure(lambda: db.help_grow('b', 'a'), 'FARM_NOT_VISIBLE', 404)
    assert plot().ready_at == ready and not log_rows()


@pytest.mark.parametrize(('helpers', 'times'), [('bb', 1), ('bbbcc', 2), ('bcd', 3), ('bcde', 3)])
def test_taps_at_the_same_moment_keep_both_limits(social, helpers, times):
    sow()
    full = plot().ready_at
    results = race([lambda who=who: db.help_grow(who, 'a') for who in helpers])
    assert sorted(error or 'OK' for _, error in results) == ['NOTHING_TO_HELP'] * (len(helpers) - times) + ['OK'] * times
    assert full - plot().ready_at == timedelta(hours=1) * .06 * times and len(log_rows()) == times


def test_the_owner_is_told_once_an_hour_and_a_broken_notice_is_no_error(client, social, monkeypatch):
    emitted, pushes = [], []
    monkeypatch.setattr(routes.socketio, 'emit', lambda *a, **kw: emitted.append((a, kw)))
    monkeypatch.setattr(routes, '_push_if_offline', lambda *a, **kw: pushes.append((a, kw)))
    sow(slots=(0,))
    client.as_user('b')
    client.post('/api/farm/help', json={'owner': 'a'})
    db.plant('a', 1, 'carrot')
    assert client.post('/api/farm/help', json={'owner': 'a'}).json['helped'] == [1]
    assert emitted == [(('farm_helped', {'helper': 'b', 'helper_display': 'Member b', 'count': 1}), {'room': 'user_a'})]
    assert pushes == [(('a', {'title': 'Farm · Arch Bay', 'body': 'Member b fertilized the crops on your farm.',
                              'url': '/farm', 'tag': 'farm-helped-b'}), {'sender': 'b'})]
    event = db.list_log('a')['events'][0]
    assert (event['kind'], event['actor_display'], event['crops'], event['amount']) == ('help', 'Member b', [], 2)

    def broken(*a, **kw):
        raise RuntimeError('offline transport')
    monkeypatch.setattr(routes.socketio, 'emit', broken)
    db.plant('a', 2, 'carrot')
    assert client.post('/api/farm/help', json={'owner': 'a'}).json['helped'] == [2]


def test_helping_and_the_owners_fertilizer_at_once_both_count(social):
    fund(amount=100)
    db.unlock_crop('a', 'wheat')
    db.buy_fertilizer('a', 1)
    sow(slots=(0,), crop='wheat')
    full = plot().ready_at
    results = race([lambda: db.help_grow('b', 'a'), lambda: db.use_fertilizer('a', 0)])
    assert [error for _, error in results] == [None, None]
    assert full - plot().ready_at == timedelta(hours=cfg.CROPS['wheat']['hours']) * .06 + timedelta(hours=1)


def test_rate_limited_like_every_write(client, social, monkeypatch):
    sow()
    client.as_user('b')
    monkeypatch.setattr(routes, '_allow_write', lambda owner: False)
    assert client.post('/api/farm/help', json={'owner': 'a'}).status_code == 429
    with db.Session() as s:
        assert s.scalar(select(func.count()).select_from(db.FarmLog)) == 0
