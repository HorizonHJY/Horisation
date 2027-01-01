"""电子猫: one cat at a time, chores once a day, decay on read, nothing ever dies.

Run:  python -m pytest tests/test_pet.py -q
The database is a temp SQLite file; the session check is faked.
"""

import os
import sys

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import auth_controller, market_db, moderation_db, pet_controller, pet_db, xp_db   # noqa: E402


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db')
    for mod in (pet_db, xp_db, market_db, moderation_db):
        monkeypatch.setattr(mod, 'engine', engine)
        monkeypatch.setattr(mod, 'Session', sessionmaker(bind=engine))
    pet_db.init_pet_db()
    xp_db.init_xp_db()
    market_db.Base.metadata.create_all(engine, tables=[market_db.User.__table__, market_db.Friendship.__table__])
    moderation_db.Base.metadata.create_all(engine, tables=[moderation_db.Block.__table__])
    # a's friends: b, c, d and the one a blocked; e is nobody's.
    with market_db.Session.begin() as s:
        s.add_all(market_db.User(username=n, password='x', display_name=f'Member {n}') for n in ('a', 'b', 'c', 'd', 'e', 'blocked'))
        s.add_all(market_db.Friendship(user_a='a', user_b=n) for n in ('b', 'c', 'd', 'blocked'))
    moderation_db.block('a', 'blocked')
    return engine


@pytest.fixture
def client(db, monkeypatch):
    users = {'tok-a': {'username': 'a', 'role': 'user'}, 'tok-b': {'username': 'b', 'role': 'user'}}
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', users.get)
    monkeypatch.setattr(pet_db, 'today_key', lambda: '2026-11-11')
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(pet_controller.pet_bp)
    c = app.test_client()

    def as_user(tok):
        with c.session_transaction() as s:
            s['session_token'] = tok
    c.as_user = as_user
    c.as_user('tok-a')
    return c


# ── pet_db ───────────────────────────────────────────────────────────────────

def test_adopt_once_and_rename_keeps_breed(db):
    pet, err = pet_db.adopt('a', 'calico', '  花  花 ', day='2026-11-01')
    assert err is None and pet['name'] == '花 花' and pet['breed'] == 'calico'
    assert pet['stage'] == 'kitten' and pet['bond'] == 20
    again, err = pet_db.adopt('a', 'tuxedo', 'x', day='2026-11-01')
    assert again is None and 'already' in err
    assert pet_db.get_pet('a', '2026-11-01')['breed'] == 'calico'
    # rename keeps the breed
    renamed, err = pet_db.update('a', name='小黑')
    assert err is None and renamed['name'] == '小黑' and renamed['breed'] == 'calico'


def test_name_limits(db):
    assert pet_db.adopt('a', 'blue', '', day='2026-11-01')[1]
    assert pet_db.adopt('a', 'blue', 'x' * 13, day='2026-11-01')[1]
    assert pet_db.adopt('a', 'blue', 'x' * 12, day='2026-11-01')[1] is None
    for gone in ('unicorn', 'ragdoll'):                              # never on the list, taken off it
        assert pet_db.adopt('b', gone, 'x', day='2026-11-01')[1]


def test_care_once_a_day_and_meters_move(db):
    pet_db.adopt('a', 'calico', '橘子', day='2026-11-01')
    pet, err, applied = pet_db.care('a', 'feed', day='2026-11-01')
    assert applied and pet['hunger'] == 100 and pet['today']['feed'] is True
    pet, err, applied = pet_db.care('a', 'feed', day='2026-11-01')
    assert applied is False and pet['hunger'] == 100
    pet, _, applied = pet_db.care('a', 'brush', day='2026-11-01')
    assert applied and pet['bond'] == 32
    # a new day, a new chance
    pet, _, applied = pet_db.care('a', 'feed', day='2026-11-02')
    assert applied


def test_decay_is_computed_on_read_and_never_below_zero(db):
    pet_db.adopt('a', 'blue', '灰灰', day='2026-11-01')
    pet = pet_db.get_pet('a', '2026-11-04')          # 3 days later
    assert (pet['hunger'], pet['mood'], pet['bond']) == (70 - 36, 70 - 30, 0)
    # read again on the same day: no double decay
    assert pet_db.get_pet('a', '2026-11-04')['hunger'] == 34
    far = pet_db.get_pet('a', '2027-11-04')          # a year away
    assert far['hunger'] == 0 and far['mood'] == 0 and far['bond'] == 0
    assert far['stage'] == 'kitten'                  # alive, just a bit sad


def test_stage_only_goes_up(db):
    pet_db.adopt('a', 'tuxedo', '奶牛', day='2026-11-01')
    # brush daily: +12 - 8 per day net +4 → bond climbs
    assert pet_db.stage_for(39) == 'kitten' and pet_db.stage_for(40) == pet_db.stage_for(100) == 'adult'
    for i in range(1, 25):
        pet, _, _ = pet_db.care('a', 'brush', day=f'2026-11-{i:02d}')
    assert pet['bond'] >= 80 and pet['stage'] == 'adult'
    # vanish for two months: meters fall, title stays
    later = pet_db.get_pet('a', '2027-02-01')
    assert later['bond'] == 0 and later['stage'] == 'adult'


def test_a_cat_saved_as_an_old_friend_is_an_adult(db):
    pet_db.adopt('a', 'calico', '花卷', day='2026-11-01')
    pet_db.care('a', 'feed', day='2026-11-01')
    with pet_db.Session() as s:                                      # there used to be a third stage
        s.query(pet_db.Pet).update({'stage_max': 2, 'bond': 90})
        s.commit()
    pet = pet_db.get_pet('a', '2026-11-01')
    assert (pet['stage'], pet['stage_zh'], pet['bond'], pet['level_left']) == ('adult', '成年', 90, 5)
    assert pet_db.care('a', 'brush', day='2026-11-01')[0]['stage'] == 'adult'
    assert pet_db.touch('a', 'b', day='2026-11-01')[0]['stage'] == 'adult'


def test_change_breed_keeps_everything_else(db, monkeypatch):
    monkeypatch.setattr(pet_db, 'today_key', lambda: '2026-11-03')
    pet_db.adopt('a', 'tuxedo', '奶牛', day='2026-11-01')
    for day in ('2026-11-01', '2026-11-02'):
        for action in pet_db.CARE:
            pet_db.care('a', action, day=day)
    before = pet_db.get_pet('a')
    assert before['level'] == 2
    after, err = pet_db.update('a', breed='calico')
    assert err is None and after == {**before, 'breed': 'calico'}
    for bad in ('unicorn', 'ragdoll', '', ['blue']):
        assert pet_db.update('a', breed=bad)[1]
    assert pet_db.update('a', name='x' * 13, breed='blue')[1]       # all or nothing
    assert pet_db.get_pet('a')['breed'] == 'calico'
    assert pet_db.update('nobody', breed='blue') == (None, 'No cat yet.')


def test_a_cat_of_a_retired_breed_keeps_everything_until_its_owner_picks_another(db):
    pet_db.adopt('a', 'blue', '布偶', day='2026-11-01')
    pet_db.care('a', 'feed', day='2026-11-01')
    with pet_db.Session() as s:                                      # adopted before the list got shorter
        s.query(pet_db.Pet).update({'breed': 'ragdoll'})
        s.commit()
    before = pet_db.get_pet('a', '2026-11-01')
    assert before['breed'] == 'ragdoll' and pet_db.public_card('a', 'b')['breed'] == 'ragdoll'
    assert pet_db.care('a', 'play', day='2026-11-01')[2] and pet_db.touch('a', 'b', day='2026-11-01')[2]
    after, err = pet_db.update('a', breed='tuxedo')
    assert err is None and after['breed'] == 'tuxedo' and after['name'] == '布偶'
    assert after['level_left'] == before['level_left'] - 2


def test_abandon_starts_over_and_leaves_other_cats_alone(db):
    for who in ('a', 'b'):
        pet_db.adopt(who, 'blue', who, day='2026-11-01')
        for day in ('2026-11-01', '2026-11-02'):
            for action in pet_db.CARE:
                pet_db.care(who, action, day=day)
    pet_db.touch('a', 'b', day='2026-11-02')
    pet_db.touch('b', 'a', day='2026-11-02')
    other = pet_db.get_pet('b', '2026-11-02')
    assert pet_db.get_pet('a', '2026-11-02')['level'] == 2

    pet_db.abandon('a')
    pet_db.abandon('a')                                              # again: nothing to do, no error
    pet_db.abandon('nobody')
    assert pet_db.get_pet('a') is None and pet_db.public_card('a', 'b') is None
    assert pet_db.get_pet('b', '2026-11-02') == other                # and a's pat on it still counts
    assert pet_db.public_card('b', 'a', '2026-11-02')['touched_today'] is True

    fresh, err = pet_db.adopt('a', 'calico', '新来的', day='2026-11-02')
    assert err is None and (fresh['level'], fresh['level_left'], fresh['stage']) == (1, 6, 'kitten')
    assert fresh['today'] == {'feed': False, 'play': False, 'brush': False}
    assert pet_db.touch('a', 'b', day='2026-11-02')[2] is True       # the visitor can meet the new cat


@pytest.mark.parametrize('points, expected', [
    (0, (1, 6)), (5, (1, 1)), (6, (2, 12)), (17, (2, 1)), (18, (3, 18)),
    (269, (9, 1)), (270, (10, None)), (9999, (10, None)),
])
def test_level_table(points, expected):
    assert pet_db.level_for(points) == expected


def test_level_counts_care_and_pats_and_neglect_keeps_it(db):
    pet_db.adopt('a', 'blue', '灰灰', day='2026-11-01')
    pet_db.adopt('b', 'blue', '别家', day='2026-11-01')
    for action in ('feed', 'play', 'brush', 'feed'):                # the repeat counts once
        pet_db.care('a', action, day='2026-11-01')
    for visitor in ('b', 'c'):
        pet_db.touch('a', visitor, day='2026-11-01')
    assert pet_db.get_pet('a', '2026-11-01')['level_left'] == 1
    card, _, _ = pet_db.touch('a', 'd', day='2026-11-01')
    assert card['level'] == 2
    later = pet_db.get_pet('a', '2027-11-01')                       # a year away
    assert (later['level'], later['level_left'], later['hunger']) == (2, 12, 0)
    assert pet_db.get_pet('b', '2026-11-01')['level'] == 1          # patting others is not care


def test_touch_once_per_visitor_per_day_not_self(db):
    pet_db.adopt('a', 'calico', '布布', day='2026-11-01')
    card, err, applied = pet_db.touch('a', 'b', day='2026-11-01')
    assert applied and pet_db.get_pet('a', '2026-11-01')['bond'] == 21 and card['touched_today'] is True
    card, err, applied = pet_db.touch('a', 'b', day='2026-11-01')
    assert applied is False and pet_db.get_pet('a', '2026-11-01')['bond'] == 21
    card, err, applied = pet_db.touch('a', 'a', day='2026-11-01')
    assert card is None and err
    assert pet_db.touch('nobody', 'b', day='2026-11-01')[1]
    assert pet_db.public_card('a', 'c', '2026-11-01')['touched_today'] is False
    assert pet_db.public_card('zzz') is None


# ── routes + XP ──────────────────────────────────────────────────────────────

def test_routes_pay_xp_once(client):
    r = client.get('/api/pet/me')
    assert r.status_code == 200 and r.get_json()['pet'] is None

    r = client.post('/api/pet/adopt', json={'breed': 'tuxedo', 'name': '奶牛'})
    assert r.status_code == 201
    r = client.post('/api/pet/adopt', json={'breed': 'blue', 'name': 'x'})
    assert r.status_code == 409

    for action in ('feed', 'play', 'brush'):
        r = client.post('/api/pet/care', json={'action': action}).get_json()
        assert r['applied'] is True and r['xp_added'] is True and r['xp_delta'] == 2
    r = client.post('/api/pet/care', json={'action': 'feed'}).get_json()
    assert r['applied'] is False and r['xp_added'] is False
    assert xp_db.get_xp('a') == 6
    assert client.post('/api/pet/care', json={'action': 'hug'}).status_code == 400

    me = client.get('/api/pet/me').get_json()['pet']
    assert me['today'] == {'feed': True, 'play': True, 'brush': True}

    r = client.patch('/api/pet/me', json={'breed': 'calico'}).get_json()
    assert r['pet']['breed'] == 'calico' and r['pet']['name'] == '奶牛' and r['pet']['level_left'] == 3
    r = client.patch('/api/pet/me', json={'name': '小花'}).get_json()
    assert r['pet']['breed'] == 'calico' and r['pet']['name'] == '小花'
    assert client.patch('/api/pet/me', json={'breed': 'dog'}).status_code == 400
    assert client.patch('/api/pet/me', json={}).status_code == 400

    # self-pat is refused before anything is touched
    assert client.post('/api/pet/pet', json={'username': 'a'}).status_code == 403

    client.as_user('tok-b')
    r = client.post('/api/pet/pet', json={'username': 'a'}).get_json()
    assert r['applied'] and r['xp_added'] and pet_db.get_pet('a')['bond'] == 33
    r = client.post('/api/pet/pet', json={'username': 'a'}).get_json()
    assert r['applied'] is False and r['xp_added'] is False
    assert xp_db.get_xp('b') == 1
    assert client.post('/api/pet/pet', json={'username': 'ghost'}).status_code == 404
    # b has no cat: care says so
    assert client.patch('/api/pet/me', json={'breed': 'blue'}).status_code == 404
    assert client.post('/api/pet/care', json={'action': 'feed'}).status_code == 404


def test_abandoning_never_pays_the_same_chore_or_pat_twice(client):
    adopt = lambda: client.post('/api/pet/adopt', json={'breed': 'blue', 'name': '灰灰'}).status_code   # noqa: E731
    care = lambda: client.post('/api/pet/care', json={'action': 'feed'}).get_json()                      # noqa: E731
    pat = lambda: client.post('/api/pet/pet', json={'username': 'a'}).get_json()                         # noqa: E731
    assert adopt() == 201 and care()['xp_added'] is True
    client.as_user('tok-b')
    assert pat()['xp_added'] is True
    client.as_user('tok-a')

    for _ in range(2):                                               # a double tap is harmless
        r = client.delete('/api/pet/me')
        assert r.status_code == 200 and r.get_json() == {'ok': True}
    assert client.get('/api/pet/me').get_json()['pet'] is None
    assert client.post('/api/pet/care', json={'action': 'feed'}).status_code == 404

    assert adopt() == 201
    again = care()
    assert again['applied'] is True and again['xp_added'] is False and again['pet']['level_left'] == 5
    client.as_user('tok-b')
    again = pat()
    assert again['applied'] is True and again['xp_added'] is False
    assert (xp_db.get_xp('a'), xp_db.get_xp('b')) == (2, 1)

    # b's own request never reaches a's cat, and a guest reaches nobody's
    assert client.delete('/api/pet/me').status_code == 200
    client.as_user('none')
    assert client.delete('/api/pet/me').status_code == 401
    client.as_user('tok-a')
    assert client.get('/api/pet/me').get_json()['pet']['name'] == '灰灰'


def test_only_a_friend_with_no_block_either_way_sees_and_pats(client):
    for owner in ('c', 'b', 'e', 'blocked'):                         # d is a friend without a cat
        pet_db.adopt(owner, 'blue', f'cat {owner}')
    friends = lambda: client.get('/api/pet/friends').get_json()['friends']       # noqa: E731
    pat = lambda who: client.post('/api/pet/pet', json={'username': who})        # noqa: E731

    assert [f['username'] for f in friends()] == ['b', 'c']
    assert friends()[0]['display_name'] == 'Member b'
    assert friends()[0]['pet']['name'] == 'cat b' and friends()[0]['pet']['touched_today'] is False

    for refused in ('e', 'blocked', 'd', 'ghost'):
        assert pat(refused).status_code == 404
    assert xp_db.get_xp('a') == 0
    assert pat('b').status_code == 200
    assert [(f['username'], f['pet']['touched_today']) for f in friends()] == [('c', False), ('b', True)]

    moderation_db.block('c', 'a')                                    # the other way round counts too
    assert [f['username'] for f in friends()] == ['b'] and pat('c').status_code == 404
    client.as_user('none')
    assert client.get('/api/pet/friends').status_code == 401
