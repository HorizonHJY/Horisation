"""Favourites (`listing_favorites`) and the swipe deck (`GET /api/market/rail/deck`).

Run:  python -m pytest tests/test_market_favorites.py -q

- saving is idempotent, refused on your own, a missing, blocked, hidden or
  unavailable listing; who saved is private, how many is on every listing
  dict (`favorite_count`) at no extra query per listing;
- the saved list is newest saved first, keeps reserved and sold, drops paused
  and deleted, and its rows go with the listing or the account;
- the deck opens with exactly what `/rail` (seed 0) shows, continues in the
  rotate order, stops at 30, records impressions for the three only, and
  drops the viewer's own and saved listings without moving the shared picks.
"""
from datetime import datetime, timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_controller as mc
from Backend.Controller import market_db as db
from Backend.Controller import moderation_db, places_db, xp_db

DAY = '2026-12-10'


class Site:
    def __init__(self, app):
        self.app = app

    def call(self, who, method, path, status=200, **kwargs):
        client = self.app.test_client()
        if who:
            with client.session_transaction() as state:
                state['session_token'] = who
        response = client.open('/api/market' + path, method=method, **kwargs)
        assert response.status_code == status, response.json
        return response.json

    def saved(self, who='buyer'):
        return [l['id'] for l in self.call(who, 'GET', '/favorites')['listings']]


@pytest.fixture
def site(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/fav.db', connect_args={'check_same_thread': False})
    sessions = sessionmaker(bind=engine)
    for module in (db, moderation_db, xp_db):
        monkeypatch.setattr(module, 'engine', engine)
        monkeypatch.setattr(module, 'Session', sessions)
    db.Base.metadata.create_all(engine)
    moderation_db.init_moderation_db()
    xp_db.Base.metadata.create_all(engine)
    places_db.Base.metadata.create_all(engine)
    for name in ('seller', 'buyer', 'other'):
        db.db_create_user(name, 'secret-password', 'user', display_name=name.title())
        db.db_create_session(name, name, datetime.utcnow() + timedelta(days=1))
    monkeypatch.setattr(mc.r2_manager, 'delete_image', lambda key: None)
    monkeypatch.setattr(mc, '_RAIL_CACHE', {})
    monkeypatch.setattr(mc, '_chicago_today', lambda: DAY)
    app = Flask(__name__)
    app.secret_key = 'fav-test'
    app.config['TESTING'] = True
    app.register_blueprint(mc.market_bp)
    yield Site(app)
    engine.dispose()


def _listing(seller='seller', name='Item', views=0):
    lid = db.create_listing(seller, name, 'desc', 10.0, 'furniture', 'dm')
    db.add_image(lid, f'https://x/{name}.jpg', f'key-{name}', 0)
    with db.Session() as s:
        s.get(db.Listing, lid).view_count = views
        s.commit()
    return lid


def _rows():
    with db.Session() as s:
        return s.query(db.ListingFavorite).count()


def test_saving_is_idempotent_and_newest_saved_first(site):
    a, b = _listing(name='A'), _listing(name='B')
    for lid in (a, b, a):
        assert site.call('buyer', 'PUT', f'/listings/{lid}/favorite') == {'ok': True, 'favorited': True}
    assert _rows() == 2
    assert site.saved() == [b, a]
    assert site.call('buyer', 'GET', f'/listings/{a}?track=0')['listing']['favorited'] is True
    for _ in range(2):
        assert site.call('buyer', 'DELETE', f'/listings/{a}/favorite') == {'ok': True, 'favorited': False}
    assert site.saved() == [b]
    assert site.call('buyer', 'GET', f'/listings/{a}?track=0')['listing']['favorited'] is False


def test_refusals_carry_codes(site):
    mine, paused = _listing(name='Mine'), _listing(name='Paused')
    site.call('seller', 'POST', f'/listings/{paused}/pause')
    assert site.call('seller', 'PUT', f'/listings/{mine}/favorite', status=400)['code'] == 'OWN_LISTING'
    assert site.call('buyer', 'PUT', '/listings/nope/favorite', status=404)['code'] == 'LISTING_NOT_FOUND'
    assert site.call('buyer', 'PUT', f'/listings/{paused}/favorite', status=400)['code'] == 'LISTING_UNAVAILABLE'
    assert site.call(None, 'PUT', f'/listings/{mine}/favorite', status=401)['ok'] is False
    assert site.call(None, 'GET', '/favorites', status=401)['ok'] is False
    assert _rows() == 0


def test_saved_list_keeps_reserved_and_sold_and_drops_paused(site):
    ids = {k: _listing(name=k) for k in ('active', 'reserved', 'sold', 'paused')}
    for lid in ids.values():
        site.call('buyer', 'PUT', f'/listings/{lid}/favorite')
    site.call('seller', 'PUT', f"/listings/{ids['reserved']}/reserve", json={})
    site.call('seller', 'POST', f"/listings/{ids['sold']}/sold", json={'buyer': None})
    site.call('seller', 'POST', f"/listings/{ids['paused']}/pause")
    listings = site.call('buyer', 'GET', '/favorites')['listings']
    assert [l['status'] for l in listings] == ['sold', 'reserved', 'active']
    assert listings[0]['contact'] == ''          # sold: no contact text, as on a profile


def test_favourites_are_private(site):
    lid = _listing()
    site.call('buyer', 'PUT', f'/listings/{lid}/favorite')
    assert site.saved('other') == []
    paths = ('/my', f'/listings/{lid}?track=0', '/my/funnel', f'/listings/{lid}/funnel', '/user/seller')
    before = [site.call('seller', 'GET', path) for path in paths]
    assert before[0]['listings'] and before[1]['listing']['id'] == lid     # the payloads are the real ones
    site.call('other', 'PUT', f'/listings/{lid}/favorite')
    assert _rows() == 2
    after = [site.call('seller', 'GET', path) for path in paths]
    assert before[1]['listing']['favorite_count'] == 1 and after[1]['listing']['favorite_count'] == 2
    count = lambda payloads: str(payloads).replace("'favorite_count': 2", "'favorite_count': 1")
    assert count(after) == count(before)         # a second saver changes the count and nothing else
    assert 'buyer' not in str(after).lower() and 'other' not in str(after).lower()   # never who


def test_every_listing_dict_carries_how_many_saved(site):
    a, b = _listing(name='A', views=9), _listing(name='B')
    site.call('buyer', 'PUT', f'/listings/{a}/favorite')
    site.call('other', 'PUT', f'/listings/{a}/favorite')
    counts = lambda who, path: {l['id']: l['favorite_count'] for l in site.call(who, 'GET', path)['listings']}
    assert counts(None, '/listings') == counts('seller', '/my') == {a: 2, b: 0}
    assert counts('buyer', '/favorites') == {a: 2}           # every saver, not only the one joined on
    assert site.call(None, 'GET', f'/listings/{a}?track=0')['listing']['favorite_count'] == 2
    assert {it['id']: it['favorite_count'] for it in site.call(None, 'GET', '/rail/deck')['items']} == {a: 2, b: 0}
    site.call('other', 'DELETE', f'/listings/{a}/favorite')
    assert counts(None, '/listings')[a] == 1
    site.call('seller', 'POST', f'/listings/{a}/pause')      # the stranger's stub of a paused listing is unchanged
    assert 'favorite_count' not in site.call('buyer', 'GET', f'/listings/{a}')['listing']


def test_the_count_costs_no_query_per_listing(site):
    def counting():                              # statements that read listing_favorites
        seen = []
        note = lambda conn, cursor, statement, *rest: seen.append(statement)
        event.listen(db.engine, 'before_cursor_execute', note)
        listings = site.call(None, 'GET', '/listings')['listings']
        event.remove(db.engine, 'before_cursor_execute', note)
        return len(listings), sum('listing_favorites' in statement for statement in seen)
    _listing(name='L0')
    _, one = counting()
    for i in range(1, 9):
        _listing(name=f'L{i}')
    assert counting() == (9, one) and one <= 2     # the page and its total


def test_blocked_and_hidden_listings_cannot_be_saved_or_read_back(site):
    blocked, hidden, kept = _listing(seller='other', name='Blocked'), _listing(name='Hidden'), _listing(name='Kept')
    for lid in (blocked, hidden, kept):
        site.call('buyer', 'PUT', f'/listings/{lid}/favorite')
    moderation_db.block('other', 'buyer')
    moderation_db.hide('listing', hidden, 'admin')
    assert site.saved() == [kept]
    assert [it['id'] for it in site.call('buyer', 'GET', '/rail/deck')['items']] == []
    site.call('buyer', 'DELETE', f'/listings/{kept}/favorite')
    for lid in (blocked, hidden):
        site.call('buyer', 'DELETE', f'/listings/{lid}/favorite')
        assert site.call('buyer', 'PUT', f'/listings/{lid}/favorite', status=404)['code'] == 'LISTING_NOT_FOUND'
    assert _rows() == 0
    assert [it['id'] for it in site.call('buyer', 'GET', '/rail/deck')['items']] == [kept]
    assert hidden not in [it['id'] for it in site.call(None, 'GET', '/rail/deck')['items']]


def test_a_listing_deleted_meanwhile_is_not_saved(site):
    lid = _listing()
    db.delete_listing(lid, 'seller')
    assert db.add_favorite('buyer', lid) is False and _rows() == 0


def test_rows_go_with_the_listing_and_the_account(site):
    a, b = _listing(name='A'), _listing(name='B')
    for who in ('buyer', 'other'):
        for lid in (a, b):
            site.call(who, 'PUT', f'/listings/{lid}/favorite')
    site.call('seller', 'DELETE', f'/listings/{a}')
    assert _rows() == 2 and site.saved() == [b]
    db.db_delete_user('buyer')
    assert _rows() == 1 and site.saved('other') == [b]


def test_deck_opens_with_the_rail_and_continues_in_rotate_order(site):
    ids = [_listing(name=f'L{i:02d}', views=40 - i) for i in range(40)]
    for lid in ids[30:]:                         # shelf days push these back in the rotate order
        with db.Session() as s:
            s.add(db.RailImpression(listing_id=lid, day='2026-12-08', slot='rotate'))
            s.commit()
    rail = site.call(None, 'GET', '/rail')['items']
    deck = site.call(None, 'GET', '/rail/deck')
    items = deck['items']
    assert deck['day'] == DAY and len(items) == mc.DECK_MAX == 30
    assert [(it['id'], it['slot']) for it in items[:3]] == [(it['id'], it['slot']) for it in rail]
    assert [it['slot'] for it in items[:3]] == ['hot', 'fresh', 'rotate']
    assert all(it['slot'] is None for it in items[3:])
    assert len({it['id'] for it in items}) == 30
    # rotate order: fewest shelf days, then fewest views
    with db.Session() as s:
        shown = {lid for (lid,) in s.query(db.RailImpression.listing_id)}
    key = [(it['id'] in shown, it['view_count']) for it in items[3:]]
    assert key == sorted(key)
    # only the three record impressions, and asking again adds none
    site.call(None, 'GET', '/rail/deck')
    with db.Session() as s:
        today = s.query(db.RailImpression).filter_by(day=DAY).all()
    assert sorted(r.listing_id for r in today) == sorted(it['id'] for it in rail)


def test_personal_filtering_does_not_move_the_shared_picks(site):
    mine = _listing(seller='buyer', name='Mine', views=99)   # the buyer's own, and today's hot
    for i in range(8):
        _listing(name=f'L{i}', views=i)
    rail = [it['id'] for it in site.call(None, 'GET', '/rail')['items']]
    assert rail[0] == mine
    fresh_pick = [it['id'] for it in db.pick_rail_items(DAY)]
    site.call('buyer', 'PUT', f'/listings/{rail[1]}/favorite')
    deck = [it['id'] for it in site.call('buyer', 'GET', '/rail/deck')['items']]
    assert mine not in deck and rail[1] not in deck
    assert deck[0] == rail[2] and len(deck) == 7
    assert [it['id'] for it in db.pick_rail_items(DAY)] == fresh_pick   # a new pick is unmoved
    assert [it['id'] for it in site.call('other', 'GET', '/rail')['items']] == rail
    assert [it['id'] for it in site.call(None, 'GET', '/rail/deck')['items']][:3] == rail
