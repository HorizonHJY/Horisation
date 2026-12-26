"""`GET /api/market/rail` never serves a listing that left the shelf.

Production runs several gunicorn workers and each has its own `_RAIL_CACHE`.
`Worker` stands in for one: its requests see only its own cache dict, while
all of them share one SQLite file. Every change is made through worker A and
checked on worker B, whose cache nobody cleared.
"""
from datetime import datetime, timedelta

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from Backend.Controller import market_controller as mc
from Backend.Controller import market_db as db
from Backend.Controller import moderation_db, xp_db


class Worker:
    def __init__(self, app, monkeypatch):
        self.client, self.monkeypatch, self.cache = app.test_client(), monkeypatch, {}
        with self.client.session_transaction() as state:
            state['session_token'] = 'seller'

    def call(self, method, path, **kwargs):
        self.monkeypatch.setattr(mc, '_RAIL_CACHE', self.cache)
        response = self.client.open('/api/market' + path, method=method, **kwargs)
        assert response.status_code == 200, response.json
        return response.json

    def rail(self):
        return self.call('GET', '/rail')['items']


@pytest.fixture
def site(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/rail.db',
                           connect_args={'check_same_thread': False})
    sessions = sessionmaker(bind=engine)
    for module in (db, moderation_db, xp_db):
        monkeypatch.setattr(module, 'engine', engine)
        monkeypatch.setattr(module, 'Session', sessions)
    db.Base.metadata.create_all(engine)
    moderation_db.init_moderation_db()
    xp_db.Base.metadata.create_all(engine)
    db.db_create_user('seller', 'secret-password', 'user', display_name='Seller')
    db.db_create_session('seller', 'seller', datetime.utcnow() + timedelta(days=1))
    dropped = []
    monkeypatch.setattr(mc.r2_manager, 'delete_image', dropped.append)
    app = Flask(__name__)
    app.secret_key = 'rail-test'
    app.config['TESTING'] = True
    app.register_blueprint(mc.market_bp)
    for i in range(6):
        lid = db.create_listing('seller', f'Item {i}', 'desc', 10.0, 'furniture', 'dm')
        db.add_image(lid, f'https://x/{i}.jpg', f'key-{i}', 0)
    a, b = Worker(app, monkeypatch), Worker(app, monkeypatch)
    yield a, b, dropped
    engine.dispose()


def _warm_b(b):
    first = b.rail()
    assert len(first) == 3 and len(b.cache) == 1
    return first


REMOVALS = {
    'delete': lambda w, it: w.call('DELETE', f"/listings/{it['id']}"),
    'bulk_delete': lambda w, it: w.call('POST', '/listings/bulk',
                                        json={'action': 'delete', 'ids': [it['id']]}),
    'sold': lambda w, it: w.call('POST', f"/listings/{it['id']}/sold", json={'buyer': None}),
    'paused': lambda w, it: w.call('POST', '/listings/bulk',
                                   json={'action': 'pause', 'ids': [it['id']]}),
    'reserved': lambda w, it: w.call('PUT', f"/listings/{it['id']}/reserve", json={}),
    'last_photo': lambda w, it: w.call(
        'DELETE', f"/listings/{it['id']}/images/{it['images'][0]['id']}"),
}


@pytest.mark.parametrize('slot', [0, 1, 2])
@pytest.mark.parametrize('how', REMOVALS)
def test_other_worker_replaces_a_listing_that_left_the_shelf(site, how, slot):
    a, b, _ = site
    gone = _warm_b(b)[slot]
    REMOVALS[how](a, gone)

    after = b.rail()
    assert gone['id'] not in {it['id'] for it in after}
    assert [it['slot'] for it in after] == ['hot', 'fresh', 'rotate']   # refilled
    assert len({it['id'] for it in after}) == 3
    assert all(it['status'] == 'active' and it['images'] for it in after)


def test_other_worker_never_serves_a_photo_dropped_from_storage(site):
    """The listing stays on the shelf with its second photo."""
    a, b, dropped = site
    item = _warm_b(b)[0]
    db.add_image(item['id'], 'https://x/second.jpg', 'key-second', 1)
    a.call('DELETE', f"/listings/{item['id']}/images/{item['images'][0]['id']}")
    assert len(dropped) == 1
    after = b.rail()[0]
    assert after['id'] == item['id']
    assert [img['url'] for img in after['images']] == ['https://x/second.jpg']


def test_edit_shows_on_the_other_worker_without_moving_the_shelf(site):
    _, b, _ = site
    before = _warm_b(b)
    assert db.update_listing(before[0]['id'], 'seller', title='Renamed', price=7.0)
    after = b.rail()
    assert [it['id'] for it in after] == [it['id'] for it in before]
    assert (after[0]['title'], after[0]['price']) == ('Renamed', 7.0)


def test_unchanged_shelf_is_served_from_the_cached_choice(site, monkeypatch):
    _, b, _ = site
    before = _warm_b(b)
    monkeypatch.setattr(db, 'pick_rail_items', lambda *a, **k: pytest.fail('picked again'))
    assert b.rail() == before


def test_shelf_shrinks_when_nothing_is_left_to_refill(site):
    a, b, _ = site
    for _ in range(6):
        a.call('DELETE', f"/listings/{b.rail()[0]['id']}")
    assert b.rail() == []
