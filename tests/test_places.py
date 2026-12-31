"""Places API uses isolated SQLite and fake sessions / R2, never production data."""
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from io import BytesIO
from unittest.mock import Mock

import pytest
from flask import Blueprint, Flask, current_app, jsonify, request, session
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

from Backend.Controller import gomoku_db, market_db, moderation_db, places_db as db, r2_manager

controller = SimpleNamespace(r2_manager=r2_manager)

USERS = {
    'h': {'username': 'curator', 'role': 'horizon'},
    'u': {'username': 'horizon', 'role': 'user'},  # Role, not username, grants access.
    'a': {'username': 'admin', 'role': 'admin'},
    'm': {'username': 'mei', 'role': 'user'},
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path / "places.db"}')
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    db.init_places_db()
    # Comments join the authors' names and skip blocked or hidden content.
    monkeypatch.setattr(moderation_db, 'Session', db.Session)
    monkeypatch.setattr(market_db, 'Session', db.Session)
    market_db.Base.metadata.create_all(engine)   # gomoku_db's tables too: closing an account clears them
    moderation_db.Base.metadata.create_all(engine)
    with db.Session.begin() as s:
        s.add(market_db.User(username='mei', display_name='Mei', password='x'))
    # Compile the real decorators/routes without importing UserManager, whose
    # singleton bootstraps default users in the on-disk application database.
    scope = dict(__name__='Backend.Controller.test_places_routes', wraps=wraps,
        session=session, request=request, jsonify=jsonify, Blueprint=Blueprint,
        current_app=current_app, user_manager=SimpleNamespace(validate_session=USERS.get),
        db=db, r2_manager=r2_manager)
    root = Path(__file__).resolve().parents[1] / 'Backend' / 'Controller'
    auth_tree = ast.parse((root / 'auth_controller.py').read_text())
    for name in ('login_required', 'horizon_required'):
        node = next(n for n in auth_tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'auth_controller.py', 'exec'), scope)
    tree = ast.parse((root / 'places_controller.py').read_text())
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, 'places_controller.py', 'exec'), scope)
    monkeypatch.setattr(controller.r2_manager, 'delete_image', Mock(return_value=True))
    monkeypatch.setattr(controller.r2_manager, 'upload_image', Mock(return_value=('places/new', 'https://cdn.test/new.jpg')))
    # Keep the generic login decorator from writing last-seen to the app DB.
    from Backend.Service import activity
    monkeypatch.setattr(activity, 'touch_last_seen', lambda _: None)
    app = Flask(__name__)
    app.secret_key = 'test-only'
    app.config['TESTING'] = True
    app.register_blueprint(scope['places_bp'])
    c = app.test_client()
    def as_user(token='h'):
        with c.session_transaction() as sess:
            sess.clear()
            if token:
                sess['session_token'] = token
    c.as_user = as_user
    c.as_user()
    yield c
    engine.dispose()


def create(c, **fields):
    response = c.post('/api/places', json={'title': 'A good place', 'category': 'restaurant', 'cuisine': 'chinese', **fields})
    assert response.status_code == 201, response.json
    assert 'cover_key' not in response.json['place']
    return response.json['place']


def stored_cover_key(pid):
    with db.Session() as s:
        return s.get(db.Place, pid).cover_key


def upload(c, pid, filename='cover.jpg', content=b'photo'):
    return c.post(f'/api/places/{pid}/cover', data={'cover': (BytesIO(content), filename)}, content_type='multipart/form-data')


def test_crud_and_immutable_fields(client):
    p = create(client, subtitle='St. Louis', body='First line\nSecond line', price_per_person=25, rating_taste=4.5,
               created_by='spoofed', id='spoofed', cover_url='https://evil.test/image')
    assert p['created_by'] == 'curator' and p['id'] != 'spoofed' and p['cover_url'] is None
    assert p['published'] == 1 and p['price_per_person'] == 25 and p['score'] == 4.5 and p['top_dishes'] == []
    assert not {'cover_key', 'link_url', 'price_level', 'sort_order'} & set(p)
    assert client.get(f"/api/places/{p['id']}").json['place'] == p
    r = client.put(f"/api/places/{p['id']}", json={'title': 'Changed', 'created_by': 'spoofed', 'cover_key': 'evil'})
    assert r.status_code == 200 and r.json['place']['title'] == 'Changed'
    assert r.json['place']['created_by'] == 'curator' and 'cover_key' not in r.json['place']
    assert stored_cover_key(p['id']) is None
    assert r.json['place']['updated_at'] >= p['updated_at']
    assert client.delete(f"/api/places/{p['id']}").status_code == 200
    assert client.get(f"/api/places/{p['id']}").status_code == 404


@pytest.mark.parametrize('method,path', [('GET', ''), ('GET', '/categories'), ('GET', '/missing'), ('POST', ''),
    ('PUT', '/missing'), ('DELETE', '/missing'), ('POST', '/missing/cover'), ('DELETE', '/missing/cover')])
def test_all_routes_require_login(client, method, path):
    client.as_user(None)
    assert client.open('/api/places' + path, method=method).status_code == 401


@pytest.mark.parametrize('token', ['u', 'a'])
@pytest.mark.parametrize('method,path', [('POST', ''), ('PUT', '/missing'), ('DELETE', '/missing'),
    ('POST', '/missing/cover'), ('DELETE', '/missing/cover')])
def test_every_write_requires_horizon_role(client, token, method, path):
    client.as_user(token)
    response = client.open('/api/places' + path, method=method, json={})
    assert response.status_code == 403 and response.json['code'] == 'HORIZON_REQUIRED'


@pytest.mark.parametrize('token', ['h', 'u', 'a'])
def test_read_access_categories_and_slash_alias(client, token):
    p = create(client)
    db.set_place_cover(p['id'], 'places/private-key', 'https://cdn.test/cover.jpg')
    client.as_user(token)
    for path in ('/api/places', '/api/places/'):
        response = client.get(path)
        assert response.status_code == 200
        assert response.json['places'][0]['id'] == p['id']
        assert 'cover_key' not in response.json['places'][0]
        assert response.json['places'][0]['cover_url'] == 'https://cdn.test/cover.jpg'
        assert [c['slug'] for c in response.json['categories']] == ['restaurant', 'trail', 'guide']
        assert len(response.json['cuisines']) == 10
    detail = client.get(f"/api/places/{p['id']}").json['place']
    assert 'cover_key' not in detail and detail['cover_url'] == 'https://cdn.test/cover.jpg'
    assert client.get('/api/places/categories').json['cuisines'] == db.CUISINES


def test_unpublished_hidden_from_list_and_detail(client):
    public = create(client)
    private = create(client, published=0)
    for token in ('u', 'a'):
        client.as_user(token)
        assert [p['id'] for p in client.get('/api/places').json['places']] == [public['id']]
        response = client.get(f"/api/places/{private['id']}")
        assert response.status_code == 404 and response.json['code'] == 'PLACE_NOT_FOUND'
    client.as_user('h')
    assert len(client.get('/api/places').json['places']) == 2
    assert client.get(f"/api/places/{private['id']}").status_code == 200


@pytest.mark.parametrize('category,cuisine,valid', [('restaurant', 'chinese', True), ('restaurant', None, False),
    ('restaurant', '', False), ('restaurant', 'unknown', False), ('trail', None, True), ('guide', None, True),
    ('trail', 'chinese', False), ('guide', 'other', False), ('guide', '', False)])
def test_category_cuisine_pairing_on_create_and_update(client, category, cuisine, valid):
    payload = dict(title='Example', category=category, cuisine=cuisine)
    response = client.post('/api/places', json=payload)
    assert response.status_code == (201 if valid else 400)
    if not valid:
        assert response.json['code'] == 'BAD_CUISINE'
    p = create(client)
    response = client.put(f"/api/places/{p['id']}", json=payload)
    assert response.status_code == (200 if valid else 400)
    if not valid:
        assert client.get(f"/api/places/{p['id']}").json['place']['category'] == 'restaurant'


def test_all_cuisines_and_partial_pair_validation(client):
    for cuisine in db.CUISINES:
        assert create(client, cuisine=cuisine['slug'])['cuisine'] == cuisine['slug']
    p = create(client)
    assert client.put(f"/api/places/{p['id']}", json={'category': 'trail'}).json['code'] == 'BAD_CUISINE'
    assert client.put(f"/api/places/{p['id']}", json={'category': 'trail', 'cuisine': None}).status_code == 200
    assert client.put(f"/api/places/{p['id']}", json={'category': 'restaurant'}).json['code'] == 'BAD_CUISINE'


@pytest.mark.parametrize('fields,code', [
    ({'category': 'bad'}, 'BAD_CATEGORY'), ({'category': []}, 'BAD_CATEGORY'),
    ({'title': ''}, 'BAD_PLACE'), ({'title': 42}, 'BAD_PLACE'), ({'title': 'x' * 81}, 'BAD_PLACE'),
    ({'subtitle': 'x' * 81}, 'BAD_PLACE'), ({'summary': 'x' * 201}, 'BAD_PLACE'), ({'address': 'x' * 201}, 'BAD_PLACE'),
    ({'body': []}, 'BAD_PLACE'),
    *[({'price_per_person': bad}, 'BAD_PLACE') for bad in (0, -5, 10000, 12.5, '25', True, [])],
    *[({key: bad}, 'BAD_PLACE') for key in ('rating_value', 'rating_taste', 'rating_portion')
      for bad in (-0.5, 5.5, 4.2, '4', True, [])],
    *[({'top_dishes': bad}, 'BAD_PLACE') for bad in
      ('Dumplings', {}, [1], [None], ['x' * 61], ['a', 'b', 'c', 'd'])],
    *[({'category': 'trail', 'cuisine': None, 'rating': bad}, 'BAD_PLACE') for bad in (-1, 5.5, 4.2, '4', True)],
    ({'distance_km': -1}, 'BAD_PLACE'), ({'duration_min': 1.5}, 'BAD_PLACE'),
    ({'duration_min': -1}, 'BAD_PLACE'), ({'difficulty': 'extreme'}, 'BAD_PLACE'),
    ({'published': 2}, 'BAD_PLACE'), ({'published': '0'}, 'BAD_PLACE'),
])
def test_validation_on_create_and_update(client, fields, code):
    response = client.post('/api/places', json={'category': 'restaurant', 'cuisine': 'chinese', 'title': 'Valid', **fields})
    assert response.status_code == 400 and response.json['code'] == code
    p = create(client)
    response = client.put(f"/api/places/{p['id']}", json=fields)
    assert response.status_code == 400 and response.json['code'] == code


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'), 10**400, True, '4'])
def test_nonfinite_and_wrong_numeric_types(value):
    with pytest.raises(db.PlaceError):
        db._validate({'category': 'trail', 'title': 'Trail', 'distance_km': value})


def test_valid_ranges(client):
    p = create(client, title='x' * 80, subtitle='x' * 80, summary='x' * 200, address='x' * 200,
               price_per_person=9999, rating_value=0, rating_taste=5, rating_portion=0.5,
               top_dishes=[' Soup dumplings ', '', 'x' * 60, '  ', 'Tea'])
    assert (p['price_per_person'], p['rating_value'], p['rating_taste'], p['rating_portion']) == (9999, 0, 5, 0.5)
    assert p['top_dishes'] == ['Soup dumplings', 'x' * 60, 'Tea']
    p = create(client, category='trail', cuisine=None, distance_km=0, duration_min=0, difficulty='easy')
    assert p['duration_min'] == 0 and p['distance_km'] == 0


@pytest.mark.parametrize('body', [None, [], 'text', 3])
def test_invalid_json(client, body):
    assert client.post('/api/places', json=body).json['code'] == 'INVALID_JSON'


@pytest.mark.parametrize('method,path', [('GET', ''), ('PUT', ''), ('DELETE', ''), ('POST', '/cover'), ('DELETE', '/cover')])
def test_missing_place(client, method, path):
    response = client.open('/api/places/missing' + path, method=method, json={})
    assert response.status_code == 404 and response.json['code'] == 'PLACE_NOT_FOUND'


def set_columns(pid, **values):
    with db.Session() as s:
        for key, value in values.items():
            setattr(s.get(db.Place, pid), key, value)
        s.commit()


@pytest.mark.parametrize('value,taste,portion,expected', [
    (4, 5, 3, 4.25),                      # .25*4 + .5*5 + .25*3
    (0, 0, 0, 0), (5, 5, 5, 5),
    (None, 4, 1, 3),                      # 50:25 between taste and portion
    (4, 5, None, 14 / 3), (2, None, 3, 2.5), (None, None, 1.5, 1.5),
    (None, None, None, None),
])
def test_weighted_total_reweights_missing_parts(client, value, taste, portion, expected):
    p = create(client, rating_value=value, rating_taste=taste, rating_portion=portion)
    assert p['score'] == (None if expected is None else pytest.approx(expected))


def test_weights_have_one_source_and_reach_the_client(client, monkeypatch):
    p = create(client, rating_value=0, rating_taste=5)
    for path in ('', '/categories'):
        assert client.get('/api/places' + path).json['rating_weights'] == db.RATING_WEIGHTS
    monkeypatch.setitem(db.RATING_WEIGHTS, 'rating_value', 150)
    assert client.get(f"/api/places/{p['id']}").json['place']['score'] == 1.25


def test_restaurant_total_cannot_be_typed_and_old_rating_is_the_fallback(client):
    p = create(client, rating=5, score=5)
    assert p['rating'] is None and p['score'] is None
    url = f"/api/places/{p['id']}"
    set_columns(p['id'], rating=4.5)
    # Ignored whatever it is, not validated first.
    for rating in (1, 4.3, 'x'):
        assert client.put(url, json={'title': 'Edited', 'rating': rating}).json['place']['score'] == 4.5
    assert create(client, rating=4.3)['score'] is None
    assert client.put(url, json={'rating_taste': 2}).json['place']['score'] == 2
    assert client.put(url, json={'rating_taste': None}).json['place']['score'] == 4.5


def test_trail_and_guide_use_their_single_rating(client):
    for category in ('trail', 'guide'):
        p = create(client, category=category, cuisine=None, rating=3.5)
        assert p['score'] == 3.5
        for extra in ({'price_per_person': 20}, {'rating_taste': 4}, {'top_dishes': ['Soup']}):
            response = client.put(f"/api/places/{p['id']}", json=extra)
            assert response.status_code == 400 and response.json['code'] == 'BAD_PLACE'
        # Its rating does not turn into a restaurant's total.
        moved = client.put(f"/api/places/{p['id']}", json={'category': 'restaurant', 'cuisine': 'other'}).json['place']
        assert moved['score'] is None


def test_leaving_restaurants_drops_restaurant_only_fields(client):
    p = create(client, price_per_person=25, rating_taste=4, top_dishes=['Soup'])
    p = client.put(f"/api/places/{p['id']}", json={'category': 'trail', 'cuisine': None}).json['place']
    assert (p['price_per_person'], p['rating_taste'], p['top_dishes'], p['score']) == (None, None, [], None)


def test_leaving_restaurants_keeps_the_old_single_rating(client):
    # It rates the place as a whole, which is what a trail or guide rating is.
    p = create(client)
    set_columns(p['id'], rating=4.5)
    p = client.put(f"/api/places/{p['id']}", json={'category': 'trail', 'cuisine': None}).json['place']
    assert (p['rating'], p['score']) == (4.5, 4.5)


def test_timestamps_sort_as_text(client):
    pid = create(client)['id']
    set_columns(pid, created_at=datetime(2026, 1, 5))
    assert client.get(f'/api/places/{pid}').json['place']['created_at'] == '2026-01-05T00:00:00.000000Z'


def test_order_is_unrounded_total_then_newest_with_unrated_last(client):
    rows = [
        ('unrated old', {}, 1), ('unrated new', {}, 2),
        ('zero', {'rating_taste': 0}, 3),
        # 4.625 and 4.667 both read 4.6 / 4.7 on screen; order uses the exact value.
        ('4.625', {'rating_value': 4.5, 'rating_taste': 5, 'rating_portion': 4}, 9),
        ('4.667', {'rating_value': 4, 'rating_taste': 5}, 4),
        ('tie old', {'rating_taste': 3}, 5), ('tie new', {'rating_portion': 3}, 6),
        ('legacy', {}, 7),
    ]
    for title, fields, day in rows:
        pid = create(client, title=title, **fields)['id']
        # An old manual sort position must no longer matter.
        set_columns(pid, created_at=datetime(2026, 1, day), sort_order=day,
                    **({'rating': 3.5} if title == 'legacy' else {}))
    assert [p['title'] for p in client.get('/api/places').json['places']] == [
        '4.667', '4.625', 'legacy', 'tie new', 'tie old', 'zero', 'unrated new', 'unrated old']


OLD_SCHEMA = """CREATE TABLE places (
    id VARCHAR(36) NOT NULL, category VARCHAR(20) NOT NULL, cuisine VARCHAR(20), title VARCHAR(80) NOT NULL,
    subtitle VARCHAR(80) NOT NULL, summary VARCHAR(200) NOT NULL, body TEXT NOT NULL, cover_url TEXT, cover_key TEXT,
    link_url VARCHAR(500) NOT NULL, address VARCHAR(200) NOT NULL, price_level INTEGER, rating FLOAT,
    distance_km FLOAT, duration_min INTEGER, difficulty VARCHAR(10), sort_order INTEGER DEFAULT '0' NOT NULL,
    published INTEGER DEFAULT '1' NOT NULL, created_by VARCHAR(100) NOT NULL, created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL, PRIMARY KEY (id))"""
OLD_COMMENTS = """CREATE TABLE place_comments (
    id VARCHAR(36) NOT NULL, place_id VARCHAR(36) NOT NULL, username VARCHAR(100) NOT NULL, score FLOAT NOT NULL,
    text VARCHAR(500) NOT NULL, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL, PRIMARY KEY (id))"""


def test_migration_from_the_old_table_keeps_data_and_reruns(client, tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path / "old.db"}')
    old = ('r1', 'restaurant', 'chinese', 'Old place', 'Sub', 'Sum', 'Body', None, None, 'https://example.com/x',
           '1 Main St', 3, 4.5, None, None, None, -7, 1, 'curator', '2026-01-01 00:00:00.000000', '2026-01-01 00:00:00.000000')
    with engine.begin() as conn:
        conn.exec_driver_sql(OLD_SCHEMA)
        conn.exec_driver_sql('CREATE INDEX ix_places_category_sort ON places (category, sort_order)')
        conn.exec_driver_sql(f"INSERT INTO places VALUES ({','.join('?' * len(old))})", old)
        old_columns = [c['name'] for c in inspect(conn).get_columns('places')]
        conn.exec_driver_sql(OLD_COMMENTS)
        conn.exec_driver_sql("INSERT INTO place_comments VALUES ('c1', 'r1', 'mei', 2, 'Old words', '2026-01-01 00:00:00.000000', '2026-01-01 00:00:00.000000')")
    market_db.Base.metadata.create_all(engine)   # the detail page joins users and moderation
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    # Several workers start together, then a restart.
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: db.init_places_db(), range(4)))
    db.init_places_db()
    # A normal start takes no write lock: it works while another writer holds it.
    with engine.connect() as writer:
        writer.exec_driver_sql('BEGIN IMMEDIATE')
        db.init_places_db()
        writer.rollback()
    columns = [c['name'] for c in inspect(engine).get_columns('places')]
    assert columns == old_columns + ['price_per_person', 'rating_value', 'rating_taste', 'rating_portion', 'top_dishes']

    def stored():
        with engine.connect() as conn:
            return conn.exec_driver_sql(f"SELECT {','.join(old_columns)} FROM places").one()
    assert tuple(stored()) == old
    response = client.get('/api/places/r1').json
    p, words = response['place'], response['comments'][0]
    assert (words['score'], words['text'], words['rating_value'], words['rating_taste'], words['rating_portion']) == (2, 'Old words', None, None, None)
    assert p['host_score'] == 4.5 and p['score'] == pytest.approx((5 * 4.5 + 2) / 6) and p['price_per_person'] is None and p['top_dishes'] == []
    # A later edit leaves the retired columns alone, even if an old page sends them.
    response = client.put('/api/places/r1', json={'title': 'New', 'link_url': '', 'price_level': None, 'sort_order': 0,
                                                  'price_per_person': 25, 'top_dishes': ['Soup']})
    assert response.status_code == 200 and response.json['place']['top_dishes'] == ['Soup']
    row = stored()
    assert (row.link_url, row.price_level, row.sort_order, row.rating) == ('https://example.com/x', 3, -7, 4.5)
    engine.dispose()


def test_cover_replace_remove_and_place_delete(client, monkeypatch):
    p = create(client)
    pid = p['id']
    db.set_place_cover(pid, 'places/old', 'https://cdn.test/old.jpg')
    def store(place_id, key, url):
        assert controller.r2_manager.delete_image.call_count == 0
        return original(place_id, key, url)
    original = db.set_place_cover
    monkeypatch.setattr(db, 'set_place_cover', store)
    response = upload(client, pid)
    assert response.status_code == 200 and response.json['place']['cover_url'] == 'https://cdn.test/new.jpg'
    assert 'cover_key' not in response.json['place'] and stored_cover_key(pid) == 'places/new'
    controller.r2_manager.upload_image.assert_called_once()
    assert controller.r2_manager.upload_image.call_args.kwargs['prefix'] == 'places'
    controller.r2_manager.delete_image.assert_called_once_with('places/old')
    monkeypatch.setattr(db, 'set_place_cover', original)
    response = client.delete(f'/api/places/{pid}/cover')
    assert response.status_code == 200 and response.json['place']['cover_url'] is None
    assert 'cover_key' not in response.json['place'] and stored_cover_key(pid) is None
    controller.r2_manager.delete_image.assert_called_with('places/new')
    db.set_place_cover(pid, 'places/final', 'https://cdn.test/final.jpg')
    assert client.delete(f'/api/places/{pid}').status_code == 200
    controller.r2_manager.delete_image.assert_called_with('places/final')


def test_cover_db_failure_deletes_new_only(client, monkeypatch):
    pid = create(client)['id']
    db.set_place_cover(pid, 'places/old', 'https://cdn.test/old.jpg')
    monkeypatch.setattr(db, 'set_place_cover', Mock(side_effect=RuntimeError('db down')))
    with pytest.raises(RuntimeError):
        upload(client, pid)
    controller.r2_manager.delete_image.assert_called_once_with('places/new')
    assert stored_cover_key(pid) == 'places/old'


def test_cover_upload_failure_keeps_entry_and_old_cover(client, monkeypatch):
    pid = create(client)['id']
    db.set_place_cover(pid, 'places/old', 'https://cdn.test/old.jpg')
    monkeypatch.setattr(controller.r2_manager, 'upload_image', Mock(side_effect=RuntimeError('r2 down')))
    response = upload(client, pid)
    assert response.status_code == 502 and response.json['code'] == 'COVER_UPLOAD_FAILED'
    assert stored_cover_key(pid) == 'places/old'
    controller.r2_manager.delete_image.assert_not_called()


@pytest.mark.parametrize('filename,content,code', [('cover.gif', b'a', 'IMAGE_TYPE'),
    ('cover.png', b'a' * (5 * 1024 * 1024 + 1), 'IMAGE_TOO_LARGE')])
def test_bad_cover(client, filename, content, code):
    pid = create(client)['id']
    response = upload(client, pid, filename, content)
    assert response.status_code == 400 and response.json['code'] == code
    controller.r2_manager.upload_image.assert_not_called()


def test_cover_missing_and_exact_size_limit(client):
    pid = create(client)['id']
    assert client.post(f'/api/places/{pid}/cover').json['code'] == 'IMAGE_REQUIRED'
    assert upload(client, pid, 'cover.PNG', b'a' * (5 * 1024 * 1024)).status_code == 200


def test_cleanup_failure_does_not_undo_db_commit(client, monkeypatch):
    pid = create(client)['id']
    db.set_place_cover(pid, 'places/old', 'https://cdn.test/old.jpg')
    monkeypatch.setattr(controller.r2_manager, 'delete_image', Mock(side_effect=RuntimeError('r2 down')))
    assert upload(client, pid).status_code == 200
    assert stored_cover_key(pid) == 'places/new'
    assert client.delete(f'/api/places/{pid}').status_code == 200
    with pytest.raises(db.PlaceError):
        db.get_place(pid, True)


def parts(score):
    """The three parts of a restaurant, all the same: the total is that score."""
    return dict.fromkeys(db.RATING_WEIGHTS, score)


def comment(c, pid, token, score=4, text='Good soup'):
    c.as_user(token)
    response = c.put(f'/api/places/{pid}/comment', json={**parts(score), 'text': text})
    assert response.status_code == 200, response.json
    return next(x for x in response.json['comments'] if x['username'] == USERS[token]['username'])


def total(c, pid):
    return c.get(f'/api/places/{pid}').json['place']['score']


def test_total_weighs_horizon_as_five_members(client):
    pid = create(client, rating_taste=5)['id']
    comment(client, pid, 'm', 2)
    comment(client, pid, 'u', 3)
    place = client.get(f'/api/places/{pid}').json['place']
    assert place['score'] == pytest.approx((5 * 5 + 2 + 3) / 7)
    assert place['host_score'] == 5 and place['comment_count'] == 2
    assert client.get('/api/places').json['places'][0]['score'] == place['score']
    # Horizon's own comment is shown, but his score is not counted a second time.
    comment(client, pid, 'h', 0)
    assert total(client, pid) == place['score']
    # An edit of the entry answers with the same total.
    assert client.put(f'/api/places/{pid}', json={'title': 'New'}).json['place']['score'] == place['score']


def test_total_without_a_horizon_score_is_the_members_mean(client):
    pid = create(client)['id']
    assert total(client, pid) is None
    comment(client, pid, 'm', 2)
    comment(client, pid, 'u', 3)
    assert total(client, pid) == 2.5


def test_one_comment_each_edited_in_place_and_deleted_with_its_score(client):
    pid = create(client, rating_taste=5)['id']
    first = comment(client, pid, 'm', 2)
    again = comment(client, pid, 'm', 3, '  Better now  ')
    assert again['id'] == first['id'] and again['created_at'] == first['created_at']
    assert (again['score'], again['text'], again['display_name']) == (3, 'Better now', 'Mei')
    path = f"/api/places/comments/{first['id']}"
    for token in ('u', 'a'):       # neither another member nor an admin
        client.as_user(token)
        assert client.delete(path).json['code'] == 'COMMENT_NOT_FOUND'
    client.as_user('m')
    response = client.delete(path)
    assert response.json['comments'] == [] and response.json['place']['score'] == 5


@pytest.mark.parametrize('body', [{'text': 'no score'}, parts(4), {**parts(4), 'text': '  '}, {**parts(4), 'text': 7},
    *({**parts(4), 'rating_taste': bad, 'text': 'x'} for bad in (4.2, 6, -1, True, '4', None)),
    {'score': 4, 'text': 'a total without its parts'}, {**parts(4), 'text': 'x' * (db.COMMENT_LIMIT + 1)}])
def test_a_comment_needs_words_and_a_score(client, body):
    pid = create(client)['id']
    client.as_user('m')
    response = client.put(f'/api/places/{pid}/comment', json=body)
    assert response.status_code == 400 and response.json['code'] == 'BAD_COMMENT'
    assert client.get(f'/api/places/{pid}').json['comments'] == []


def test_a_restaurant_comment_is_scored_on_the_same_parts_and_weights(client):
    given = {'rating_value': 2, 'rating_taste': 5, 'rating_portion': 3.5}
    pid = create(client, **given)['id']
    client.as_user('m')
    response = client.put(f'/api/places/{pid}/comment', json={**given, 'score': 0, 'text': 'Nice'}).json   # a sent total is ignored
    mine = response['comments'][0]
    assert {key: mine[key] for key in given} == given
    assert mine['score'] == response['place']['host_score'] == (25 * 2 + 50 * 5 + 25 * 3.5) / 100


@pytest.mark.parametrize('category', ['trail', 'guide'])
def test_trail_and_guide_comments_keep_one_score(client, category):
    pid = create(client, category=category, cuisine=None)['id']
    client.as_user('m')
    path = f'/api/places/{pid}/comment'
    mine = client.put(path, json={**parts(1), 'score': 4.5, 'text': 'Nice'}).json['comments'][0]
    assert mine['score'] == 4.5 and [mine[key] for key in db.RATING_WEIGHTS] == [None] * 3
    for bad in (None, 4.2, 6, True):
        assert client.put(path, json={**parts(4), 'score': bad, 'text': 'x'}).json['code'] == 'BAD_COMMENT'


def test_a_restaurant_comment_can_be_reworded_after_the_place_becomes_a_trail(client):
    pid = create(client)['id']
    client.as_user('m')
    path = f'/api/places/{pid}/comment'
    score = client.put(path, json={**parts(4.5), 'rating_value': 4, 'text': 'x'}).json['comments'][0]['score']
    assert score == 4.375
    client.as_user('h')
    assert client.put(f'/api/places/{pid}', json={'category': 'trail', 'cuisine': None}).status_code == 200
    client.as_user('m')
    assert client.put(path, json={'score': score, 'text': 'New words'}).json['comments'][0]['score'] == score
    assert client.put(path, json={'score': 4.125, 'text': 'x'}).json['code'] == 'BAD_COMMENT'


def test_a_comment_from_before_the_parts_keeps_its_score_until_it_gets_them(client):
    pid = create(client, rating_taste=5)['id']
    with db.Session.begin() as s:
        s.add(db.PlaceComment(place_id=pid, username='mei', score=2, text='Old'))
    assert total(client, pid) == pytest.approx(27 / 6)
    client.as_user('m')
    path = f'/api/places/{pid}/comment'
    mine = client.put(path, json={'text': 'New words'}).json['comments'][0]
    assert (mine['score'], mine['text'], mine['rating_taste']) == (2, 'New words', None)
    # A page still open from before the parts: refused, not a new score quietly dropped.
    assert client.put(path, json={'score': 5, 'text': 'x'}).json['code'] == 'BAD_COMMENT'
    assert client.put(path, json={'rating_taste': 4, 'text': 'x'}).json['code'] == 'BAD_COMMENT'
    assert client.put(path, json={**parts(4), 'text': 'x'}).json['comments'][0]['score'] == 4
    assert client.put(path, json={'text': 'x'}).json['code'] == 'BAD_COMMENT'   # it has its parts now


def test_comments_follow_the_entry(client):
    hidden = create(client, published=0)['id']
    client.as_user('m')
    assert client.put(f'/api/places/{hidden}/comment', json={**parts(4), 'text': 'x'}).status_code == 404
    client.as_user()
    pid = create(client)['id']
    cid = comment(client, pid, 'm')['id']
    client.as_user('u')
    client.put(f'/api/places/comments/{cid}/vote', json={'value': 1})
    client.as_user()
    client.put(f'/api/places/{pid}', json={'published': 0})
    client.as_user('u')
    assert client.put(f'/api/places/comments/{cid}/vote', json={'value': -1}).status_code == 404
    client.as_user()
    client.delete(f'/api/places/{pid}')
    with db.Session() as s:
        assert s.query(db.PlaceComment).count() == s.query(db.PlaceCommentVote).count() == 0


def test_votes_count_but_only_horizon_sees_whose(client):
    pid = create(client)['id']
    first, second = comment(client, pid, 'm'), comment(client, pid, 'a')
    assert [c['id'] for c in client.get(f'/api/places/{pid}').json['comments']] == [second['id'], first['id']]
    path = f"/api/places/comments/{first['id']}/vote"
    client.as_user('u')
    for value, likes, dislikes in ((1, 1, 0), (1, 1, 0), (-1, 0, 1), (0, 0, 0), (1, 1, 0)):
        voted = client.put(path, json={'value': value}).json['comment']
        assert (voted['likes'], voted['dislikes'], voted['my_vote']) == (likes, dislikes, value)
    client.as_user('m')
    assert client.put(path, json={'value': 1}).json['code'] == 'OWN_COMMENT'
    response = client.get(f'/api/places/{pid}')
    assert [c['id'] for c in response.json['comments']] == [first['id'], second['id']]   # most liked first
    assert response.json['comments'][0]['my_vote'] == 0 and response.json['comments'][0]['likes'] == 1
    assert 'horizon' not in response.get_data(as_text=True)   # the voter's username
    for token, status in (('m', 403), ('a', 403), (None, 401)):
        client.as_user(token)
        assert client.get(path + 's').status_code == status
    client.as_user()
    assert [(v['username'], v['value']) for v in client.get(path + 's').json['votes']] == [('horizon', 1)]


@pytest.mark.parametrize('value', [2, True, '1', None, 0.5])
def test_bad_vote(client, value):
    pid = create(client)['id']
    cid = comment(client, pid, 'm')['id']
    client.as_user('u')
    assert client.put(f'/api/places/comments/{cid}/vote', json={'value': value}).json['code'] == 'BAD_VOTE'


def test_blocked_and_hidden_comments(client):
    pid = create(client, rating_taste=5)['id']
    cid = comment(client, pid, 'm', 1)['id']
    comment(client, pid, 'u', 5)
    with db.Session.begin() as s:
        s.add(moderation_db.Block(blocker='horizon', blocked='mei'))
    client.as_user('u')
    response = client.get(f'/api/places/{pid}').json
    # A block hides the words from one person; the total stays the same for all.
    assert [c['username'] for c in response['comments']] == ['horizon']
    assert response['place']['score'] == pytest.approx(31 / 7)
    assert client.put(f'/api/places/comments/{cid}/vote', json={'value': 1}).status_code == 404
    moderation_db.hide('place_comment', cid, 'curator', None)
    client.as_user('a')
    response = client.get(f'/api/places/{pid}').json
    assert [c['username'] for c in response['comments']] == ['horizon']
    assert response['place']['score'] == 5 and response['place']['comment_count'] == 1
    # Its author can neither edit it nor delete it to post it again.
    client.as_user('m')
    r = client.put(f'/api/places/{pid}/comment', json={**parts(5), 'text': 'Again'})
    assert (r.status_code, r.json['code']) == (403, 'COMMENT_HIDDEN')
    assert client.delete(f'/api/places/comments/{cid}').status_code == 404


def test_a_draft_place_keeps_its_comments_and_a_closed_account_takes_its_votes(client):
    pid = create(client)['id']
    cid = comment(client, pid, 'a')['id']
    client.as_user('m')
    client.put(f'/api/places/comments/{cid}/vote', json={'value': -1})
    client.as_user()
    client.put(f'/api/places/{pid}', json={'published': 0})
    client.as_user('a')
    assert client.delete(f'/api/places/comments/{cid}').status_code == 404
    client.as_user()
    assert client.get(f'/api/places/{pid}').json['comments'][0]['dislikes'] == 1
    assert market_db.db_delete_user('mei')
    assert client.get(f'/api/places/{pid}').json['comments'][0]['dislikes'] == 0


@pytest.mark.parametrize('method,path', [('PUT', '/x/comment'), ('DELETE', '/comments/x'), ('PUT', '/comments/x/vote'),
    ('GET', '/comments/x/votes')])
def test_comment_routes_require_login(client, method, path):
    client.as_user(None)
    assert client.open('/api/places' + path, method=method, json={}).status_code == 401
