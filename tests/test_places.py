"""Places API uses isolated SQLite and fake sessions / R2, never production data."""
import ast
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

from Backend.Controller import places_db as db, r2_manager

controller = SimpleNamespace(r2_manager=r2_manager)

USERS = {
    'h': {'username': 'curator', 'role': 'horizon'},
    'u': {'username': 'horizon', 'role': 'user'},  # Role, not username, grants access.
    'a': {'username': 'admin', 'role': 'admin'},
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path / "places.db"}')
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    db.init_places_db()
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
    p = create(client, subtitle='St. Louis', body='First line\nSecond line', price_level=2, rating=4.5,
               created_by='spoofed', id='spoofed', cover_url='https://evil.test/image')
    assert p['created_by'] == 'curator' and p['id'] != 'spoofed' and p['cover_url'] is None
    assert p['sort_order'] == 0 and p['published'] == 1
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
    ({'body': []}, 'BAD_PLACE'), ({'link_url': 'x' * 501}, 'BAD_PLACE'),
    ({'price_level': 0}, 'BAD_PLACE'), ({'price_level': 5}, 'BAD_PLACE'), ({'price_level': 1.5}, 'BAD_PLACE'),
    ({'rating': -1}, 'BAD_PLACE'), ({'rating': 5.5}, 'BAD_PLACE'), ({'rating': 4.2}, 'BAD_PLACE'),
    ({'distance_km': -1}, 'BAD_PLACE'), ({'duration_min': 1.5}, 'BAD_PLACE'),
    ({'duration_min': -1}, 'BAD_PLACE'), ({'difficulty': 'extreme'}, 'BAD_PLACE'),
    ({'sort_order': None}, 'BAD_PLACE'), ({'sort_order': True}, 'BAD_PLACE'), ({'sort_order': 0.5}, 'BAD_PLACE'),
    ({'published': 2}, 'BAD_PLACE'), ({'published': '0'}, 'BAD_PLACE'),
    ({'link_url': 'javascript:alert(1)'}, 'BAD_URL'), ({'link_url': '//example.com'}, 'BAD_URL'),
    ({'link_url': 'ftp://example.com'}, 'BAD_URL'), ({'link_url': 'https://'}, 'BAD_URL'),
    ({'link_url': 'https://example.com/a\nb'}, 'BAD_URL'), ({'link_url': 'https://example.com:bad'}, 'BAD_URL'),
    ({'link_url': 'https://example.com\\foo'}, 'BAD_URL'),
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


def test_valid_ranges_and_url(client):
    p = create(client, title='x' * 80, subtitle='x' * 80, summary='x' * 200, address='x' * 200,
               link_url='https://example.com/path?q=1#section', rating=0, price_level=4, sort_order=-2)
    assert p['rating'] == 0 and p['price_level'] == 4
    p = create(client, category='trail', cuisine=None, distance_km=0, duration_min=0, difficulty='easy')
    assert p['duration_min'] == 0 and p['distance_km'] == 0
    assert create(client, link_url='http://example.com')['link_url'].startswith('http://')


@pytest.mark.parametrize('body', [None, [], 'text', 3])
def test_invalid_json(client, body):
    assert client.post('/api/places', json=body).json['code'] == 'INVALID_JSON'


@pytest.mark.parametrize('method,path', [('GET', ''), ('PUT', ''), ('DELETE', ''), ('POST', '/cover'), ('DELETE', '/cover')])
def test_missing_place(client, method, path):
    response = client.open('/api/places/missing' + path, method=method, json={})
    assert response.status_code == 404 and response.json['code'] == 'PLACE_NOT_FOUND'


def test_sort_and_idempotent_initialization(client):
    a = create(client, title='Old', sort_order=0)
    b = create(client, title='New', sort_order=0)
    first = create(client, title='First', sort_order=-1)
    with db.Session() as s:
        s.get(db.Place, a['id']).created_at = datetime(2026, 1, 1)
        s.get(db.Place, b['id']).created_at = datetime(2026, 1, 2)
        s.commit()
    db.init_places_db()
    db.init_places_db()
    assert [p['title'] for p in client.get('/api/places').json['places']] == ['First', 'New', 'Old']
    indexes = inspect(db.engine).get_indexes('places')
    assert any(i['name'] == 'ix_places_category_sort' and i['column_names'] == ['category', 'sort_order'] for i in indexes)
    assert not any(c['name'].endswith('_zh') for c in inspect(db.engine).get_columns('places'))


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
