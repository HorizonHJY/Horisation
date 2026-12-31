"""Bulk import of restaurants from pasted text (POST /api/places/import)."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.test_places import client, create, db  # noqa: F401 (client is a fixture)

TEXT = '''Lulu Seafood | 中餐 | 8224 Olive Blvd, St. Louis, MO

Nudo House ｜ Thai & Vietnamese ｜ 11423 Olive Blvd
A good place | 中餐 | 1 Main St
Pho Grand | 越南菜 | 3195 S Grand Blvd
lulu  SEAFOOD | chinese | elsewhere
Just a name
Blueprint | brunch'''


def send(c, text, **extra):
    return c.post('/api/places/import', json={'text': text, **extra})


def titles(c):
    return sorted(p['title'] for p in c.get('/api/places').json['places'])


def test_preview_checks_every_line_and_writes_nothing(client):
    create(client)
    r = send(client, TEXT)
    assert r.status_code == 200
    assert [(x['line'], x['status'], x.get('code'), x.get('cuisine')) for x in r.json['results']] == [
        (1, 'new', None, 'chinese'), (3, 'new', None, 'thai_viet'), (4, 'skipped', None, 'chinese'),
        (5, 'error', 'BAD_CUISINE', None), (6, 'skipped', None, 'chinese'), (7, 'error', 'BAD_LINE', None),
        (8, 'new', None, 'brunch')]
    assert r.json['results'][3]['text'] == 'Pho Grand | 越南菜 | 3195 S Grand Blvd'
    assert titles(client) == ['A good place']
    # Only a real true saves.
    assert send(client, TEXT, save='true').status_code == 200 and titles(client) == ['A good place']


def test_save_publishes_the_new_ones_and_a_repeat_adds_nothing(client):
    create(client)
    preview = send(client, TEXT).json['results']
    assert send(client, TEXT, save=True).json['results'] == preview
    assert titles(client) == ['A good place', 'Blueprint', 'Lulu Seafood', 'Nudo House']
    client.as_user('u')   # Published: a member sees them.
    lulu = next(p for p in client.get('/api/places').json['places'] if p['title'] == 'Lulu Seafood')
    assert (lulu['category'], lulu['cuisine'], lulu['address']) == ('restaurant', 'chinese', '8224 Olive Blvd, St. Louis, MO')
    assert lulu['published'] == 1 and lulu['created_by'] == 'curator'
    assert lulu['score'] is None and lulu['cover_url'] is None and lulu['top_dishes'] == []
    # Not rated by Horizon yet: the total is the members' own mean.
    rated = client.put(f"/api/places/{lulu['id']}/comment", json={**dict.fromkeys(db.RATING_WEIGHTS, 4), 'text': 'Fresh crab'}).json['place']
    assert (rated['score'], rated['host_score'], rated['comment_count']) == (4, None, 1)
    client.as_user('h')
    assert {x['status'] for x in send(client, TEXT, save=True).json['results']} == {'skipped', 'error'}
    assert len(titles(client)) == 4


@pytest.mark.parametrize('name', [name for c in db.CUISINES for name in c.values()])
def test_every_cuisine_name_is_accepted(client, name):
    assert send(client, f'Shop | {name.upper()} | here').json['results'][0]['status'] == 'new'


@pytest.mark.parametrize('name', ['Thai ＆ Vietnamese', 'Brunch & Cafe\u0301', '日料\u3000'])
def test_cuisine_width_and_accent_form_do_not_matter(client, name):
    assert send(client, f'Shop | {name} | here').json['results'][0]['status'] == 'new'


def test_saving_twice_at_once_adds_each_shop_once(client):
    text = '\n'.join(f'Shop {n} | 中餐' for n in range(50))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: db.import_places(text, 'curator', save=True), range(4)))
    assert len(titles(client)) == 50


@pytest.mark.parametrize('line,code', [(' | 中餐 | 1 Main St', 'BAD_PLACE'), ('x' * 81 + ' | 中餐 | here', 'BAD_PLACE'),
    ('Shop | 中餐 | ' + 'x' * 201, 'BAD_PLACE'), ('Shop | | here', 'BAD_CUISINE'), ('Shop | 中餐 | here | more', 'BAD_LINE')])
def test_wrong_lines_are_marked(client, line, code):
    result = send(client, line, save=True).json['results'][0]
    assert (result['status'], result['code']) == ('error', code)
    assert titles(client) == []


@pytest.mark.parametrize('text', [None, 5, '', ' \n ', '\n'.join(f'Shop {n} | 中餐' for n in range(db.MAX_IMPORT + 1))])
def test_empty_or_too_long_text_is_refused(client, text):
    r = send(client, text, save=True)
    assert (r.status_code, r.json['code'], r.json['params']) == (400, 'BAD_IMPORT', {'max': db.MAX_IMPORT})
    assert titles(client) == []


@pytest.mark.parametrize('token,status', [(None, 401), ('u', 403), ('a', 403)])
def test_only_horizon_can_import(client, token, status):
    client.as_user(token)
    assert send(client, TEXT, save=True).status_code == status
    client.as_user('h')
    assert titles(client) == []
