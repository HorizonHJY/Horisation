"""Truth or Dare question bank: size, shape, the ids that ratings hang on.

Run:  python -m pytest tests/test_tod_bank.py -q
Reads the JSON files only; the API test uses a temp SQLite file.
How cards are dealt is tested in frontend/src/lib/__tests__/todDeal.test.js.
"""

import json
import os
import re
import sys
import unicodedata
from collections import defaultdict

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Backend.Controller import auth_controller, tod_controller, tod_db   # noqa: E402

MIN_PER_POOL = 60


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as f:
        return json.load(f)


BANK = read('Backend', 'data', 'tod_prompts.json')['prompts']
BY_ID = {p['id']: p for p in BANK}
# The 128 prompts live before the bank grew (2026-12-25). Ratings are stored by id.
LEGACY = read('tests', 'fixtures', 'tod_legacy_prompts.json')


def key(p):
    return p.get('same_as') or p['id']


def plain(text):
    """Text without punctuation, spaces or width differences."""
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', text)).lower()


@pytest.mark.parametrize('level', tod_db.LEVELS)
@pytest.mark.parametrize('kind', tod_db.KINDS)
def test_every_pool_has_enough_different_prompts(level, kind):
    keys = {key(p) for p in BANK if p['level'] == level and p['kind'] == kind}
    assert len(keys) >= MIN_PER_POOL


def test_ids_are_unique():
    assert len(BY_ID) == len(BANK)


def test_old_ids_keep_their_meaning():
    assert len(LEGACY) == 128
    for pid, old in LEGACY.items():
        now = BY_ID[pid]
        assert {k: now[k] for k in ('kind', 'level', 'text')} == old, pid


def test_fields_are_complete():
    for p in BANK:
        assert set(p) <= {'id', 'kind', 'level', 'text', 'timer', 'same_as'}, p['id']
        assert p['kind'] in tod_db.KINDS and p['level'] in tod_db.LEVELS, p['id']
        assert p['text'] == p['text'].strip() and p['text'], p['id']
        assert re.fullmatch(rf"{p['level']}-[td]-\d\d", p['id']), p['id']
        if p['id'] not in LEGACY:
            assert p['id'].split('-')[1] == p['kind'][0], p['id']


def test_dares_have_a_timer_and_new_truths_do_not():
    for p in BANK:
        if p['kind'] == 'dare':
            assert type(p.get('timer')) is int and 10 <= p['timer'] <= 90, p['id']
        elif p['id'] not in LEGACY:
            assert 'timer' not in p, p['id']


def test_same_as_points_at_an_old_prompt_that_stands_for_the_group():
    for p in BANK:
        if 'same_as' in p:
            root = BY_ID[p['same_as']]
            assert root['id'] != p['id'] and 'same_as' not in root, p['id']
            assert root['kind'] == p['kind'], p['id']
            # A new prompt that repeats another one is dropped, not linked.
            assert p['id'] in LEGACY, p['id']


def test_no_text_appears_twice():
    """One old pair shares its text. Both ids have to stay, so they are linked
    and dealt as one prompt."""
    groups = defaultdict(set)
    for p in BANK:
        groups[plain(p['text'])].add(p['id'])
    repeated = [ids for ids in groups.values() if len(ids) > 1]
    assert repeated == [{'ice-d-03', 'normal-d-02'}]
    assert BY_ID['normal-d-02']['same_as'] == 'ice-d-03'


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/t.db', connect_args={'check_same_thread': False})
    monkeypatch.setattr(tod_db, 'engine', engine)
    monkeypatch.setattr(tod_db, 'Session', sessionmaker(bind=engine))
    monkeypatch.setattr(auth_controller.user_manager, 'validate_session',
                        lambda token: {'username': 'ann', 'role': 'user'})
    tod_db.init_tod_db()
    app = Flask(__name__)
    app.secret_key = 'test'
    app.register_blueprint(tod_controller.tod_bp)
    with app.test_client() as c:
        with c.session_transaction() as s:
            s['session_token'] = 'x'
        yield c
    engine.dispose()


@pytest.mark.parametrize('level', tod_db.LEVELS)
def test_api_serves_a_whole_level_with_its_links(client, level):
    served = client.get(f'/api/tod/prompts?level={level}').get_json()['prompts']
    assert served == [p for p in BANK if p['level'] == level]


@pytest.mark.parametrize('query', ['', '?level=', '?level=random'])
def test_random_leaves_out_the_18_plus_level(client, query):
    served = client.get('/api/tod/prompts' + query).get_json()['prompts']
    assert served == [p for p in BANK if p['level'] != 'adult']


def test_an_unknown_level_is_refused(client):
    assert client.get('/api/tod/prompts?level=hard').status_code == 400


def test_an_old_rating_still_counts_for_its_prompt(client):
    for n in range(tod_db.HIDE_MIN):
        tod_db.rate(f'user{n}', 'ice-t-01', 1)
    served = {p['id'] for p in client.get('/api/tod/prompts?level=ice').get_json()['prompts']}
    assert 'ice-t-01' not in served and 'ice-t-21' in served
