"""Five-point MBTI test: the bank, the scoring, the routes, old rows, migration.

In-memory / temporary SQLite only; the application database is never opened.
"""
import ast
import json
import os
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import pytest
from flask import Blueprint, Flask, jsonify, request, session
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

from Backend.Controller import mbti_db
from Backend.Service.mbti import questions as bank
from Backend.Service.mbti.types import IDENTITIES, TYPES

ROOT = Path(__file__).parent.parent
PER_SCALE = {'short': 5, 'full': 12}
POLES = {scale: (first, second) for scale, first, second in bank.SCALES}


def _lift(filename, names, scope):
    """exec() the named top-level functions of a controller into `scope`."""
    tree = ast.parse((ROOT / 'Backend/Controller' / filename).read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), scope)


def answers_for(mode, target):
    """Answers that push every scale fully to the poles in `target`."""
    return [5 if q['pole'] == target[q['scale']] else 1 for q in bank._bank(mode)]


# ── The bank ──────────────────────────────────────────────────────────

@pytest.mark.parametrize('mode', bank.MODES)
def test_bank_integrity(mode):
    rows = bank._bank(mode)
    assert Counter(q['scale'] for q in rows) == {s: PER_SCALE[mode] for s in POLES}
    for field in ('key', 'statement', 'statement_en'):
        values = [q[field] for q in rows]
        assert all(v.strip() for v in values)
        assert len(set(values)) == len(values), f'duplicate {field}'
    for q in rows:
        assert q['pole'] in POLES[q['scale']]
        assert q['facet']
        assert any('\u4e00' <= c <= '\u9fff' for c in q['statement'])
        assert q['statement_en'].isascii()


@pytest.mark.parametrize('mode', bank.MODES)
def test_each_scale_is_balanced_between_its_poles(mode):
    counts = Counter((q['scale'], q['pole']) for q in bank._bank(mode))
    for scale, (first, second) in POLES.items():
        assert abs(counts[scale, first] - counts[scale, second]) <= PER_SCALE[mode] % 2


def test_short_form_is_part_of_the_full_form():
    full = {q['key']: q for q in bank._bank('full')}
    assert all(full[q['key']] == q for q in bank._bank('short'))


def test_public_bank_does_not_reveal_the_scoring_key():
    for q in bank.get_bank('full'):
        assert set(q) == {'id', 'key', 'statement', 'statement_en'}


# ── Scoring ───────────────────────────────────────────────────────────

@pytest.mark.parametrize('mode', bank.MODES)
def test_all_neutral_is_a_tie_and_falls_to_the_first_poles(mode):
    r = bank.score(mode, [3] * len(bank._bank(mode)))
    assert (r['type'], r['identity']) == ('ESTJ', 'A')
    assert set(r['counts'].values()) == {50}
    assert r['identity_counts'] == {'A': 50, 'T': 50}


@pytest.mark.parametrize('value', [1, 5])
def test_same_answer_everywhere_cancels_out_in_the_balanced_full_form(value):
    r = bank.score('full', [value] * 60)
    assert (r['type'], r['identity']) == ('ESTJ', 'A')
    assert set(r['counts'].values()) == {50}


def test_same_answer_everywhere_in_the_short_form():
    # Five items cannot split evenly, so the 3-item side wins by 60 / 40.
    assert bank.score('short', [5] * 25)['counts'] == {
        'E': 60, 'I': 40, 'S': 60, 'N': 40, 'T': 40, 'F': 60, 'J': 40, 'P': 60}
    assert bank.score('short', [1] * 25)['counts'] == {
        'E': 40, 'I': 60, 'S': 40, 'N': 60, 'T': 60, 'F': 40, 'J': 60, 'P': 40}


@pytest.mark.parametrize('mode', bank.MODES)
@pytest.mark.parametrize('flipped', list(POLES))
def test_each_letter_flips_on_its_own(mode, flipped):
    target = {s: (second if s == flipped else first) for s, (first, second) in POLES.items()}
    r = bank.score(mode, answers_for(mode, target))
    assert r['type'] == ''.join(target[s] for s in ('EI', 'SN', 'TF', 'JP'))
    assert r['identity'] == target['AT']
    pct = {**{s: r['counts'] for s in ('EI', 'SN', 'TF', 'JP')}, 'AT': r['identity_counts']}
    for scale, pole in target.items():
        other = next(p for p in POLES[scale] if p != pole)
        assert (pct[scale][pole], pct[scale][other]) == (100, 0)


def test_one_step_moves_a_tie_and_reverse_items_count_the_other_way():
    rows = bank._bank('full')
    for i, q in enumerate(rows):
        first, second = POLES[q['scale']]
        answers = [3] * 60
        answers[i] = 4
        r = bank.score('full', answers)
        pct = r['identity_counts'] if q['scale'] == 'AT' else r['counts']
        assert pct[q['pole']] == 52                       # 25 / 48 points
        assert pct[first] + pct[second] == 100
        letter = r['identity'] if q['scale'] == 'AT' else r['type']['EI SN TF JP'.split().index(q['scale'])]
        assert letter == q['pole']


@pytest.mark.parametrize('mode', bank.MODES)
def test_rounding_never_contradicts_the_letter(mode):
    n = PER_SCALE[mode]
    ei = [i for i, q in enumerate(bank._bank(mode)) if q['scale'] == 'EI']
    for steps in range(4 * n + 1):
        answers = [3] * len(bank._bank(mode))
        left = steps
        for i in ei:
            step = min(4, left); left -= step
            answers[i] = 1 + step if bank._bank(mode)[i]['pole'] == 'E' else 5 - step
        r = bank.score(mode, answers)
        assert (r['type'][0] == 'E') == (r['counts']['E'] >= 50)


@pytest.mark.parametrize('points,percent', [(6, 13), (18, 38), (23, 48), (24, 50), (30, 63), (42, 88)])
def test_half_percent_rounds_up_and_the_pair_adds_to_100(points, percent):
    # 48 points a scale: 6 points = 12.5. The short form has 20, so no halves.
    rows = bank._bank('full')
    answers, left = [3] * len(rows), points
    for i, q in enumerate(rows):
        if q['scale'] == 'AT':
            step = min(4, left); left -= step
            answers[i] = 1 + step if q['pole'] == 'A' else 5 - step
    r = bank.score('full', answers)
    assert r['identity_counts'] == {'A': percent, 'T': 100 - percent}
    assert r['identity'] == ('A' if points >= 24 else 'T')


@pytest.mark.parametrize('bad', [0, 6, -1, 2.0, '3', None, True, [3]])
def test_score_rejects_anything_but_integers_one_to_five(bad):
    with pytest.raises(ValueError):
        bank.score('short', [3] * 24 + [bad])


# ── Routes ────────────────────────────────────────────────────────────

@pytest.fixture
def api(monkeypatch):
    engine = create_engine('sqlite:///:memory:')
    monkeypatch.setattr(mbti_db, 'engine', engine)
    monkeypatch.setattr(mbti_db, 'Session', sessionmaker(bind=engine))
    mbti_db.init_mbti_db()
    users = {n: {'username': n} for n in ('ana', 'ben', 'cat')}
    scope = dict(__name__='Backend.Controller.mbti_test_routes', wraps=wraps, session=session,
                 request=request, jsonify=jsonify, mbti_db=mbti_db,
                 user_manager=SimpleNamespace(validate_session=users.get),
                 market_db=SimpleNamespace(are_friends=lambda a, b: {a, b} == {'ana', 'ben'}),
                 BANK_VERSION=bank.BANK_VERSION, MODES=bank.MODES, get_bank=bank.get_bank,
                 score=bank.score, TYPES=TYPES, IDENTITIES=IDENTITIES,
                 VALID_VIS={'private', 'friends', 'public'},
                 mbti_bp=Blueprint('mbti_test', __name__, url_prefix='/api/mbti'))
    _lift('auth_controller.py', ['login_required', 'login_optional'], scope)
    _lift('mbti_controller.py', ['_bad', '_err', '_cards', 'questions', 'types_card', 'submit',
                                 'me', 'by_user', 'visibility', 'wipe'], scope)
    app = Flask(__name__)
    app.secret_key = 'test-only'
    app.register_blueprint(scope['mbti_bp'])
    client = app.test_client()

    def as_user(name):
        with client.session_transaction() as state:
            state.clear()
            if name:
                state['session_token'] = name
        return client
    yield as_user
    engine.dispose()


def body(mode='short', **over):
    return {'mode': mode, 'bank': bank.BANK_VERSION, 'answers': [3] * len(bank._bank(mode)), **over}


INFP_T = {'EI': 'I', 'SN': 'N', 'TF': 'F', 'JP': 'P', 'AT': 'T'}


@pytest.mark.parametrize('mode', bank.MODES)
def test_submit_stores_and_returns_the_suffix(api, mode):
    c = api('ana')
    got = c.get(f'/api/mbti/questions?mode={mode}').get_json()
    assert got['bank'] == bank.BANK_VERSION and len(got['questions']) == PER_SCALE[mode] * 5
    d = c.post('/api/mbti/submit', json=body(mode, answers=answers_for(mode, INFP_T))).get_json()
    assert d['ok']
    r = d['result']
    assert (r['type'], r['identity'], r['label'], r['scoring']) == ('INFP', 'T', 'INFP-T', 'likert-v1')
    assert r['counts'] == {'E': 0, 'I': 100, 'S': 0, 'N': 100, 'T': 0, 'F': 100, 'J': 0, 'P': 100}
    assert r['identity_counts'] == {'A': 0, 'T': 100}
    assert d['type_card'] == TYPES['INFP'] and d['identity_card'] == IDENTITIES['T']
    me = c.get('/api/mbti/me').get_json()
    assert me['result'] == r and me['identity_card'] == IDENTITIES['T']


@pytest.mark.parametrize('payload,code', [
    # What a page loaded before this release sends. The old full form also had
    # 60 questions, and an all-B run is all ones, valid on the new scale.
    ({'mode': 'short', 'answers': [0, 1] * 10}, 'MBTI_QUESTIONS_CHANGED'),
    ({'mode': 'full', 'answers': [0, 1] * 30}, 'MBTI_QUESTIONS_CHANGED'),
    ({'mode': 'full', 'answers': [1] * 60}, 'MBTI_QUESTIONS_CHANGED'),
    (body(bank='likert-v0'), 'MBTI_QUESTIONS_CHANGED'),
    (body(answers=[0, 1] * 10), 'MBTI_ANSWERS_INVALID'),
    (body(answers=[3] * 24), 'MBTI_ANSWERS_INVALID'),
    (body(answers=[3] * 26), 'MBTI_ANSWERS_INVALID'),
    (body(answers=[3] * 24 + [0]), 'MBTI_ANSWERS_INVALID'),
    (body(answers=[3] * 24 + [6]), 'MBTI_ANSWERS_INVALID'),
    (body(answers=[3] * 24 + ['3']), 'MBTI_ANSWERS_INVALID'),
    (body(answers=[3] * 24 + [True]), 'MBTI_ANSWERS_INVALID'),
    (body(answers=[3] * 24 + [2.5]), 'MBTI_ANSWERS_INVALID'),
    (body(answers=[3] * 24 + [None]), 'MBTI_ANSWERS_INVALID'),
    (body(answers='3' * 25), 'MBTI_ANSWERS_INVALID'),
    (body(answers=None), 'MBTI_ANSWERS_INVALID'),
    ({**body(), 'mode': 'long'}, 'MBTI_ANSWERS_INVALID'),
    ({**body(), 'mode': ['short']}, 'MBTI_ANSWERS_INVALID'),
    ([3] * 25, 'MBTI_ANSWERS_INVALID'),
])
def test_bad_payloads_are_refused_and_nothing_is_stored(api, payload, code):
    c = api('ana')
    res = c.post('/api/mbti/submit', json=payload)
    assert res.status_code == 400
    assert res.get_json()['code'] == code
    assert c.get('/api/mbti/me').get_json()['history'] == []


def test_submit_needs_login(api):
    assert api(None).post('/api/mbti/submit', json=body()).status_code == 401


def add_legacy(name, visibility='friends'):
    votes = {'E': 2, 'I': 3, 'S': 1, 'N': 4, 'T': 2, 'F': 3, 'J': 1, 'P': 4}
    return mbti_db.record(name, 'INFP', votes, 'short', visibility=visibility), votes


def test_legacy_row_has_no_suffix_and_survives_a_new_test(api):
    old, votes = add_legacy('ana')
    c = api('ana')
    me = c.get('/api/mbti/me').get_json()
    assert me['identity_card'] is None and me['type_card'] == TYPES['INFP']
    row = me['result']
    assert (row['type'], row['label']) == ('INFP', 'INFP')
    assert row['identity'] is row['identity_counts'] is row['scoring'] is None
    assert row['counts'] == votes

    c.post('/api/mbti/submit', json=body())
    history = c.get('/api/mbti/me').get_json()['history']
    assert [r['label'] for r in history] == ['ESTJ-A', 'INFP']
    assert history[1] == old


@pytest.mark.parametrize('visibility,seen_by', [
    ('public', {'ana', 'ben', 'cat', None}), ('friends', {'ana', 'ben'}), ('private', {'ana'})])
def test_visibility_rules_are_unchanged(api, visibility, seen_by):
    api('ana').post('/api/mbti/submit', json=body(answers=answers_for('short', INFP_T)))
    assert api('ana').patch('/api/mbti/me/visibility', json={'visibility': visibility}).get_json()['ok']
    for viewer in ('ana', 'ben', 'cat', None):
        d = api(viewer).get('/api/mbti/user/ana').get_json()
        if viewer in seen_by:
            assert d['result']['label'] == 'INFP-T' and d['identity_card'] == IDENTITIES['T']
        else:
            assert d == {'ok': True, 'result': None, 'type_card': None, 'identity_card': None}


@pytest.mark.parametrize('visibility', ['public', 'friends', 'private'])
def test_retake_keeps_the_visibility_of_the_result_before_it(api, visibility):
    add_legacy('ana', visibility)
    add_legacy('ben', 'public')           # someone else's setting is not used
    r = api('ana').post('/api/mbti/submit', json=body()).get_json()['result']
    assert (r['label'], r['visibility']) == ('ESTJ-A', visibility)
    # The board badge reads the row as a visitor would.
    seen = mbti_db.latest_visible('ana', viewer=None, is_friend=False)
    assert (seen and seen['label']) == ('ESTJ-A' if visibility == 'public' else None)


def test_retake_follows_the_newest_row_and_a_first_result_is_for_friends(api):
    c = api('ana')
    assert c.post('/api/mbti/submit', json=body()).get_json()['result']['visibility'] == 'friends'
    for visibility in ('public', 'private'):
        c.patch('/api/mbti/me/visibility', json={'visibility': visibility})
        assert c.post('/api/mbti/submit', json=body()).get_json()['result']['visibility'] == visibility
    assert [r['visibility'] for r in mbti_db.history('ana')] == ['private', 'private', 'public']


@pytest.mark.parametrize('identity,scoring', [('A', None), (None, 'likert-v1'), ('X', 'likert-v1'), ('', 'likert-v1')])
def test_identity_and_scoring_are_stored_together_or_not_at_all(api, identity, scoring):
    with pytest.raises(ValueError):
        mbti_db.record('ana', 'INFP', {'E': 40, 'I': 60}, 'short', identity=identity, scoring=scoring)
    assert mbti_db.history('ana') == []


# ── Migration ─────────────────────────────────────────────────────────

OLD_SCHEMA = '''CREATE TABLE mbti_results (
    id VARCHAR(36) NOT NULL, username VARCHAR(100) NOT NULL, type VARCHAR(4) NOT NULL,
    counts_json TEXT NOT NULL, mode VARCHAR(10) NOT NULL, visibility VARCHAR(10) NOT NULL,
    taken_at DATETIME NOT NULL, PRIMARY KEY (id))'''


OLD_ROWS = [
    ('r1', 'ana', 'INFP', '{"E": 2, "I": 3, "S": 1, "N": 4, "T": 2, "F": 3, "J": 1, "P": 4}',
     'short', 'public', '2026-10-20 12:00:00.000000'),
    ('r2', 'ana', 'ESTJ', '{"E": 15, "I": 0}', 'full', 'private', '2026-11-20 12:00:00.000000'),
    ('r3', 'ben', 'ENTP', '{"E": 5, "I": 0}', 'short', 'friends', '2026-11-21 12:00:00.000000'),
    ('r4', 'cat', 'ISFJ', '{"E": 1, "I": 4}', 'short', 'public', '2026-11-22 12:00:00.000000'),
    ('r5', 'dan', 'ISTP', '{"E": 0, "I": 15}', 'full', 'private', '2026-11-23 12:00:00.000000'),
]


def make_old_db(path):
    """A database as the two-choice release left it, WAL like the live one."""
    db = sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute(OLD_SCHEMA)
    db.execute('CREATE INDEX ix_mbti_results_username ON mbti_results (username)')
    db.execute('CREATE INDEX ix_mbti_results_taken_at ON mbti_results (taken_at)')
    db.execute('CREATE INDEX idx_mbti_user_taken ON mbti_results (username, taken_at)')
    db.executemany('INSERT INTO mbti_results VALUES (?,?,?,?,?,?,?)', OLD_ROWS)
    db.commit(); db.close()


def test_migration_adds_two_nullable_columns_and_keeps_old_rows(tmp_path, monkeypatch):
    rows = OLD_ROWS
    make_old_db(tmp_path / 'old.db')
    engine = create_engine(f'sqlite:///{tmp_path / "old.db"}')

    def snapshot():
        with engine.connect() as c:
            return (c.exec_driver_sql('SELECT sql FROM sqlite_master ORDER BY name').fetchall(),
                    c.exec_driver_sql('SELECT * FROM mbti_results ORDER BY id').fetchall())

    monkeypatch.setattr(mbti_db, 'engine', engine)
    monkeypatch.setattr(mbti_db, 'Session', sessionmaker(bind=engine))
    mbti_db.init_mbti_db()
    once = snapshot()
    mbti_db.init_mbti_db()
    assert snapshot() == once
    assert [tuple(r) for r in once[1]] == [r + (None, None) for r in rows]
    with engine.connect() as c:
        cols = {r[1]: (r[2], r[3], r[4]) for r in c.exec_driver_sql('PRAGMA table_info(mbti_results)')}
    assert cols['identity'] == ('VARCHAR(1)', 0, None) and cols['scoring'] == ('VARCHAR(20)', 0, None)

    history = mbti_db.history('ana')
    assert [(h['id'], h['label'], h['identity'], h['scoring']) for h in history] == [
        ('r2', 'ESTJ', None, None), ('r1', 'INFP', None, None)]
    assert history[1]['counts'] == json.loads(rows[0][3])
    # What a visitor / a friend sees of each person is what they saw before.
    seen = {name: [bool(mbti_db.latest_visible(name, 'eve', friend)) for friend in (False, True)]
            for name in ('ana', 'ben', 'cat', 'dan')}
    assert seen == {'ana': [False, False], 'ben': [False, True], 'cat': [True, True], 'dan': [False, False]}
    mbti_db.record('ana', 'INFP', {'E': 40, 'I': 60}, 'short', identity='T',
                   identity_counts={'A': 20, 'T': 80}, scoring=bank.BANK_VERSION)
    assert mbti_db.latest('ana')['label'] == 'INFP-T'
    engine.dispose()


def test_a_normal_start_only_reads_the_schema(tmp_path, monkeypatch):
    make_old_db(tmp_path / 'old.db')
    engine = create_engine(f'sqlite:///{tmp_path / "old.db"}')
    monkeypatch.setattr(mbti_db, 'engine', engine)
    sent = []
    event.listen(engine, 'before_cursor_execute', lambda conn, cur, sql, *rest: sent.append(sql.strip()))
    mbti_db.init_mbti_db()
    assert [s for s in sent if s.startswith(('BEGIN', 'ALTER'))] == [
        'BEGIN IMMEDIATE', 'ALTER TABLE mbti_results ADD COLUMN identity VARCHAR(1)',
        'ALTER TABLE mbti_results ADD COLUMN scoring VARCHAR(20)']
    sent.clear()
    mbti_db.init_mbti_db()
    assert sent and all(s.startswith(('PRAGMA', 'SELECT')) for s in sent), sent
    engine.dispose()


def test_a_real_migration_failure_is_raised(tmp_path, monkeypatch):
    make_old_db(tmp_path / 'old.db')
    engine = create_engine(f'sqlite:///{tmp_path / "old.db"}', connect_args={'timeout': 0.1})
    monkeypatch.setattr(mbti_db, 'engine', engine)
    holder = sqlite3.connect(tmp_path / 'old.db')
    holder.execute('BEGIN IMMEDIATE')
    with pytest.raises(Exception, match='locked'):
        mbti_db.init_mbti_db()
    holder.rollback(); holder.close()
    mbti_db.init_mbti_db()
    engine.dispose()


# One gunicorn worker: the real module with its own engine, started in a folder
# whose _data/market.db is an old one. All workers wait for the same "go" file.
WORKER = '''
import os, time
from Backend.Controller import mbti_db
open(f"ready-{os.getpid()}", "w").close()
while not os.path.exists("go"):
    time.sleep(0.0005)
mbti_db.init_mbti_db()
'''


@pytest.mark.parametrize('run', range(3))
def test_workers_starting_together_add_the_columns_once(tmp_path, run):
    (tmp_path / '_data').mkdir()
    make_old_db(tmp_path / '_data/market.db')
    env = {**os.environ, 'PYTHONPATH': str(ROOT), 'PYTHONDONTWRITEBYTECODE': '1'}
    log = open(tmp_path / 'errors.txt', 'w')     # a file: nobody reads a pipe while waiting
    procs = [subprocess.Popen([sys.executable, '-c', WORKER], cwd=tmp_path, env=env, stderr=log)
             for _ in range(6)]
    try:
        deadline = time.monotonic() + 60
        while len(list(tmp_path.glob('ready-*'))) < len(procs) and time.monotonic() < deadline:
            time.sleep(0.005)
        (tmp_path / 'go').touch()
        codes = [p.wait(timeout=60) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        log.close()
    assert codes == [0] * len(procs), (tmp_path / 'errors.txt').read_text(encoding='utf-8', errors='replace')
    db = sqlite3.connect(tmp_path / '_data/market.db')
    columns = [r[1] for r in db.execute('PRAGMA table_info(mbti_results)')]
    assert len(columns) == 9 and columns[-2:] == ['identity', 'scoring']
    assert db.execute('SELECT * FROM mbti_results ORDER BY id').fetchall() == [r + (None, None) for r in OLD_ROWS]
    db.close()


def test_browser_check_fixture_matches_the_bank():
    path = Path(__file__).parent.parent / 'frontend/tests/fixtures/mbti-short.json'
    fixture = json.loads(path.read_text(encoding='utf-8'))
    assert fixture['bank'] == bank.BANK_VERSION
    assert fixture['questions'] == bank.get_bank('short')
    assert fixture['identities'] == IDENTITIES
    assert all(TYPES[k] == v for k, v in fixture['types'].items())
