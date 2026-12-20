"""Announcement API: Horizon-only curation and per-user, server-time read state.

Run: /opt/homebrew/bin/python3.11 -m pytest tests/test_announcements.py -q
Both database modules use the same temporary SQLite database; sockets are captured.
"""

import os
import sys
from datetime import datetime, timedelta, timezone

import pytest
from flask import Flask
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Backend.Controller import announcement_db, market_db, socketio_instance


PUBLIC = '/api/announcements'
ADMIN = '/api/admin/announcements'
USERS = {
    f'tok-{name}': {'username': name, 'role': role}
    for name, role in [('horizon', 'horizon'), ('admin', 'admin'),
                       ('a', 'user'), ('b', 'user')]
}


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/announcements.db',
                           connect_args={'check_same_thread': False})
    for module in (announcement_db, market_db):
        monkeypatch.setattr(module, 'engine', engine)
        monkeypatch.setattr(module, 'Session', sessionmaker(bind=engine))
    market_db.Base.metadata.create_all(engine)
    announcement_db.init_announcement_db()
    with market_db.Session() as db:
        db.add_all([market_db.User(username=u['username'], password='test', role=u['role'])
                    for u in USERS.values()])
        db.commit()
    # Import auth only after the shared temporary database exists: its user
    # manager bootstraps default users during the first import.
    from Backend.Controller import announcement_controller, auth_controller

    monkeypatch.setattr(auth_controller.user_manager, 'validate_session', USERS.get)
    emitted = []
    monkeypatch.setattr(socketio_instance.socketio, 'emit',
                        lambda event, data, **kwargs: emitted.append((event, data, kwargs)))
    clock = [datetime(2026, 12, 20, 12)]
    for module in (announcement_db, market_db):
        monkeypatch.setattr(module, '_utcnow', lambda: clock[0])
    app = Flask(__name__)
    app.config.update(TESTING=True, SECRET_KEY='test')
    app.register_blueprint(announcement_controller.announcements_bp)
    app.register_blueprint(announcement_controller.admin_announcements_bp)

    def client(username='horizon'):
        c = app.test_client()
        with c.session_transaction() as session:
            if username is not None:
                session['session_token'] = f'tok-{username}'
        return c

    yield client, emitted, clock
    engine.dispose()


def create(client, **fields):
    data = {'title_zh': '网站公告', 'body_zh': '第一行\n第二行'}
    data.update(fields)
    response = client.post(ADMIN, json=data)
    assert response.status_code == 201, response.get_json()
    assert response.get_json()['ok'] is True
    return response.get_json()['announcement']


def snapshot(client):
    response = client.get(PUBLIC)
    assert response.status_code == 200, response.get_json()
    data = response.get_json()
    assert data['ok'] is True
    return data


def utc(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def assert_error(response, status, code=None):
    assert response.status_code == status, response.get_json()
    data = response.get_json()
    assert data['ok'] is False
    assert isinstance(data['error'], str) and data['error']
    assert isinstance(data['code'], str) and data['code']
    if code:
        assert data['code'] == code


@pytest.mark.parametrize('username', ['admin', 'a', 'b', None])
def test_every_admin_endpoint_requires_horizon(ctx, username):
    client, emitted, _ = ctx
    item = create(client())
    emitted.clear()
    c = client(username)
    for method, path, body in [
        ('get', ADMIN, None),
        ('post', ADMIN, {'title_en': 'Denied', 'body_en': 'Denied'}),
        ('put', f"{ADMIN}/{item['id']}", {'title_zh': 'Denied'}),
        ('post', f"{ADMIN}/{item['id']}/archive", None),
        ('delete', f"{ADMIN}/{item['id']}", None),
    ]:
        response = getattr(c, method)(path, json=body) if body is not None else getattr(c, method)(path)
        assert_error(response, 401 if username is None else 403,
                     'LOGIN_REQUIRED' if username is None else 'HORIZON_REQUIRED')
    rows = client().get(ADMIN).get_json()['announcements']
    assert len(rows) == 1 and rows[0]['title_zh'] == item['title_zh']
    assert rows[0]['status'] == 'active'
    assert emitted == []


@pytest.mark.parametrize('fields,code', [
    ({'title_zh': ''}, 'TITLE_REQUIRED'),
    ({'title_zh': ' \t\n'}, 'TITLE_REQUIRED'),
    ({'title_zh': None}, 'TITLE_REQUIRED'),
    ({'title_zh': 12}, 'TITLE_REQUIRED'),
    ({'title_zh': True}, 'TITLE_REQUIRED'),
    ({'title_zh': []}, 'TITLE_REQUIRED'),
    ({'title_zh': {}}, 'TITLE_REQUIRED'),
    ({'title_zh': 'x' * 121}, 'TITLE_TOO_LONG'),
    ({'title_en': 'x' * 121}, 'TITLE_TOO_LONG'),
    ({'body_zh': ''}, 'BODY_REQUIRED'),
    ({'body_zh': ' \t\n'}, 'BODY_REQUIRED'),
    ({'body_zh': None}, 'BODY_REQUIRED'),
    ({'body_zh': 12}, 'BODY_REQUIRED'),
    ({'body_zh': False}, 'BODY_REQUIRED'),
    ({'body_zh': []}, 'BODY_REQUIRED'),
    ({'body_zh': {}}, 'BODY_REQUIRED'),
    ({'body_zh': 'x' * 1001}, 'BODY_TOO_LONG'),
    ({'body_en': 'x' * 1001}, 'BODY_TOO_LONG'),
    ({'tone': 'success'}, 'TONE_INVALID'),
    ({'tone': None}, 'TONE_INVALID'),
    ({'tone': 1}, 'TONE_INVALID'),
    ({'tone': []}, 'TONE_INVALID'),
])
@pytest.mark.parametrize('method', ['post', 'put'])
def test_mutation_validation_codes_and_types(ctx, fields, code, method):
    client, emitted, _ = ctx
    c = client()
    item = create(c) if method == 'put' else None
    emitted.clear()
    path = f"{ADMIN}/{item['id']}" if item else ADMIN
    data = fields if item else {'title_zh': '公告', 'body_zh': '内容', **fields}
    assert_error(getattr(c, method)(path, json=data), 400, code)
    rows = c.get(ADMIN).get_json()['announcements']
    assert len(rows) == (1 if item else 0)
    if item:
        assert rows[0]['title_zh'] == item['title_zh']
        assert rows[0]['body_zh'] == item['body_zh']
        assert rows[0]['updated_at'] == item['updated_at']
    assert emitted == []


@pytest.mark.parametrize('method', ['post', 'put'])
@pytest.mark.parametrize('raw', ['null', '[]', '[1]', '"text"', '123', 'true', '{bad', ''])
def test_mutations_reject_non_object_json_without_writes(ctx, method, raw):
    client, emitted, _ = ctx
    c = client()
    item = create(c)
    emitted.clear()
    path = ADMIN if method == 'post' else f"{ADMIN}/{item['id']}"
    response = getattr(c, method)(path, data=raw, content_type='application/json')
    assert_error(response, 400)
    rows = c.get(ADMIN).get_json()['announcements']
    assert len(rows) == 1 and rows[0]['body_zh'] == item['body_zh']
    assert emitted == []


@pytest.mark.parametrize('link', [
    '//evil.test/path', 'http://evil.test', 'https://evil.test', 'javascript:alert(1)',
    'market', '\\evil.test', '/\\evil.test', '/path\\elsewhere',
    '/market\n//evil.test', '/market\r', '/market\t', '/market\x00', '/market\x1f',
    '/market\x7f', '/%2fevil.test', '/%5cevil.test', '/market%0a',
    '/market%0d', '/market%00', '/' + 'x' * 200, 5, True, [], {},
])
@pytest.mark.parametrize('method', ['post', 'put'])
def test_links_reject_external_paths_backslashes_controls_and_non_strings(ctx, link, method):
    client, emitted, _ = ctx
    c = client()
    item = create(c, link='/market') if method == 'put' else None
    emitted.clear()
    path = f"{ADMIN}/{item['id']}" if item else ADMIN
    data = {'link': link} if item else {'title_en': 'Notice', 'body_en': 'Text', 'link': link}
    assert_error(getattr(c, method)(path, json=data), 400, 'LINK_INVALID')
    rows = c.get(ADMIN).get_json()['announcements']
    assert len(rows) == (1 if item else 0)
    if item:
        assert rows[0]['link'] == '/market'
    assert emitted == []


@pytest.mark.parametrize('link', ['/market?cat=books', '/places/example#details', '/', None, ''])
def test_links_accept_same_origin_and_empty_values(ctx, link):
    client, _, _ = ctx
    item = create(client(), link=link)
    assert item['link'] == (link or None)


@pytest.mark.parametrize('duration', [0, -1, 721, 1.5, True, False, '12', [], {}])
@pytest.mark.parametrize('method', ['post', 'put'])
def test_duration_rejects_out_of_bounds_and_invalid_types(ctx, duration, method):
    client, emitted, _ = ctx
    c = client()
    item = create(c) if method == 'put' else None
    emitted.clear()
    path = f"{ADMIN}/{item['id']}" if item else ADMIN
    data = {'duration_hours': duration}
    if not item:
        data.update(title_en='Notice', body_en='Text')
    assert_error(getattr(c, method)(path, json=data), 400, 'DURATION_INVALID')
    assert emitted == []


@pytest.mark.parametrize('duration', [1, 720, None, ''])
def test_duration_min_max_and_unlimited(ctx, duration):
    client, _, clock = ctx
    item = create(client(), duration_hours=duration)
    if duration in (None, ''):
        assert item['ends_at'] is None
    else:
        assert utc(item['ends_at']) == clock[0] + timedelta(hours=duration)


def test_exact_text_limits_valid_tones_and_plain_text_preserved(ctx):
    client, _, _ = ctx
    for tone in ('info', 'warning'):
        item = create(client(), title_zh='中' * 120, body_zh='文' * 1000, tone=tone)
        assert item['title_zh'] == '中' * 120
        assert item['body_zh'] == '文' * 1000 and item['tone'] == tone
    item = create(client(), body_zh='<b>plain text</b>\nsecond line')
    public = {r['id']: r for r in snapshot(client(None))['announcements']}
    assert public[item['id']]['body_zh'] == '<b>plain text</b>\nsecond line'


@pytest.mark.parametrize('lang,other', [('zh', 'en'), ('en', 'zh')])
def test_single_language_leaves_fallback_fields_empty(ctx, lang, other):
    client, _, _ = ctx
    data = {f'title_{lang}': 'Title', f'body_{lang}': 'Body'}
    response = client().post(ADMIN, json=data)
    assert response.status_code == 201, response.get_json()
    item = snapshot(client(None))['announcements'][0]
    assert item[f'title_{lang}'] == 'Title' and item[f'body_{lang}'] == 'Body'
    assert item[f'title_{other}'] == '' and item[f'body_{other}'] == ''


def test_scheduled_expired_archived_filtered_without_mutating_rows(ctx):
    client, _, clock = ctx
    c = client()
    live = create(c)
    scheduled = create(c, starts_at=(clock[0] + timedelta(hours=1)).isoformat() + 'Z')
    expired = create(c, duration_hours=1)
    archived = create(c)
    assert c.post(f"{ADMIN}/{archived['id']}/archive").status_code == 200
    clock[0] += timedelta(hours=1)
    # The future start is now eligible, and ends_at == now is already expired.
    with announcement_db.Session() as db:
        before = {r.id: (r.updated_at, r.status) for r in db.query(announcement_db.Announcement)}
    for viewer in (client(None), client('a')):
        rows = snapshot(viewer)['announcements']
        assert {r['id'] for r in rows} == {live['id'], scheduled['id']}
    rows = c.get(ADMIN).get_json()['announcements']
    visibility = {r['id']: r['visible'] for r in rows}
    assert visibility == {live['id']: True, scheduled['id']: True,
                          expired['id']: False, archived['id']: False}
    assert [r['status'] for r in rows][-1] == 'archived'
    with announcement_db.Session() as db:
        after = {r.id: (r.updated_at, r.status) for r in db.query(announcement_db.Announcement)}
    assert after == before
    clock[0] -= timedelta(seconds=1)
    assert scheduled['id'] not in {r['id'] for r in snapshot(client(None))['announcements']}


def test_first_contact_new_edit_seen_and_other_user_are_isolated(ctx):
    client, emitted, clock = ctx
    h, a, other_device, b = client(), client('a'), client('a'), client('b')
    old = create(h)
    first = snapshot(a)
    assert first['unread_count'] == 0 and first['announcements'][0]['unread'] is False
    assert utc(first['seen_at']) == clock[0]
    assert market_db.get_seen_mark('a', 'announcements') == clock[0]
    assert market_db.get_seen_mark('a', 'market') is None
    snapshot(b)
    assert snapshot(other_device)['seen_at'] == first['seen_at']
    clock[0] += timedelta(seconds=1)
    fresh = create(h)
    for viewer in (a, other_device, b):
        data = snapshot(viewer)
        assert data['unread_count'] == 1
        assert {r['id']: r['unread'] for r in data['announcements']} == {
            old['id']: False, fresh['id']: True,
        }
    clock[0] += timedelta(seconds=1)
    # Editing an already-read notice must not re-notify its readers.
    edited = h.put(f"{ADMIN}/{old['id']}", json={'title_zh': '编辑后的标题'})
    assert edited.status_code == 200, edited.get_json()
    assert utc(edited.get_json()['announcement']['updated_at']) == clock[0]
    assert snapshot(a)['unread_count'] == 1
    assert utc(snapshot(a)['seen_at']) == utc(first['seen_at'])
    emitted.clear()
    response = a.post(f'{PUBLIC}/seen', json={'seen_at': '2999-01-01', 'username': 'b'})
    assert response.status_code == 200
    assert response.get_json()['ok'] is True
    seen_at = response.get_json()['seen_at']
    assert utc(seen_at) == clock[0]
    assert emitted == [('announcements_seen', {'seen_at': seen_at}, {'room': 'user_a'})]
    assert snapshot(other_device)['unread_count'] == 0
    assert all(not r['unread'] for r in snapshot(a)['announcements'])
    assert snapshot(b)['unread_count'] == 1
    clock[0] += timedelta(seconds=1)
    assert h.put(f"{ADMIN}/{fresh['id']}", json={'body_zh': '新的内容'}).status_code == 200
    assert snapshot(a)['unread_count'] == 0
    assert snapshot(b)['unread_count'] == 1


def test_guest_can_read_but_cannot_create_seen_state(ctx):
    client, emitted, _ = ctx
    item = create(client())
    emitted.clear()
    guest = client(None)
    data = snapshot(guest)
    assert data['seen_at'] is None and data['unread_count'] == 0
    assert data['announcements'][0]['id'] == item['id']
    assert data['announcements'][0]['unread'] is False
    assert_error(guest.post(f'{PUBLIC}/seen'), 401, 'LOGIN_REQUIRED')
    with market_db.Session() as db:
        assert db.query(market_db.UserSeenMark).count() == 0
    assert emitted == []


def test_create_archive_delete_broadcast_only_id_and_edit_emits_nothing(ctx):
    client, emitted, clock = ctx
    c = client()
    item = create(c)
    assert emitted == [('announcement_new', {'id': item['id']}, {})]
    emitted.clear()
    clock[0] += timedelta(seconds=1)
    response = c.put(f"{ADMIN}/{item['id']}", json={'tone': 'warning'})
    assert response.status_code == 200, response.get_json()
    updated = response.get_json()['announcement']
    assert updated['title_zh'] == item['title_zh'] and updated['tone'] == 'warning'
    assert updated['created_at'] == item['created_at']
    assert utc(updated['updated_at']) > utc(item['updated_at'])
    assert emitted == []
    assert c.post(f"{ADMIN}/{item['id']}/archive").status_code == 200
    assert emitted == [('announcement_archived', {'id': item['id']}, {})]
    assert snapshot(client(None))['announcements'] == []
    emitted.clear()
    assert c.delete(f"{ADMIN}/{item['id']}").status_code == 200
    assert emitted == [('announcement_archived', {'id': item['id']}, {})]
    with announcement_db.Session() as db:
        assert db.get(announcement_db.Announcement, item['id']) is None


@pytest.mark.parametrize('method,suffix', [('put', ''), ('post', '/archive'), ('delete', '')])
def test_unknown_announcement_returns_not_found_without_broadcast(ctx, method, suffix):
    client, emitted, _ = ctx
    response = getattr(client(), method)(f'{ADMIN}/missing{suffix}', json={'title_en': 'New'})
    assert_error(response, 404, 'ANNOUNCEMENT_NOT_FOUND')
    assert emitted == []


def test_public_list_returns_only_ten_newest_active_rows(ctx):
    client, _, clock = ctx
    c = client()
    ids = []
    for index in range(12):
        clock[0] += timedelta(seconds=1)
        ids.append(create(c, title_en=f'Notice {index}')['id'])
    create(c, starts_at=(clock[0] + timedelta(days=1)).isoformat() + 'Z')
    archived = create(c)
    assert c.post(f"{ADMIN}/{archived['id']}/archive").status_code == 200
    rows = snapshot(client(None))['announcements']
    assert [r['id'] for r in rows] == list(reversed(ids[-10:]))
    assert len(c.get(ADMIN).get_json()['announcements']) == 14


def test_seen_is_monotonic_and_idempotent_when_clock_moves_back(ctx):
    client, emitted, clock = ctx
    c = client('a')
    first = c.post(f'{PUBLIC}/seen').get_json()['seen_at']
    clock[0] -= timedelta(hours=1)
    second = c.post(f'{PUBLIC}/seen').get_json()['seen_at']
    assert utc(second) == utc(first)
    assert len(emitted) == 2
    assert market_db.get_seen_mark('a', 'announcements').tzinfo is None


def test_seen_persists_even_if_socket_delivery_fails(ctx, monkeypatch):
    client, _, clock = ctx

    def fail(*args, **kwargs):
        raise RuntimeError('socket offline')

    monkeypatch.setattr(socketio_instance.socketio, 'emit', fail)
    response = client('a').post(f'{PUBLIC}/seen')
    assert response.status_code == 200, response.get_json()
    assert market_db.get_seen_mark('a', 'announcements') == clock[0]


@pytest.mark.parametrize('duration', ['omitted', None, 12])
def test_edit_duration_preserves_clears_or_recomputes_end(ctx, duration):
    client, _, clock = ctx
    c = client()
    item = create(c, duration_hours=24)
    clock[0] += timedelta(hours=2)
    payload = {'title_en': 'Edited'}
    if duration != 'omitted':
        payload['duration_hours'] = duration
    response = c.put(f"{ADMIN}/{item['id']}", json=payload)
    assert response.status_code == 200
    row = response.get_json()['announcement']
    expected = item['ends_at'] if duration == 'omitted' else (
        None if duration is None else announcement_db._iso(utc(item['starts_at']) + timedelta(hours=duration)))
    assert row['ends_at'] == expected
    assert row['starts_at'] == item['starts_at']


@pytest.mark.parametrize('offset', [1, 5])
def test_edit_start_cannot_reach_or_pass_retained_end(ctx, offset):
    client, emitted, clock = ctx
    c = client()
    item = create(c, duration_hours=1)
    emitted.clear()
    response = c.put(f"{ADMIN}/{item['id']}", json={
        'starts_at': announcement_db._iso(clock[0] + timedelta(hours=offset)),
        'title_en': 'Not saved',
    })
    assert_error(response, 400, 'DURATION_INVALID')
    assert c.get(ADMIN).get_json()['announcements'][0] == item
    assert emitted == []


def test_edit_start_with_explicit_duration_recomputes_end(ctx):
    client, _, clock = ctx
    c = client()
    item = create(c, duration_hours=1)
    start = clock[0] + timedelta(hours=5)
    response = c.put(f"{ADMIN}/{item['id']}", json={
        'starts_at': announcement_db._iso(start), 'duration_hours': 2,
    })
    assert response.status_code == 200
    assert utc(response.get_json()['announcement']['ends_at']) == start + timedelta(hours=2)


@pytest.mark.parametrize('method', ['post', 'put'])
@pytest.mark.parametrize('fields', [
    {'starts_at': '0001-01-01T00:00:00+14:00'},
    {'starts_at': '9999-12-31T23:59:59-14:00'},
    {'starts_at': '9999-12-31T23:59:59Z', 'duration_hours': 1},
    {'starts_at': 'invalid'},
    {'starts_at': None},
    {'duration_hours': float('inf')},
    {'duration_hours': float('nan')},
])
def test_invalid_timestamp_ranges_and_nonfinite_durations_return_400(ctx, method, fields):
    client, emitted, _ = ctx
    c = client()
    item = create(c) if method == 'put' else None
    emitted.clear()
    payload = dict(fields)
    if method == 'post':
        payload.update(title_en='Notice', body_en='Text')
    path = f"{ADMIN}/{item['id']}" if item else ADMIN
    assert_error(getattr(c, method)(path, json=payload), 400, 'DURATION_INVALID')
    assert emitted == []
    assert c.get(ADMIN).get_json()['announcements'] == ([item] if item else [])


def test_scheduled_notice_uses_creation_watermark_not_start(ctx):
    client, _, clock = ctx
    reader = client('a')
    snapshot(reader)
    clock[0] += timedelta(seconds=1)
    item = create(client(), starts_at=announcement_db._iso(clock[0] + timedelta(hours=1)))
    clock[0] += timedelta(seconds=1)
    assert reader.post(PUBLIC + '/seen').status_code == 200
    clock[0] += timedelta(hours=1)
    result = snapshot(reader)
    assert result['announcements'][0]['id'] == item['id']
    assert result['announcements'][0]['unread'] is False
    assert result['unread_count'] == 0
