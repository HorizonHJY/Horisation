"""Online Gomoku end to end on the server: real Socket.IO clients, a real SQLite file."""
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from flask import Flask
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Controller import cat_puzzle_db, friends_socket, game_controller as ctl, gomoku_db as db, market_db, places_db, socketio_instance
from Backend.Service import gomoku, gomoku_rank

WIN = [0, 15, 1, 16, 2, 17, 3, 18, 4]


@pytest.fixture
def store(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/g.db', connect_args={'check_same_thread': False, 'timeout': 30})
    event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    market_db.User.__table__.create(engine)
    db.init_gomoku_db()
    with db.Session() as s:
        for name in ('ann', 'bob', 'eve'):
            s.add(market_db.User(username=name, password='x', role='svip', display_name=name.title()))
        s.commit()
    clock = {'now': 5_000_000}
    monkeypatch.setattr(db, 'now_ms', lambda: clock['now'])
    yield clock
    engine.dispose()


@pytest.fixture
def net(store, monkeypatch):
    """`net('ann')` connects one browser tab signed in as ann."""
    monkeypatch.setattr(friends_socket.user_manager, 'validate_session',
                        lambda token: {'username': token} if token else None)
    monkeypatch.setattr(ctl, '_open_sids', {})
    monkeypatch.setattr(ctl.socketio, 'start_background_task', lambda *a: None)   # the sweep covers it
    app = Flask(__name__)
    app.secret_key = 't'
    socketio_instance.socketio.init_app(app, async_mode='threading')
    tabs = []

    def connect(user):
        http = app.test_client()
        with http.session_transaction() as session:
            if user:
                session['session_token'] = user
        tab = Tab(socketio_instance.socketio.test_client(app, flask_test_client=http), store)
        tabs.append(tab)
        return tab
    yield connect
    for tab in tabs:
        if tab.client.is_connected():
            tab.client.disconnect()


class Tab:
    def __init__(self, client, clock):
        self.client, self.clock, self.room_id = client, clock, None

    def send(self, event_name, /, **data):
        if self.room_id and 'room_id' not in data:
            data['room_id'] = self.room_id
        ack = self.client.emit(event_name, data, callback=True)
        if ack.get('ok') and ack.get('room_id'):
            self.room_id = ack['room_id']
        return ack

    def last(self, name):
        got = [m['args'][0] for m in self.client.get_received() if m['name'] == name]
        return got[-1] if got else None


def pair(net, **options):
    ann, bob = net('ann'), net('bob')
    room_id = ann.send('game_create', name='Tea', **options)['room_id']
    assert bob.send('game_sit', room_id=room_id)['ok']
    return ann, bob, room_id


def started(net, **options):
    ann, bob, room_id = pair(net, **options)
    ann.send('game_ready', ready=True)
    bob.send('game_ready', ready=True)
    return ann, bob, room_id


def view(room_id):
    room = db.get_room(room_id)
    return db.public(room) if room else None


def test_every_event_needs_a_session(net):
    guest = net(None)
    for name in ('game_join_lobby', 'game_create', 'game_sit', 'game_open', 'game_ready', 'game_move', 'game_undo_ask',
                 'game_undo_answer', 'game_resign', 'game_leave', 'game_leave_cancel', 'game_kick'):
        assert guest.send(name, room_id='x') == {'ok': False, 'code': 'INVALID_SESSION'}, name
    assert db.list_rooms() == []


@pytest.fixture
def signed_out(net, monkeypatch):
    """Names whose login no longer holds, though their sockets are still open."""
    names = set()
    monkeypatch.setattr(friends_socket.user_manager, 'validate_session',
                        lambda token: {'username': token} if token and token not in names else None)
    return names


def test_an_open_socket_stops_playing_when_the_account_is_suspended(net, store, signed_out):
    ann, bob, room_id = started(net)
    signed_out.add('ann')
    assert ann.send('game_move', index=112, move_no=0) == {'ok': False, 'code': 'INVALID_SESSION'}
    room = view(room_id)
    assert room['moves'] == [] and room['frozen'] and list(room['away']) == ['ann']
    ann.client.get_received()
    assert bob.last('game_state')['frozen'], 'the opponent is told, not left waiting'
    store['now'] += gomoku.GRACE_MS
    ctl._run_once(renew=True)
    room = view(room_id)
    assert room['result']['winner'] == 'bob' and room['host'] == 'bob' and room['player2'] is None
    assert ann.last('game_state') is None, 'and the room is no longer shown to them'


def test_every_event_checks_the_login_again(net, signed_out):
    ann, bob, room_id = started(net)
    eve = net('eve')
    eve.send('game_join_lobby')
    signed_out.update(('ann', 'eve'))
    for name in ('game_join_lobby', 'game_leave_lobby', 'game_create', 'game_sit', 'game_open', 'game_close',
                 'game_ready', 'game_move', 'game_undo_ask', 'game_undo_answer', 'game_resign', 'game_leave',
                 'game_leave_cancel', 'game_kick'):
        for tab in (ann, eve):
            assert tab.send(name, room_id=room_id) == {'ok': False, 'code': 'INVALID_SESSION'}, name
    assert [r['id'] for r in db.list_rooms()] == [room_id] and view(room_id)['status'] == 'playing'
    eve.client.get_received()
    net('bob').send('game_open', room_id=room_id)
    assert eve.last('rooms_updated') is None, 'a refused socket leaves the lobby too'


def test_signing_in_again_within_the_grace_returns_to_the_game(net, signed_out):
    ann, bob, room_id = started(net)
    signed_out.add('ann')
    ann.send('game_move', index=112, move_no=0)
    signed_out.clear()
    assert net('ann').send('game_open', room_id=room_id)['room']['away'] == {}


def test_a_failing_login_check_is_answered_and_changes_nothing(net, monkeypatch):
    ann, bob, room_id = started(net)

    def busy(token):
        raise RuntimeError('database is locked')
    monkeypatch.setattr(friends_socket.user_manager, 'validate_session', busy)
    assert ann.send('game_move', index=112, move_no=0) == {'ok': False, 'code': 'GENERIC'}
    assert view(room_id)['moves'] == [] and view(room_id)['away'] == {}


def test_a_room_name_goes_through_the_content_filter(net, monkeypatch):
    monkeypatch.setattr(ctl, 'content_blocked', lambda text: 'banned' in text.casefold())
    ann = net('ann')
    kept = ann.send('game_create', name='Tea')['room_id']
    for name in ('BANNED', '  so Banned here ', 'x' * 47 + 'banned'):
        assert ann.send('game_create', name=name) == {'ok': False, 'code': 'CONTENT_BLOCKED'}
    assert [r['id'] for r in db.list_rooms()] == [kept], 'a refused name does not cost the seat they had'
    monkeypatch.setattr(ctl, 'content_blocked', lambda text: True)   # the word list cannot be read
    assert ann.send('game_create', name='  ')['ok'], 'no name, nothing to filter'


def test_the_room_name_filter_is_the_shared_one(net):
    assert net('ann').send('game_create', name='CHILD PORNOGRAPHY')['code'] == 'CONTENT_BLOCKED'
    assert db.list_rooms() == []


@pytest.mark.parametrize('payload', [None, 'x', [], {}, {'room_id': None}, {'room_id': {'a': 1}}, {'room_id': 'nope'}])
def test_junk_payloads_are_answered(net, payload):
    ann = net('ann')
    for name in ('game_open', 'game_sit', 'game_move', 'game_ready', 'game_leave', 'game_resign'):
        assert ann.client.emit(name, payload, callback=True) == {'ok': False, 'code': 'GOMOKU_ROOM_GONE'}


def test_a_whole_game_and_what_a_watcher_sees(net, store):
    ann, bob, room_id = started(net)
    eve = net('eve')
    lobby = eve.send('game_join_lobby')['rooms']
    assert [(r['id'], r['status'], r['people']['ann']['display_name']) for r in lobby] == [(room_id, 'playing', 'Ann')]
    assert eve.send('game_open', room_id=room_id)['room']['watchers'] == 1
    for name, extra in (('game_move', {'index': 0, 'move_no': 0}), ('game_ready', {}), ('game_resign', {}),
                        ('game_leave', {}), ('game_kick', {}), ('game_undo_ask', {})):
        assert eve.send(name, room_id=room_id, **extra)['code'] == 'GOMOKU_NOT_SEATED', name
    for n, index in enumerate(WIN):
        store['now'] += 1500
        assert (bob if n % 2 else ann).send('game_move', index=index, move_no=n)['ok']
    state = eve.last('game_state')
    assert state['status'] == 'finished' and state['result']['winner'] == 'ann'
    assert state['result']['used'] == {'black': 7500, 'white': 6000}
    assert state == bob.last('game_state') == ann.last('game_state')
    with db.Session() as s:
        row = s.get(market_db.GameRoom, room_id)
        assert row.winner == 'ann' and json.loads(row.win_cells) == [0, 1, 2, 3, 4]


def test_refresh_returns_to_the_same_game(net, store):
    ann, bob, room_id = started(net)
    store['now'] += 1000
    ann.send('game_move', index=112, move_no=0)
    ann.client.disconnect()
    store['now'] += 30_000
    state = bob.last('game_state')
    assert state['frozen'] and state['away'] == {'ann': 120_000} and state['status'] == 'playing'
    assert bob.send('game_move', index=0, move_no=1)['code'] == 'GOMOKU_FROZEN'
    again = net('ann')
    room = again.send('game_open', room_id=room_id)['room']
    assert room['away'] == {} and not room['frozen'] and room['moves'] == [[112, 1000]] and room['turn'] == 'bob'
    assert room['turn_ms'] == 0, 'the half minute away is nobody\'s thinking time'


def test_a_second_tab_keeps_the_player_present(net):
    ann, bob, room_id = started(net)
    tab2 = net('ann')
    tab2.send('game_open', room_id=room_id)
    ann.client.disconnect()
    assert view(room_id)['away'] == {}
    tab2.send('game_close')
    assert list(view(room_id)['away']) == ['ann']


def test_two_minutes_offline_loses_and_the_room_stays_listed(net, store):
    ann, bob, room_id = started(net)
    ann.client.disconnect()
    store['now'] += gomoku.GRACE_MS - 1
    db.renew(dict(ctl._open_sids))
    ctl._run_once()
    assert view(room_id)['status'] == 'playing'
    store['now'] += 1
    ctl._run_once()
    state = bob.last('game_state')
    assert state['result']['reason'] == 'timeout' and state['result']['winner'] == 'bob'
    assert state['people']['ann']['display_name'] == 'Ann', 'the result still names the one who left'
    assert state['host'] == 'bob' and state['player2'] is None
    eve = net('eve')
    assert [r['id'] for r in eve.send('game_join_lobby')['rooms']] == [room_id]
    assert eve.send('game_sit', room_id=room_id)['ok']
    assert view(room_id)['status'] == 'waiting'


def test_leaving_a_game_is_timed_by_the_server(net, store):
    ann, bob, room_id = started(net)
    ann.send('game_leave')
    assert view(room_id)['leave'] == {'by': 'ann', 'ms': 3000}
    store['now'] += 2000
    assert ann.send('game_leave_cancel')['ok'] and view(room_id)['leave'] is None
    ann.send('game_leave')
    store['now'] += 3000
    # The sweep has not run yet; a late cancel must not rescue the game.
    assert not ann.send('game_leave_cancel')['ok']
    state = bob.last('game_state')
    assert state['result']['reason'] == 'leave' and state['result']['loser'] == 'ann' and state['host'] == 'bob'


def test_room_is_removed_only_when_empty(net, store):
    ann, bob, room_id = pair(net)
    ann.send('game_leave')
    assert view(room_id)['host'] == 'bob'
    bob.send('game_leave')
    assert view(room_id) is None and bob.last('game_gone') == {'room_id': room_id}
    with db.Session() as s:
        assert s.query(db.GamePresence).count() == 0


def test_undo_resign_rematch_and_kick_over_the_wire(net, store):
    ann, bob, room_id = started(net)
    ann.send('game_move', index=5, move_no=0)
    assert ann.send('game_undo_ask')['ok'] and bob.last('game_state')['undo_by'] == 'ann'
    assert bob.send('game_undo_answer', accept=True)['ok'] and view(room_id)['moves'] == []
    assert bob.send('game_kick')['code'] == 'GOMOKU_HOST_ONLY'
    assert ann.send('game_kick')['code'] == 'GOMOKU_ALREADY_PLAYING'
    assert bob.send('game_resign')['ok'] and view(room_id)['result']['winner'] == 'ann'
    ann.send('game_ready', ready=True)
    assert view(room_id)['status'] == 'finished' and view(room_id)['ready'] == ['ann']
    bob.send('game_ready', ready=True)
    assert view(room_id)['black'] == 'bob' and view(room_id)['status'] == 'playing'
    ann.send('game_resign')
    assert ann.send('game_kick')['ok']
    assert view(room_id)['player2'] is None and bob.last('game_state')['player2'] is None


def test_one_seat_per_person(net):
    ann, bob, first = pair(net)
    assert bob.send('game_create', name='')['ok'], 'an idle seat is given up'
    assert view(first)['player2'] is None and len(db.list_rooms()) == 2
    bob.send('game_sit', room_id=first)
    assert len(db.list_rooms()) == 1, 'the empty room went away'
    ann.send('game_ready', ready=True)
    bob.send('game_ready', ready=True)
    assert bob.send('game_create')['code'] == 'GOMOKU_IN_ANOTHER_GAME'
    assert net('bob').send('game_create')['code'] == 'GOMOKU_IN_ANOTHER_GAME'


def test_leases_of_a_dead_process_run_out(net, store):
    ann, bob, room_id = started(net)
    ctl._open_sids.clear()                       # as after a restart: nobody renews
    store['now'] += db.LEASE_MS + 1
    ctl._run_once(renew=True)
    assert set(view(room_id)['away']) == {'ann', 'bob'}
    store['now'] += gomoku.GRACE_MS
    ctl._run_once()
    assert db.list_rooms() == []


def test_renewed_leases_stay(net, store):
    ann, bob, room_id = started(net)
    for _ in range(5):
        store['now'] += 20_000
        ctl._run_once(renew=True)
    assert view(room_id)['away'] == {}


def test_a_lapsed_lease_of_a_live_socket_comes_back(net, store):
    ann, bob, room_id = started(net)
    store['now'] += db.LEASE_MS + 1              # this process stood still
    ctl._run_once()
    assert set(view(room_id)['away']) == {'ann', 'bob'}
    ctl._run_once(renew=True)
    assert view(room_id)['away'] == {}


def test_a_socket_closed_while_renewing_leaves_no_ghost(net, store, monkeypatch):
    ann, bob, room_id = started(net)
    renew = db.renew

    def closing(held):
        sid = next(s for s, (_, user) in held.items() if user == 'ann')
        ctl._open_sids.pop(sid)
        db.detach(sid)
        renew(held)
    monkeypatch.setattr(db, 'renew', closing)
    ctl._run_once(renew=True)
    assert set(view(room_id)['away']) == {'ann'}


def test_leave_pressed_as_the_game_starts_answers_with_the_countdown(net):
    ann, bob, room_id = started(net)
    assert ann.send('game_leave') == {'ok': True, 'countdown': True}
    ann.send('game_leave_cancel')
    ann.send('game_resign')
    assert ann.send('game_leave') == {'ok': True, 'countdown': False}


def test_the_countdown_ends_the_game_without_the_sweep(net, store, monkeypatch):
    ann, bob, room_id = started(net)
    monkeypatch.setattr(ctl.socketio, 'sleep', lambda _: store.update(now=store['now'] + gomoku.LEAVE_MS + 20))
    monkeypatch.setattr(ctl.socketio, 'start_background_task', lambda fn, *a: fn(*a))
    ann.send('game_leave')
    assert view(room_id)['result']['winner'] == 'bob' and view(room_id)['host'] == 'bob'


def test_opening_a_missing_room_keeps_the_seat(net):
    ann, bob, room_id = started(net)
    assert ann.send('game_open', room_id='nope')['code'] == 'GOMOKU_ROOM_GONE'
    assert view(room_id)['away'] == {}


def test_a_refused_action_tells_only_the_sender(net):
    ann, bob, room_id = started(net)
    bob.client.get_received(), ann.client.get_received()
    assert not bob.send('game_move', index=0, move_no=0)['ok']
    assert [m['name'] for m in bob.client.get_received()].count('game_state') == 1
    assert ann.client.get_received() == []


def test_an_unexpected_error_is_still_answered(net):
    assert net('ann').send('game_create', name='\ud800') == {'ok': False, 'code': 'GENERIC'}


def test_a_deadline_applied_by_a_failing_event_is_still_announced(net, store, monkeypatch):
    ann, bob, room_id = started(net)
    ann.send('game_leave')
    store['now'] += gomoku.LEAVE_MS + 1

    def busy(*_):
        raise RuntimeError('database is locked')
    monkeypatch.setattr(gomoku, 'set_ready', busy)
    ann.client.get_received()
    assert bob.send('game_ready') == {'ok': False, 'code': 'GENERIC'}
    told = [m['args'][0] for m in ann.client.get_received() if m['name'] == 'game_state']
    assert told and told[-1]['result']['winner'] == 'bob'


def test_a_refusal_is_answered_even_if_the_state_push_fails(net, monkeypatch):
    ann, bob, room_id = started(net)

    def busy(*_):
        raise RuntimeError('database is locked')
    monkeypatch.setattr(db, 'get_room', busy)
    assert bob.send('game_move', index=0, move_no=0) == {'ok': False, 'code': 'GOMOKU_NOT_YOUR_TURN'}


def test_two_people_cannot_take_one_seat(store):
    room_id, _ = db.create_room('x', 'ann')

    def try_sit(user):
        try:
            db.sit(room_id, user)
            return 'in'
        except gomoku.GomokuError as exc:
            return exc.code
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(try_sit, ('bob', 'eve'))) == ['GOMOKU_ROOM_FULL', 'in']


def test_double_confirm_places_one_stone(store):
    room_id, _ = db.create_room('x', 'ann')
    db.sit(room_id, 'bob')
    db.enter('s1', room_id, 'ann')
    db.enter('s2', room_id, 'bob')
    for user in ('ann', 'bob'):
        db.apply(room_id, gomoku.set_ready, user, True, timed=True)

    def click(_):
        try:
            return db.apply(room_id, gomoku.move, 'ann', 7, 0, timed=True) and 'ok'
        except gomoku.GomokuError as exc:
            return exc.code
    with ThreadPoolExecutor(4) as pool:
        assert sorted(pool.map(click, range(4))) == ['GOMOKU_NOT_YOUR_TURN'] * 3 + ['ok']
    assert len(db.get_room(room_id)['moves']) == 1


def test_workers_starting_together_all_come_up(tmp_path):
    code = ('import sys, time; from sqlalchemy import create_engine; from Backend.Controller import gomoku_db as db;'
            'db.engine = create_engine(sys.argv[1]); print("up", flush=True); sys.stdin.readline(); db.init_gomoku_db()')
    url = f'sqlite:///{tmp_path}/boot.db'
    with sqlite3.connect(tmp_path / 'boot.db') as c:
        c.execute('PRAGMA journal_mode=WAL')
        c.execute('CREATE TABLE game_rooms (id VARCHAR(36) PRIMARY KEY)')
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    workers = [subprocess.Popen([sys.executable, '-c', code, url], cwd=root, text=True, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(4)]
    for w in workers:
        while w.stdout.readline().strip() != 'up':
            assert w.poll() is None, w.stderr.read()
    for w in workers:
        w.stdin.write('\n'); w.stdin.flush()
    for w in workers:
        _, err = w.communicate(timeout=60)
        assert w.returncode == 0, err


def test_migration_from_the_old_table_and_again(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path}/old.db')
    monkeypatch.setattr(db, 'engine', engine)
    monkeypatch.setattr(db, 'Session', sessionmaker(bind=engine))
    with engine.begin() as c:
        c.execute(text('CREATE TABLE game_rooms (id VARCHAR(36) PRIMARY KEY, name VARCHAR(50) NOT NULL, host VARCHAR(100)'
                       ' NOT NULL, player2 VARCHAR(100), status VARCHAR(20) NOT NULL, board TEXT NOT NULL, current_turn'
                       ' VARCHAR(100), winner VARCHAR(100), win_cells TEXT NOT NULL, created_at DATETIME NOT NULL)'))
        c.execute(text("INSERT INTO game_rooms VALUES ('old','n','ann','bob','playing','[]','ann',NULL,'[]',"
                       "'2026-01-01 00:00:00.000000')"))
    market_db.User.__table__.create(engine)
    for _ in range(3):
        db.init_gomoku_db()
    columns = [c['name'] for c in inspect(engine).get_columns('game_rooms')]
    assert columns.count('state') == columns.count('rev') == 1
    old = db.get_room('old')
    assert old['status'] == 'waiting' and old['host'] == 'ann' and old['moves'] == []
    # Nobody is connected to it, so it expires like any abandoned room.
    assert db.sweep(1_000) == ['old'] and db.sweep(1_000 + gomoku.GRACE_MS) == ['old']
    assert db.list_rooms() == []
    engine.dispose()


# ── Points and ranks ──────────────────────────────────────────────────────────

DAY_MS = 86_400_000


def give(username, points):
    """Points from some earlier game."""
    with db.Session() as s:
        s.add(db.GomokuScore(room_id=f'gift-{username}', game_no=1, username=username, opponent='zed',
                             day='1969-01-01', won=True, delta=points))
        s.commit()


def scores():
    with db.Session() as s:
        return sorted((r.game_no, r.username, r.delta) for r in s.query(db.GomokuScore) if r.opponent != 'zed')


def points(username):
    return db.leaderboard(username)['me']['points']


def play(ann, bob, n=len(WIN)):
    """`n` stones of the game that black wins with the ninth; ann or bob may be black."""
    room = view(ann.room_id)
    tabs = {'ann': ann, 'bob': bob}
    for i, cell in enumerate(WIN[:n]):
        assert tabs[room['white' if i % 2 else 'black']].send('game_move', index=cell, move_no=i)['ok']


def again(ann, bob):
    for tab in (ann, bob):
        assert tab.send('game_ready', ready=True)['ok']


def test_a_ranked_win_pays_both_sides_once(net, store):
    give('bob', 40)
    ann, bob, room_id = started(net, mode='ranked')
    assert view(room_id)['mode'] == 'ranked' and view(room_id)['counts']
    play(ann, bob)
    result = view(room_id)['result']
    assert result['points'] == {'ann': 25, 'bob': -15}
    assert {u: p['points'] for u, p in view(room_id)['people'].items()} == {'ann': 25, 'bob': 25}
    # Late, repeated and following requests change nothing.
    ann.send('game_resign'); bob.send('game_resign'); bob.send('game_move', index=9, move_no=9)
    bob.send('game_leave'); store['now'] += DAY_MS; db.sweep()
    assert scores() == [(1, 'ann', 25), (1, 'bob', -15)]


def test_simultaneous_endings_pay_once(net, store):
    ann, bob, room_id = started(net, mode='ranked')
    play(ann, bob, 8)

    def end(who):
        try:
            db.apply(room_id, gomoku.resign, who, timed=True)
        except gomoku.GomokuError as exc:
            return exc.code
    with ThreadPoolExecutor(4) as pool:
        ends = list(pool.map(end, ('ann', 'bob', 'ann', 'bob')))
    assert ends.count(None) == 1 and len(scores()) == 2


@pytest.mark.parametrize('stones, won', [(0, 0), (9, 0), (10, 25)])
@pytest.mark.parametrize('how', ['resign', 'leave', 'timeout'])
def test_quitting_costs_the_quitter_and_pays_only_a_real_game(net, store, how, stones, won):
    give('ann', 60)
    ann, bob, room_id = started(net, mode='ranked')
    cells = [0, 30, 2, 32, 4, 34, 6, 36, 8, 38]
    for i in range(stones):
        assert (bob if i % 2 else ann).send('game_move', index=cells[i], move_no=i)['ok']
    if how == 'resign':
        ann.send('game_resign')
    elif how == 'leave':
        ann.send('game_leave'); store['now'] += gomoku.LEAVE_MS; db.sweep()
    else:
        ann.client.disconnect(); store['now'] += gomoku.GRACE_MS; db.sweep()
    assert view(room_id)['result']['reason'] == how
    assert scores() == [(1, 'ann', -15), (1, 'bob', won)]


def test_nobody_scores_when_both_are_gone(net, store):
    ann, bob, room_id = started(net, mode='ranked')
    play(ann, bob, 4)
    ann.client.disconnect(); bob.client.disconnect()
    store['now'] += gomoku.GRACE_MS
    db.sweep()
    assert view(room_id) is None and scores() == []


def test_points_are_paid_even_if_the_room_goes_with_the_game(store):
    room_id, _ = db.create_room('x', 'ann', 'ranked')
    db.sit(room_id, 'bob')
    for sid, user in (('s1', 'ann'), ('s2', 'bob')):
        db.enter(sid, room_id, user)
        db.apply(room_id, gomoku.set_ready, user, True, timed=True)
    # The check comes late: ann's Leave has run out and bob has been gone too long, both seats empty at once.
    db.detach('s2')
    db.apply(room_id, gomoku.leave, 'ann', timed=True)
    store['now'] += gomoku.ALONE_MS
    db.sweep()
    assert db.get_room(room_id) is None and scores() == [(1, 'ann', 0), (1, 'bob', 0)]


def test_a_casual_game_never_scores(net):
    for mode in ({}, {'mode': 'casual'}, {'mode': ['ranked']}):
        ann, bob, room_id = started(net, **mode)
        play(ann, bob)
        room = view(room_id)
        assert room['mode'] == 'casual' and not room['counts'] and 'points' not in room['result']
        ann.send('game_leave'); bob.send('game_leave')
    assert scores() == []


def test_only_the_same_or_the_next_rank_scores(net):
    give('ann', 99)
    give('bob', 250)    # bronze against gold
    ann, bob, room_id = started(net, mode='ranked')
    assert not view(room_id)['counts']
    play(ann, bob)
    assert scores() == [] and 'points' not in view(room_id)['result']
    with db.Session() as s:
        s.get(db.GomokuScore, ('gift-ann', 1, 'ann')).delta = 100   # silver against gold
        s.commit()
    again(ann, bob)
    assert view(room_id)['counts']
    play(ann, bob)
    assert len(scores()) == 2


def test_two_people_score_ten_games_a_day(net, store):
    ann, bob, room_id = started(net, mode='ranked')
    for n in range(gomoku_rank.PAIR_DAILY_MAX):
        assert view(room_id)['counts']
        play(ann, bob)
        again(ann, bob)
    assert not view(room_id)['counts']
    play(ann, bob)
    assert len(scores()) == 2 * gomoku_rank.PAIR_DAILY_MAX and 'points' not in view(room_id)['result']
    # Another room is still the same two people; another opponent is not.
    ann.send('game_leave'); bob.send('game_leave')
    room_id = bob.send('game_create', mode='ranked')['room_id']
    ann.send('game_sit', room_id=room_id)
    assert not view(room_id)['counts']
    ann.send('game_leave')
    net('eve').send('game_sit', room_id=room_id)
    assert view(room_id)['counts']
    store['now'] += DAY_MS
    with db.Session() as s:
        assert db._counts(s, {'mode': 'ranked'}, 'ann', 'bob', {'ann': 0, 'bob': 0}, store['now'])


def test_a_ranked_draw_is_worth_nothing_and_is_not_one_of_the_ten(net):
    ann, bob, room_id = started(net, mode='ranked')
    with db._write_session() as s:
        row = s.get(db.GameRoom, room_id)
        room = db._load(row)
        gomoku._finish(room, room['started_at'], 'draw')
        db._store(s, row, room)
    assert 'points' not in view(room_id)['result'] and scores() == []


def test_a_deleted_account_takes_its_points_along(store, monkeypatch):
    give('ann', 120)
    monkeypatch.setattr(market_db, 'Session', db.Session)
    market_db.UserSeenMark.__table__.create(db.engine)
    market_db.Friendship.__table__.create(db.engine)
    market_db.ListingFavorite.__table__.create(db.engine)
    places_db.PlaceCommentVote.__table__.create(db.engine)
    for table in (cat_puzzle_db.CatClear, cat_puzzle_db.CatDaily):
        table.__table__.create(db.engine)
    assert market_db.db_delete_user('ann')
    with db.Session() as s:
        assert s.query(db.GomokuScore).count() == 0


def test_a_new_ranks_table_reaches_a_site_that_has_rooms(store):
    with db.engine.begin() as c:
        c.execute(text('DROP TABLE gomoku_scores'))
    db.init_gomoku_db()
    assert inspect(db.engine).has_table('gomoku_scores')


def test_the_leaderboard(store, monkeypatch):
    give('ann', 120)
    give('bob', 30)
    give('gone', 900)   # no such account any more
    with db.Session() as s:
        for n, won in ((2, True), (3, True), (4, False)):
            s.add(db.GomokuScore(room_id='r', game_no=n, username='ann', opponent='zed', day='1969-01-01', won=won, delta=0))
        s.commit()
    app = Flask(__name__)
    app.secret_key = 't'
    app.register_blueprint(ctl.game_bp)
    http = app.test_client()
    assert http.get('/api/game/leaderboard').status_code == 401
    monkeypatch.setattr(friends_socket.user_manager, 'validate_session', lambda token: {'username': token})
    monkeypatch.setattr('Backend.Service.activity.touch_last_seen', lambda _: None)
    with http.session_transaction() as session:
        session['session_token'] = 'eve'
    got = http.get('/api/game/leaderboard').get_json()
    assert [(r['place'], r['username'], r['display_name'], r['points'], r['rank'], r['wins'], r['losses'])
            for r in got['rows']] == [(1, 'ann', 'Ann', 120, 'silver', 3, 1), (2, 'bob', 'Bob', 30, 'bronze', 1, 0)]
    assert got['me'] == {'username': 'eve', 'place': None, 'points': 0, 'rank': 'bronze', 'wins': 0, 'losses': 0}
    assert db.leaderboard('bob')['me']['place'] == 2
