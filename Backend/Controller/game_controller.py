"""
game_controller.py
Online Gomoku over Socket.IO. Thin on purpose: who is asking, which rule to
run, who to tell. Rules: Backend/Service/gomoku.py. Storage, presence and
deadlines: gomoku_db.py.

Every event answers its sender through the Socket.IO ack, `{ok: true, ...}` or
`{ok: false, code}`; the client translates the code. Everyone in a room then
gets the same `game_state`.

Auth strategy: the app's single 'connect' handler (friends_socket) records the
user in socketio_instance's shared registry; this module reads it by sid,
because the flask session is unreliable in an eventlet socket context. The
matching disconnect arrives through socketio_instance.on_disconnect.
"""

from functools import wraps
import logging

from flask import Blueprint, request
from flask_socketio import join_room, leave_room

from Backend.Controller import gomoku_db as db
from Backend.Controller.socketio_instance import on_disconnect, socketio, user_for_sid
from Backend.Service import gomoku

game_bp = Blueprint('game', __name__, url_prefix='/api/game')
log = logging.getLogger('archbay.gomoku')

LOBBY = 'lobby'
SWEEP_SECONDS = 1
RENEW_SECONDS = 15

# Sockets of this process that have a room open; their leases are renewed here.
_open_sids: set = set()


# ── Telling people ────────────────────────────────────────────────────────────

def _broadcast_rooms():
    socketio.emit('rooms_updated', {'rooms': [db.summary(r) for r in db.list_rooms()]}, room=LOBBY)


def _broadcast_state(room_id):
    room = db.get_room(room_id)
    if room:
        socketio.emit('game_state', db.public(room), room=f'game_{room_id}')
    else:
        socketio.emit('game_gone', {'room_id': room_id}, room=f'game_{room_id}')


def _broadcast(*room_ids):
    for room_id in dict.fromkeys(r for r in room_ids if r):
        _broadcast_state(room_id)
    _broadcast_rooms()


# ── Handler shell ─────────────────────────────────────────────────────────────

def _event(name):
    """Register a handler `fn(username, data)` that may raise GomokuError."""
    def wrap(fn):
        @socketio.on(name)
        @wraps(fn)
        def handler(data=None):
            user = user_for_sid(request.sid)
            if not user:
                return {'ok': False, 'code': 'INVALID_SESSION'}
            data = data if isinstance(data, dict) else {}
            if not isinstance(data.get('room_id'), (str, type(None))):
                return {'ok': False, 'code': 'GOMOKU_ROOM_GONE'}
            try:
                return {'ok': True, **(fn(user['username'], data) or {})}
            except gomoku.GomokuError as exc:
                # The sender's picture was out of date, or a deadline had just
                # passed and was applied on the way: show them the real one.
                if data.get('room_id'):
                    _broadcast(data['room_id'])
                return {'ok': False, 'code': exc.code}
        return handler
    return wrap


def _room_action(name, rule, *fields, timed=False):
    """An event that is exactly one rule on one room."""
    @_event(name)
    def handler(username, data):
        db.apply(data.get('room_id'), rule, username, *(data.get(f) for f in fields), timed=timed)
        _broadcast(data['room_id'])
    return handler


# ── Lobby ─────────────────────────────────────────────────────────────────────

@_event('game_join_lobby')
def on_join_lobby(username, data):
    join_room(LOBBY)
    return {'rooms': [db.summary(r) for r in db.list_rooms()]}


@_event('game_leave_lobby')
def on_leave_lobby(username, data):
    leave_room(LOBBY)


def _open(room_id, username):
    """Show the room on this socket. A seated player counts as present."""
    before = db.enter(request.sid, room_id, username)
    _open_sids.add(request.sid)
    if before:
        leave_room(f'game_{before}')
    join_room(f'game_{room_id}')
    return before


@_event('game_create')
def on_create(username, data):
    name = data.get('name')
    name = name.strip() if isinstance(name, str) else ''
    room_id, left = db.create_room(name, username)
    before = _open(room_id, username)
    _broadcast(room_id, before, *left)
    return {'room_id': room_id}


@_event('game_sit')
def on_sit(username, data):
    room_id = data.get('room_id')
    left = db.sit(room_id, username)
    before = _open(room_id, username)
    _broadcast(room_id, before, *left)
    return {'room_id': room_id}


@_event('game_open')
def on_open(username, data):
    """Watch a room, or come back to your own seat in it."""
    room_id = data.get('room_id')
    before = _open(room_id, username)
    _broadcast(room_id, before)
    return {'room': db.public(db.get_room(room_id))}


@_event('game_close')
def on_close(username, data):
    """The page no longer shows a room. For a player this is a drop, not a loss."""
    _gone(request.sid)


# ── In a room ─────────────────────────────────────────────────────────────────

@_event('game_ready')
def on_ready(username, data):
    db.apply(data.get('room_id'), gomoku.set_ready, username, data.get('ready') is not False, timed=True)
    _broadcast(data['room_id'])


@_event('game_move')
def on_move(username, data):
    db.apply(data.get('room_id'), gomoku.move, username, data.get('index'), data.get('move_no'), timed=True)
    _broadcast(data['room_id'])


@_event('game_undo_answer')
def on_undo_answer(username, data):
    db.apply(data.get('room_id'), gomoku.answer_undo, username, data.get('accept') is True, timed=True)
    _broadcast(data['room_id'])


@_event('game_leave')
def on_leave(username, data):
    """Outside a game the seat empties now; in one, a three-second countdown runs."""
    room_id = data.get('room_id')
    room = db.apply(room_id, gomoku.leave, username, timed=True)
    _broadcast(room_id)
    if room and room['leave']:
        socketio.start_background_task(_finish_leave, room_id)


def _finish_leave(room_id):
    socketio.sleep(gomoku.LEAVE_MS / 1000 + 0.02)
    if db.settle_room(room_id):
        _broadcast(room_id)


_room_action('game_undo_ask', gomoku.ask_undo)
_room_action('game_resign', gomoku.resign, timed=True)
_room_action('game_leave_cancel', gomoku.cancel_leave)
_room_action('game_kick', gomoku.kick)


# ── Dropped connections and deadlines ─────────────────────────────────────────

def _gone(sid):
    _open_sids.discard(sid)
    room_id = db.detach(sid)
    if room_id:
        leave_room(f'game_{room_id}', sid=sid)
        _broadcast(room_id)


@on_disconnect
def _on_socket_gone(sid):
    if sid in _open_sids:
        _gone(sid)


def _run_once(renew=False):
    if renew:
        db.renew(list(_open_sids))
    changed = db.sweep()
    if changed:
        _broadcast(*changed)


_started = False


def start_gomoku_worker():
    """Start once per process, after Socket.IO initialization."""
    global _started
    if _started:
        return
    _started = True

    def _loop():
        rounds = 0
        while True:
            try:
                _run_once(renew=rounds % (RENEW_SECONDS // SWEEP_SECONDS) == 0)
            except Exception as exc:
                log.warning('gomoku worker error: %s', exc)
            rounds += 1
            socketio.sleep(SWEEP_SECONDS)

    socketio.start_background_task(_loop)
