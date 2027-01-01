"""
ct_controller.py
Cheese Thief (奶酪大盗) — a party game for 4 to 8 phones at one table.

  POST /api/cheese-thief/rooms                   create (host joins automatically)
  POST /api/cheese-thief/rooms/<code>/join       take a seat, or come back to yours
  GET  /api/cheese-thief/rooms/<code>            state: only what you may see right now
  POST /api/cheese-thief/rooms/<code>/settings   host, waiting room {hour?, discuss?, vote?}
  POST /api/cheese-thief/rooms/<code>/seat       waiting room       {seat: 1–8}
  POST /api/cheese-thief/rooms/<code>/look       waiting room, a random other mouse
  POST /api/cheese-thief/rooms/<code>/kick       host, waiting room {target}
  POST /api/cheese-thief/rooms/<code>/start      host, 4–8 seated
  POST /api/cheese-thief/rooms/<code>/night      the peek           {hour, target}
  POST /api/cheese-thief/rooms/<code>/pick       the thief's choice {targets: [...]}
  POST /api/cheese-thief/rooms/<code>/extend     host, +1 min talk  {seen}
  POST /api/cheese-thief/rooms/<code>/vote-now   host, during the talk
  POST /api/cheese-thief/rooms/<code>/vote       {target}
  POST /api/cheese-thief/rooms/<code>/again      host, after the result
  POST /api/cheese-thief/rooms/<code>/leave      waiting room only

All routes need a login. Failures are {ok: false, code, error}: `code` is the
key the client translates, `error` the English sentence. The phase is worked
out from the server clock on every request (ct_db), so nothing here advances
a round and no request can act outside its own window.
"""

from flask import Blueprint, jsonify, request

from Backend.Controller.auth_controller import login_required
from Backend.Controller import ct_db

ct_bp = Blueprint('cheese_thief', __name__, url_prefix='/api/cheese-thief')

ERRORS = {
    'ROOM_NOT_FOUND': (404, 'Room not found.'),
    'NOT_IN_ROOM':    (403, 'You are not in this room.'),
    'GAME_STARTED':   (409, 'This round has already started.'),
    'ROOM_FULL':      (409, 'This room is full.'),
    'SEAT_TAKEN':     (409, 'Someone is already sitting there.'),
    'HOST_ONLY':      (403, 'Only the host can do that.'),
    'NEED_PLAYERS':   (400, 'Need at least 4 players.'),
    'WRONG_PHASE':    (409, 'Not now.'),
    'BAD_TARGET':     (400, 'Pick someone else.'),
    'NO_SELF_VOTE':   (400, 'You cannot vote for yourself.'),
    'CANNOT_LEAVE':   (409, 'You can only leave from the waiting room.'),
    'BAD_SETTINGS':   (400, 'That setting is out of range.'),
    'EXTEND_LIMIT':   (409, 'No more time can be added.'),
    'BAD_REQUEST':    (400, 'Bad request.'),
}


def _fail(code):
    status, message = ERRORS.get(code, (400, 'Bad request.'))
    return jsonify({'ok': False, 'code': code, 'error': message}), status


def _me():
    u = request.current_user
    return u['username'], (u.get('display_name') or u['username'])


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


@ct_bp.route('/rooms', methods=['POST'])
@login_required
def create_room():
    username, display = _me()
    return jsonify({'ok': True, 'room': ct_db.create_room(username, display)}), 201


@ct_bp.route('/rooms/<code>/join', methods=['POST'])
@login_required
def join_room(code):
    username, display = _me()
    room, err = ct_db.join_room(code, username, display)
    if err:
        return _fail(err)
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>', methods=['GET'])
@login_required
def get_room(code):
    username, _ = _me()
    room = ct_db.state(code, username)
    if not room:
        return _fail('ROOM_NOT_FOUND')
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>/start', methods=['POST'])
@login_required
def start(code):
    username, _ = _me()
    room, err = ct_db.start_game(code, username)
    if err:
        return _fail(err)
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>/settings', methods=['POST'])
@login_required
def settings(code):
    username, _ = _me()
    room, err = ct_db.set_settings(code, username, _body())
    if err:
        return _fail(err)
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>/seat', methods=['POST'])
@login_required
def seat(code):
    username, _ = _me()
    room, err = ct_db.take_seat(code, username, _body().get('seat'))
    if err:
        return _fail(err)
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>/look', methods=['POST'])
@login_required
def look(code):
    username, _ = _me()
    room, err = ct_db.new_look(code, username)
    if err:
        return _fail(err)
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>/kick', methods=['POST'])
@login_required
def kick(code):
    username, _ = _me()
    room, err = ct_db.kick(code, username, _body().get('target'))
    if err:
        return _fail(err)
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>/extend', methods=['POST'])
@login_required
def extend(code):
    username, _ = _me()
    room, err = ct_db.extend(code, username, _body().get('seen'))
    if err:
        return _fail(err)
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>/night', methods=['POST'])
@login_required
def night(code):
    username, _ = _me()
    body = _body()
    hour, target = body.get('hour'), body.get('target')
    if isinstance(hour, bool) or not isinstance(hour, int) or not isinstance(target, str):
        return _fail('BAD_REQUEST')
    out, err = ct_db.night_tap(code, username, hour, target)
    if err:
        return _fail(err)
    return jsonify({'ok': True, **out})


@ct_bp.route('/rooms/<code>/pick', methods=['POST'])
@login_required
def pick(code):
    username, _ = _me()
    targets = _body().get('targets')
    if not isinstance(targets, list) or not all(isinstance(t, str) for t in targets):
        return _fail('BAD_REQUEST')
    out, err = ct_db.pick(code, username, targets)
    if err:
        return _fail(err)
    return jsonify({'ok': True, **out})


@ct_bp.route('/rooms/<code>/vote-now', methods=['POST'])
@login_required
def vote_now(code):
    username, _ = _me()
    room, err = ct_db.vote_now(code, username)
    if err:
        return _fail(err)
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>/vote', methods=['POST'])
@login_required
def vote(code):
    username, _ = _me()
    target = _body().get('target')
    if not isinstance(target, str):
        return _fail('BAD_REQUEST')
    room, err = ct_db.cast_vote(code, username, target)
    if err:
        return _fail(err)
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>/again', methods=['POST'])
@login_required
def again(code):
    username, _ = _me()
    room, err = ct_db.play_again(code, username)
    if err:
        return _fail(err)
    return jsonify({'ok': True, 'room': room})


@ct_bp.route('/rooms/<code>/leave', methods=['POST'])
@login_required
def leave(code):
    username, _ = _me()
    if not ct_db.leave_room(code, username):
        return _fail('CANNOT_LEAVE')
    return jsonify({'ok': True})
