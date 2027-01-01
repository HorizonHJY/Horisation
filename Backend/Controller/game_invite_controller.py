"""
game_invite_controller.py
Ask friends into a game room you are sitting in, through the chat.

  POST /api/game-invites                 {game, room, to: [username, ...]}
  GET  /api/game-invites/<game>/<room>   {status: open|full|started, in_room}

The invite is a `[sys:game_invite]` card that carries only the game and the
room. What the room is like now is read when the card is shown, so an old
card never promises a seat. Only the status and "are you in it" leave this
file: nothing about the round.
"""
from datetime import datetime, timedelta

from flask import Blueprint, jsonify, request

from Backend.Controller import ck_db, ct_db, friends_socket, gomoku_db, market_db, moderation_db, uc_db
from Backend.Controller.auth_controller import login_required
from Backend.Service import gomoku

game_invites_bp = Blueprint('game_invites', __name__, url_prefix='/api/game-invites')

MAX_TO = 12                            # the biggest room
RESEND_AFTER = timedelta(minutes=10)   # the same friend, the same room
MAX_LATELY = 10                        # cards to one friend in that time, any room

ERRORS = {
    'INVALID_FIELDS': (400, 'Bad request.'),
    'ROOM_NOT_FOUND': (404, 'Room not found.'),
    'NOT_IN_ROOM':    (403, 'You are not in this room.'),
    'ROOM_FULL':      (409, 'This room is full.'),
    'GAME_STARTED':   (409, 'This round has already started.'),
    'NOT_FRIENDS':    (403, 'You can only invite a friend.'),
}


def _err(code):
    status, message = ERRORS[code]
    return jsonify({'ok': False, 'code': code, 'error': message}), status


def _status(started, seated, seats):
    return 'started' if started else 'full' if seated >= seats else 'open'


def _by_code(db):
    """Cheese Thief and Undercover: a code, a roster, a waiting room. Read as
    an outsider, so a round in play shows nothing but that it is in play."""
    def read(code):
        room = db.state(code, '')
        if room:
            people = [p['username'] for p in room['players']]
            return room['code'], people, _status(room['status'] not in ('lobby', 'waiting'),
                                                 len(people), room['max_players'])
    return read


def _gomoku(room_id):
    room = gomoku_db.get_room(room_id)
    if room:
        people = gomoku.seats(room)
        return room['id'], people, _status(gomoku.is_playing(room), len(people), 2)


# game -> (read(room id) -> (id, usernames in it, status) or None, name, Chinese name)
GAMES = {
    'cheese-thief': (_by_code(ct_db), 'Cheese Thief', '奶酪大盗'),
    'cat-king': (_by_code(ck_db), "Who's the Cat King", '谁是猫猫王'),
    'undercover':   (_by_code(uc_db), 'Who Is the Undercover', '谁是卧底'),
    'gomoku':       (_gomoku, 'Gomoku', '五子棋'),
}


def _room(game, room_id):
    return GAMES[game][0](room_id) if game in GAMES else None


def _asked_lately(me, to, room_id):
    with market_db.Session() as s:
        M = market_db.PrivateChatMessage
        lately = [c for c, in s.query(M.content).filter(
            M.room_key == ':'.join(market_db._friend_pair(me, to)), M.sender == me,
            M.created_at > datetime.utcnow() - RESEND_AFTER,
            M.content.startswith('[sys:game_invite]'))]
    return len(lately) >= MAX_LATELY or any(room_id in c for c in lately)


@game_invites_bp.route('/<game>/<room_id>', methods=['GET'])
@login_required
def room_status(game, room_id):
    room = _room(game, room_id)
    if not room:
        return _err('ROOM_NOT_FOUND')
    _id, people, status = room
    return jsonify({'ok': True, 'status': status, 'in_room': request.current_user['username'] in people})


@game_invites_bp.route('', methods=['POST'])
@login_required
def invite():
    """Repeating it is harmless: a friend asked into this room a moment ago, or
    already in it, gets no second card. Nor does someone behind a block, and the
    answer does not say so."""
    me = request.current_user['username']
    body = request.get_json(silent=True)
    game, room_id, to = (body.get(k) for k in ('game', 'room', 'to')) if isinstance(body, dict) else (None,) * 3
    if not (isinstance(game, str) and isinstance(room_id, str) and isinstance(to, list)
            and 0 < len(to) <= MAX_TO and all(isinstance(u, str) for u in to)):
        return _err('INVALID_FIELDS')
    room = _room(game, room_id)
    if not room:
        return _err('ROOM_NOT_FOUND')
    room_id, people, status = room
    if me not in people:
        return _err('NOT_IN_ROOM')
    if status != 'open':
        return _err('ROOM_FULL') if status == 'full' else _err('GAME_STARTED')
    friends = {u: market_db.are_friends(me, u) and market_db.db_get_user(u) for u in to}
    if not all(friends.values()):
        return _err('NOT_FRIENDS')

    _read, name, name_zh = GAMES[game]
    who = (request.current_user.get('display_name') or '').strip() or 'Someone'
    blocked = moderation_db.blocked_pairs(me)
    for username, friend in friends.items():
        if username in people or username in blocked or _asked_lately(me, username, room_id):
            continue
        friends_socket.send_system_card(me, username, 'game_invite', {'game': game, 'room': room_id})
        friends_socket._push_if_offline(username, {
            'title': f'{who} · Arch Bay',
            'body':  f'邀你一起玩{name_zh}' if friend.get('lang') == 'zh' else f'Invited you to play {name}',
            'url':   f'/friends?with={me}',
            'tag':   f'chat-{me}-{username}',
        }, sender=me)
    return jsonify({'ok': True})
