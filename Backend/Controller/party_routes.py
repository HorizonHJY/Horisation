"""
party_routes.py
The HTTP side of party_rooms.py. `PartyRoutes(bp, db)` adds the routes every
party game with a waiting room has, and answers in one shape:

  POST /rooms                   create (host joins automatically)
  POST /rooms/<code>/join       take a seat, or come back to yours
  GET  /rooms/<code>            state: only what the viewer may see right now
  POST /rooms/<code>/settings   host, waiting room
  POST /rooms/<code>/seat       waiting room       {seat}
  POST /rooms/<code>/kick       host, waiting room {target}
  POST /rooms/<code>/start      host
  POST /rooms/<code>/again      host, after the result
  POST /rooms/<code>/leave

`db` is the game's own module (create_room, join_room, state, ...), looked up
on every request. `post(path, fn)` adds one of the game's own moves. Failures
are {ok: false, code, error}: `code` is the key the client translates.
"""

from flask import jsonify, request

from Backend.Controller.auth_controller import login_required

ERRORS = {
    'ROOM_NOT_FOUND': (404, 'Room not found.'),
    'NOT_IN_ROOM':    (403, 'You are not in this room.'),
    'GAME_STARTED':   (409, 'This round has already started.'),
    'ROOM_FULL':      (409, 'This room is full.'),
    'SEAT_TAKEN':     (409, 'Someone is already sitting there.'),
    'HOST_ONLY':      (403, 'Only the host can do that.'),
    'WRONG_PHASE':    (409, 'Not now.'),
    'BAD_TARGET':     (400, 'Pick someone else.'),
    'CANNOT_LEAVE':   (409, 'You can only leave from the waiting room.'),
    'BAD_SETTINGS':   (400, 'That setting is out of range.'),
    'BAD_REQUEST':    (400, 'Bad request.'),
}


class PartyRoutes:
    def __init__(self, bp, db, errors=None):
        self.bp, self.errors = bp, {**ERRORS, **(errors or {})}

        @bp.route('/rooms', methods=['POST'])
        @login_required
        def create_room():
            username, display = self.me()
            return jsonify({'ok': True, 'room': db.create_room(username, display)}), 201

        @bp.route('/rooms/<code>', methods=['GET'])
        @login_required
        def get_room(code):
            room = db.state(code, self.me()[0])
            return jsonify({'ok': True, 'room': room}) if room else self.fail('ROOM_NOT_FOUND')

        @bp.route('/rooms/<code>/leave', methods=['POST'])
        @login_required
        def leave(code):
            return jsonify({'ok': True}) if db.leave_room(code, self.me()[0]) else self.fail('CANNOT_LEAVE')

        self.post('join', lambda code, me, body: db.join_room(code, me, self.me()[1]))
        self.post('start', lambda code, me, body: db.start_game(code, me))
        self.post('settings', lambda code, me, body: db.set_settings(code, me, body))
        self.post('seat', lambda code, me, body: db.take_seat(code, me, body.get('seat')))
        self.post('kick', lambda code, me, body: db.kick(code, me, body.get('target')))
        self.post('again', lambda code, me, body: db.play_again(code, me))

    def me(self):
        u = request.current_user
        return u['username'], (u.get('display_name') or u['username'])

    def fail(self, code):
        status, message = self.errors.get(code, (400, 'Bad request.'))
        return jsonify({'ok': False, 'code': code, 'error': message}), status

    def post(self, path, move, whole=True):
        """`move(code, username, body)` answers (data, error code). `whole`
        means the data is the room; otherwise its keys go into the answer."""
        @login_required
        def view(code):
            body = request.get_json(silent=True)
            data, err = move(code, self.me()[0], body if isinstance(body, dict) else {})
            if err:
                return self.fail(err)
            return jsonify({'ok': True, **({'room': data} if whole else data)})
        self.bp.add_url_rule(f'/rooms/<code>/{path}', path.replace('-', '_'), view, methods=['POST'])
