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

from flask import Blueprint

from Backend.Controller import ct_db
from Backend.Controller.party_routes import PartyRoutes

ct_bp = Blueprint('cheese_thief', __name__, url_prefix='/api/cheese-thief')

routes = PartyRoutes(ct_bp, ct_db, {
    'NEED_PLAYERS': (400, 'Need at least 4 players.'),
    'NO_SELF_VOTE': (400, 'You cannot vote for yourself.'),
    'EXTEND_LIMIT': (409, 'No more time can be added.'),
})


def _night(code, me, body):
    hour, target = body.get('hour'), body.get('target')
    if isinstance(hour, bool) or not isinstance(hour, int) or not isinstance(target, str):
        return None, 'BAD_REQUEST'
    return ct_db.night_tap(code, me, hour, target)


def _pick(code, me, body):
    targets = body.get('targets')
    if not isinstance(targets, list) or not all(isinstance(t, str) for t in targets):
        return None, 'BAD_REQUEST'
    return ct_db.pick(code, me, targets)


def _vote(code, me, body):
    target = body.get('target')
    return ct_db.cast_vote(code, me, target) if isinstance(target, str) else (None, 'BAD_REQUEST')


routes.post('look', lambda code, me, body: ct_db.new_look(code, me))
routes.post('night', _night, whole=False)
routes.post('pick', _pick, whole=False)
routes.post('extend', lambda code, me, body: ct_db.extend(code, me, body.get('seen')))
routes.post('vote-now', lambda code, me, body: ct_db.vote_now(code, me))
routes.post('vote', _vote)
