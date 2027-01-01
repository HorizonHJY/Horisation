"""
ck_controller.py
Who's the Cat King (谁是猫猫王) — a card game for 2 to 10 phones.

The waiting-room routes (create, join, state, settings, seat, kick, start,
again, leave) are the ones every party game has: see party_routes.py. The
game's own moves, all under /api/cat-king/rooms/<code>:

  POST /play   {card, round, turn}   put a card face down; can be swapped until
                        all are in
  POST /take   {row, round, turn}    0 to 3, when your card is below every row
  POST /back            "I'm here again" after missed turns
  POST /next            host, between rounds: do not wait for the clock

The clock and every rule live on the server; a request outside its own stage
is answered with WRONG_PHASE.
"""

from flask import Blueprint

from Backend.Controller import ck_db
from Backend.Controller.party_routes import PartyRoutes

ck_bp = Blueprint('cat_king', __name__, url_prefix='/api/cat-king')

routes = PartyRoutes(ck_bp, ck_db, {
    'NEED_PLAYERS':  (400, 'Need at least 2 players.'),
    'NOT_YOUR_CARD': (400, 'That card is not in your hand.'),
})


def at(body):
    return [body.get('round'), body.get('turn')]


routes.post('play', lambda code, me, body: ck_db.play_card(code, me, body.get('card'), at=at(body)))
routes.post('take', lambda code, me, body: ck_db.take_row(code, me, body.get('row'), at=at(body)))
routes.post('back', lambda code, me, body: ck_db.come_back(code, me))
routes.post('next', lambda code, me, body: ck_db.next_round(code, me))
