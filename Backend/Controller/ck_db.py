"""
ck_db.py
Who's the Cat King (谁是猫猫王) — rooms, seats, and what each player may see.

  ck_rooms    — one row per room. `match_json` is the whole match as the rules
                module keeps it (Backend/Service/cat_king.py), hands included.
  ck_players  — one row per (room, person): who is here, and in which seat.
                The seat is also the cat they play (lib/catKing.js).

The waiting room is the shared one (party_rooms.py). During a match every
change goes through `_match()`: it takes SQLite's write lock first, moves the
match on if its clock ran out, then applies the one move. So ten phones
picking in the same second are simply ten moves in a row, and the turn closes
once. A read only takes the lock when there is something to move on.

`state()` is the only way out, and it hands over `cat_king.view`: other
people's hands and face-down cards stay here.
"""

import json
import os
import random
import time
from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Integer, String, Text, UniqueConstraint, create_engine, event, text
from sqlalchemy.orm import declarative_base, sessionmaker

from Backend.Controller.party_rooms import PartyRooms, utcnow
from Backend.Service import cat_king as rules

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH  = os.path.join(BASE_DIR, '_data', 'market.db')

engine = create_engine(f'sqlite:///{DB_PATH}', echo=False, connect_args={'check_same_thread': False})
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()

_rng = random.SystemRandom()


class CKRoom(Base):
    __tablename__ = 'ck_rooms'
    code          = Column(String(8), primary_key=True)
    host          = Column(String(100), nullable=False)
    status        = Column(String(12), nullable=False, default='lobby')   # lobby|playing
    round         = Column(Integer, nullable=False, default=0)            # matches started here
    settings_json = Column(Text, nullable=True)                           # {turn, goal}; None = defaults
    match_json    = Column(Text, nullable=True)
    created_at    = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at    = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class CKPlayer(Base):
    __tablename__ = 'ck_players'
    id           = Column(Integer, primary_key=True, autoincrement=True)
    room_code    = Column(String(8), nullable=False, index=True)
    username     = Column(String(100), nullable=False)
    display_name = Column(String(100), nullable=True)
    joined_at    = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    seat         = Column(Integer, nullable=True)      # 1 to 10

    __table_args__ = (
        UniqueConstraint('room_code', 'username', name='uq_ck_player'),
    )


def init_ck_db():
    Base.metadata.create_all(engine)


def _now(now=None) -> float:
    return time.time() if now is None else float(now)


def _settings(room) -> dict:
    return {**rules.default_settings(), **json.loads(room.settings_json or '{}')}


_rooms = PartyRooms(CKRoom, CKPlayer, lambda: Session(), lambda *a: state(*a), rules.MAX_PLAYERS)
create_room, take_seat, kick = _rooms.create, _rooms.take_seat, _rooms.kick


def set_settings(code, username, changes, now=None):
    def clean(room, changes):
        wanted = rules.party_settings.clean(rules.SETTINGS, _settings(room), changes)
        return wanted and json.dumps(wanted)
    return _rooms.set_settings(code, username, changes, clean, now)


# ── The match ────────────────────────────────────────────────────────────────

class Refused(Exception):
    pass


@contextmanager
def _match(code, now, username=None):
    """The room and its match under the write lock, already moved on to `now`,
    saved on the way out. A move that is not allowed raises Refused; what the
    clock did is kept even then."""
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        room = s.get(CKRoom, code)
        if not room:
            raise Refused('ROOM_NOT_FOUND')
        if username and not s.query(CKPlayer.id).filter_by(room_code=code, username=username).first():
            raise Refused('NOT_IN_ROOM')
        if room.status != 'playing':
            raise Refused('WRONG_PHASE')
        m = json.loads(room.match_json)
        rules.advance(m, _rng, now)
        refusal = None
        try:
            yield room, m
        except Refused as e:
            refusal = e
        if m['stage'] == 'over' and room.host in m['users'] and rules.is_away(m, room.host):
            here = [u for u in m['users'] if not rules.is_away(m, u)]
            room.host = here[0] if here else room.host      # someone must be able to say "once more"
        room.match_json = json.dumps(m)
        room.updated_at = utcnow()
        s.commit()
        if refusal:
            raise refusal


def _move(code, username, act, now=None, at=None):
    """Run `act(m, now)` on the match; its error code, or the new state. `at`
    is the [round, turn] the player was looking at: a tap that arrives late
    must not count for the next turn."""
    code, now = (code or '').upper(), _now(now)
    try:
        with _match(code, now, username) as (_room, m):
            err = 'WRONG_PHASE' if at and at != [m['round'], m['turn']] else act(m, now)
            if err:
                raise Refused(err)
    except Refused as e:
        return None, str(e)
    return state(code, username, now), None


def play_card(code, username, card, now=None, at=None):
    return _move(code, username, lambda m, t: rules.pick(m, username, card, t), now, at)


def take_row(code, username, row, now=None, at=None):
    return _move(code, username, lambda m, t: rules.take_row(m, username, row, t), now, at)


def come_back(code, username, now=None):
    return _move(code, username, lambda m, t: rules.back(m, username), now)


def next_round(code, username, now=None):
    """The host need not wait for the pause between rounds to run out. A tap
    that finds the cards already dealt gets that round."""
    code, now = (code or '').upper(), _now(now)
    try:
        with _match(code, now, username) as (room, m):
            if room.host != username:
                raise Refused('HOST_ONLY')
            rules.next_round(m, _rng, now)
    except Refused as e:
        return None, str(e)
    return state(code, username, now), None


def join_room(code, username, display_name, now=None):
    """Mid-match this is someone coming back to their seat, so the table waits
    for them again."""
    room, err = _rooms.join(code, username, display_name, now)
    if room and room['status'] == 'playing' and room['me']['away']:
        return come_back(code, username, now)
    return room, err


def leave_room(code, username, now=None) -> bool:
    """Out of the waiting room, or up from the table: the cards of someone who
    left are played for them, and their seat stays theirs for this match."""
    if _rooms.leave(code, username):
        return True
    return _move(code, username, lambda m, t: rules.leave(m, username, t), now)[1] is None


def start_game(code, username, now=None):
    """Deal. A second tap finds the room already playing and gets that match."""
    code, now = (code or '').upper(), _now(now)
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        room = s.get(CKRoom, code)
        if not room:
            return None, 'ROOM_NOT_FOUND'
        if room.host != username:
            return None, 'HOST_ONLY'
        if room.status == 'lobby':
            users = [p.username for p in _rooms.players(s, code)]
            if len(users) < rules.MIN_PLAYERS:
                return None, 'NEED_PLAYERS'
            room.match_json = json.dumps(rules.new_match(users, _settings(room), _rng, now))
            room.status, room.round, room.updated_at = 'playing', room.round + 1, utcnow()
            s.commit()
    return state(code, username, now), None


def play_again(code, username, now=None):
    """Back to the waiting room, without the ones who left during the match.
    When the host's phone is gone, whoever asks after a pause is the new host;
    the next one to ask finds the waiting room open."""
    def finished(room):
        return json.loads(room.match_json)['stage'] == 'over'
    def reopened():
        st = state(code, username, now)
        return st if st and st['status'] == 'lobby' and st['in_room'] else None
    code = (code or '').upper()
    if st := reopened():
        return st, None
    with Session() as s:
        room = s.get(CKRoom, code)
        m = json.loads(room.match_json) if room and room.status == 'playing' else {'left': []}
        left = m['left']
        if username in m.get('users', []) and rules.again_at(m) and _now(now) >= rules.again_at(m):
            room.host = username
            s.commit()
    out, err = _rooms.reopen(code, username, finished, now)
    if not err:
        for u in left:
            if u != username:
                _rooms.leave(code, u)
        out = state(code, username, now)
    elif err == 'HOST_ONLY' and (st := reopened()):        # someone else's tap got in between
        return st, None
    return out, err


def state(code, viewer, now=None) -> dict | None:
    code, now = (code or '').upper(), _now(now)
    with Session() as s:
        room = s.get(CKRoom, code)
        if not room:
            return None
        players = _rooms.players(s, code)
        m = json.loads(room.match_json) if room.status == 'playing' else None
        if m and rules.advance(m, _rng, now):
            s.rollback()
            try:
                with _match(code, now):
                    pass
            except Refused:
                pass                                  # someone else moved the room on
            s.expire_all()
            room = s.get(CKRoom, code)
            if not room:
                return None
            m = json.loads(room.match_json) if room.status == 'playing' else None
        in_room = any(p.username == viewer for p in players)
        return {
            'code': room.code,
            'host': room.host,
            'status': room.status,
            'round': room.round,
            'now': now,
            'min_players': rules.MIN_PLAYERS,
            'max_players': rules.MAX_PLAYERS,
            'settings': _settings(room),
            'limits': rules.SETTINGS,
            'players': [{'username': p.username, 'display_name': p.display_name or p.username,
                         'seat': p.seat, 'is_host': p.username == room.host} for p in players],
            'in_room': in_room,
            'phase': {'name': room.status, 'starts_at': None, 'ends_at': None},
            'match': None,
            'me': None,
            # Outsiders get the roster and nothing of a match.
            **(rules.view(m, viewer) if m and in_room else {}),
        }
