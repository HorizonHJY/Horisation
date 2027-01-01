"""
party_rooms.py
The waiting room every party game with seats shares: a six-character code,
numbered seats, one host, and the writes that must not race.

A game owns its two tables and its rounds. It hands both tables to PartyRooms
and gets back create, join, leave, seat, kick and reopen. The tables need:

  room    code (key), host, status ('lobby' | 'playing'), round, updated_at
  player  id, room_code, username, display_name, joined_at, seat

`fresh` adds columns a new player starts with: {column: SQL expression}, where
:c is the room and :u the player. Every write is one conditional statement, so
a join cannot slip in behind a start and two people cannot share a seat.
Errors are codes ('ROOM_FULL'); party_routes.py turns them into answers.
"""

import random
from datetime import datetime, timedelta, timezone

from sqlalchemy import text

CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'   # no I/O/0/1
STALE_AFTER = timedelta(days=1)

_rng = random.SystemRandom()


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class PartyRooms:
    def __init__(self, room, player, session, state, cap, fresh=None):
        """`session` and `state` are callables looked up on every use, so a
        test that swaps the game's database swaps this one too."""
        self.Room, self.Player = room, player
        self.session, self.state, self.cap = session, state, cap
        self.fresh = fresh or {}
        self.rooms, self.seats = room.__tablename__, player.__tablename__
        self.in_lobby = f"(SELECT status FROM {self.rooms} WHERE code = :c) = 'lobby'"

    # ── helpers a game's own writes use ──

    def players(self, s, code):
        return s.query(self.Player).filter_by(room_code=code).order_by(self.Player.seat).all()

    def touch(self, s, code):
        s.execute(text(f'UPDATE {self.rooms} SET updated_at = :t WHERE code = :c'), {'t': utcnow(), 'c': code})

    def refused(self, s, code, otherwise):
        """Why a waiting-room write matched nothing. The room may be gone by
        now: its last player can leave behind their own tap."""
        s.rollback()
        room = s.get(self.Room, code)
        if not room:
            return 'ROOM_NOT_FOUND'
        return 'WRONG_PHASE' if room.status != 'lobby' else otherwise

    def new_code(self, s) -> str:
        for _ in range(20):
            code = ''.join(_rng.choice(CODE_ALPHABET) for _ in range(6))
            if not s.get(self.Room, code):
                return code
        raise RuntimeError('Could not allocate a room code')

    def purge_stale(self, s):
        """Rooms nobody has touched for a day go when someone opens a new one."""
        old = [r.code for r in s.query(self.Room.code).filter(self.Room.updated_at < utcnow() - STALE_AFTER)]
        if old:
            s.query(self.Player).filter(self.Player.room_code.in_(old)).delete(synchronize_session=False)
            s.query(self.Room).filter(self.Room.code.in_(old)).delete(synchronize_session=False)

    # ── the waiting room ──

    def create(self, host, display_name, now=None) -> dict:
        with self.session() as s:
            self.purge_stale(s)
            code = self.new_code(s)
            s.add(self.Room(code=code, host=host, status='lobby'))
            s.flush()
            self._sit(s, code, host, display_name)
            s.commit()
        return self.state(code, host, now)

    def _sit(self, s, code, username, display_name):
        """One statement: the seat is taken only while the room is still in the
        lobby and not full. The number is the lowest free one."""
        cols = ''.join(f', {c}' for c in self.fresh)
        values = ''.join(f', {v}' for v in self.fresh.values())
        return s.execute(text(
            f'INSERT INTO {self.seats} (room_code, username, display_name, joined_at, seat{cols}) '
            f'SELECT :c, :u, :d, :t, (SELECT MIN(f) FROM '
            f'(SELECT 1 AS f UNION SELECT seat + 1 FROM {self.seats} WHERE room_code = :c) '
            f'WHERE f NOT IN (SELECT seat FROM {self.seats} WHERE room_code = :c)){values} WHERE '
            f'{self.in_lobby} AND '
            f'(SELECT COUNT(*) FROM {self.seats} WHERE room_code = :c) < :cap AND '
            f'NOT EXISTS (SELECT 1 FROM {self.seats} WHERE room_code = :c AND username = :u)'
        ), {'c': code, 'u': username, 'd': display_name, 'cap': self.cap, 't': utcnow()}).rowcount

    def join(self, code, username, display_name, now=None):
        code = (code or '').upper()
        with self.session() as s:
            def seated():
                return s.query(self.Player).filter_by(room_code=code, username=username).first()
            room = s.get(self.Room, code)
            if not room:
                return None, 'ROOM_NOT_FOUND'
            if not seated():                             # else a reload, mid-round included
                if room.status != 'lobby':
                    return None, 'GAME_STARTED'
                done = self._sit(s, code, username, display_name)
                self.touch(s, code)
                s.commit()
                if not done:
                    s.expire_all()
                    if not seated():
                        room = s.get(self.Room, code)
                        return None, ('GAME_STARTED' if room and room.status != 'lobby' else 'ROOM_FULL')
        return self.state(code, username, now), None

    def leave(self, code, username) -> bool:
        """Only from the waiting room. Once a round is on, a phone that goes
        away is a player who stopped tapping; the round carries on."""
        code = (code or '').upper()
        with self.session() as s:
            room = s.get(self.Room, code)
            if not room or room.status != 'lobby':
                return False
            gone = s.execute(text(
                f'DELETE FROM {self.seats} WHERE room_code = :c AND username = :u AND {self.in_lobby}'),
                {'c': code, 'u': username})
            if not gone.rowcount:
                s.rollback()
                return False
            left = self.players(s, code)
            if not left:
                s.delete(room)
            elif room.host == username:
                room.host = min(left, key=lambda p: (p.joined_at, p.id)).username
            s.commit()
            return True

    def take_seat(self, code, username, seat, now=None):
        """Move to an empty seat while the room is waiting. Two people tapping
        the same one: one UPDATE finds it empty, the other is told it is taken."""
        code = (code or '').upper()
        if type(seat) is not int or not 1 <= seat <= self.cap:
            return None, 'BAD_REQUEST'
        with self.session() as s:
            if not s.get(self.Room, code):
                return None, 'ROOM_NOT_FOUND'
            me = s.query(self.Player).filter_by(room_code=code, username=username).first()
            if not me:
                return None, 'NOT_IN_ROOM'
            if me.seat != seat:
                done = s.execute(text(
                    f'UPDATE {self.seats} SET seat = :n WHERE room_code = :c AND username = :u AND {self.in_lobby} '
                    f'AND NOT EXISTS (SELECT 1 FROM {self.seats} WHERE room_code = :c AND seat = :n)'),
                    {'n': seat, 'c': code, 'u': username})
                if not done.rowcount:
                    return None, self.refused(s, code, 'SEAT_TAKEN')
                self.touch(s, code)
                s.commit()
        return self.state(code, username, now), None

    def kick(self, code, username, target, now=None):
        """The host sends someone out of the waiting room. Not a ban: the code
        still lets them back in. Already gone counts as done."""
        code = (code or '').upper()
        if not isinstance(target, str) or target == username:
            return None, 'BAD_TARGET'
        with self.session() as s:
            room = s.get(self.Room, code)
            if not room:
                return None, 'ROOM_NOT_FOUND'
            if room.host != username:
                return None, 'HOST_ONLY'
            gone = s.execute(text(
                f'DELETE FROM {self.seats} WHERE room_code = :c AND username = :x AND EXISTS '
                f"(SELECT 1 FROM {self.rooms} WHERE code = :c AND status = 'lobby' AND host = :h)"),
                {'c': code, 'x': target, 'h': username})
            if gone.rowcount:
                self.touch(s, code)
                s.commit()
            else:
                err = self.refused(s, code, None)
                if err:
                    return None, err
        return self.state(code, username, now), None

    def reopen(self, code, username, finished, now=None):
        """Once more: back to the waiting room with the same people. Host only,
        and only when `finished(room)` says the result is on the table."""
        code = (code or '').upper()
        with self.session() as s:
            room = s.get(self.Room, code)
            if not room:
                return None, 'ROOM_NOT_FOUND'
            if room.host != username:
                return None, 'HOST_ONLY'
            if room.status == 'playing':
                if not finished(room):
                    return None, 'WRONG_PHASE'
                s.execute(text(
                    f"UPDATE {self.rooms} SET status = 'lobby', updated_at = :u "
                    "WHERE code = :c AND status = 'playing' AND round = :r"),
                    {'u': utcnow(), 'c': code, 'r': room.round})
                s.commit()
        return self.state(code, username, now), None

    def set_settings(self, code, username, changes, clean, now=None):
        """The host sets the pace before a round. `clean(room, changes)` gives
        the JSON to store, or None when a value is not allowed."""
        code = (code or '').upper()
        with self.session() as s:
            room = s.get(self.Room, code)
            if not room:
                return None, 'ROOM_NOT_FOUND'
            if room.host != username:
                return None, 'HOST_ONLY'
            if room.status != 'lobby':
                return None, 'WRONG_PHASE'
            wanted = clean(room, changes)
            if wanted is None:
                return None, 'BAD_SETTINGS'
            done = s.execute(text(
                f"UPDATE {self.rooms} SET settings_json = :j, updated_at = :u "
                "WHERE code = :c AND status = 'lobby' AND host = :h"),
                {'j': wanted, 'u': utcnow(), 'c': code, 'h': username})
            s.commit()
            if not done.rowcount:
                return None, 'WRONG_PHASE'
        return self.state(code, username, now), None
