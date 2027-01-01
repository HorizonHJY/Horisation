"""
ct_db.py
Cheese Thief (奶酪大盗) — rooms, players, and what each of them may see.

  ct_rooms    — one row per room: host, status, and for the round in play the
                start time, the phase lengths, the thief, the pre-shuffled
                fallback order, the thief's pick, the two early boundaries
                and the talk time the host added. `settings_json` is what the
                host chose in the waiting room; Start copies it into the
                round, and it stays for the next one.
  ct_players  — one row per (room, person): seat number, look, dice, the one
                peek, the vote. The seat decides the order on screen; who
                inherits the room still goes by who came first.

The phase is never stored. A round is `started_at` plus the phase lengths, and
every read works out where the clock is (Backend/Service/cheese_thief.py). No
scheduler, and nobody's phone has to stay awake for the round to move on.

Every write that must happen once is a conditional UPDATE: start (status and
round), the peek, the pick and the ballot (`... IS NULL`), the early vote, the
early result and each added minute (`discuss_extra = <what the host saw>`). A repeat finds zero rows changed and is answered with what
the first one stored.

`state()` is the only way out for game data and it hands over what the viewer
may know at this second, nothing else: other people's dice, roles, picks and
votes stay here until the result.
"""

import json
import os
import random
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import (
    Column, DateTime, Float, Integer, String, Text, UniqueConstraint,
    create_engine, event, text,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from Backend.Service import cheese_thief as rules

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH  = os.path.join(BASE_DIR, '_data', 'market.db')

engine = create_engine(f'sqlite:///{DB_PATH}', echo=False, connect_args={'check_same_thread': False})
event.listen(engine, 'connect', lambda c, _: c.execute('PRAGMA journal_mode=WAL'))
Session = sessionmaker(bind=engine)
Base = declarative_base()

CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'   # no I/O/0/1
STALE_AFTER = timedelta(days=1)
LOOKS = 64            # 8 coats x 8 accessories (MouseArt.jsx): coat = look % 8
VOTE_LEAD_IN = 3.0     # seconds between the host's "vote now" and the ballot opening

_rng = random.SystemRandom()


class CTRoom(Base):
    __tablename__ = 'ct_rooms'
    code           = Column(String(8), primary_key=True)
    host           = Column(String(100), nullable=False)
    status         = Column(String(12), nullable=False, default='lobby')   # lobby|playing
    round          = Column(Integer, nullable=False, default=0)
    settings_json  = Column(Text, nullable=True)       # {hour, discuss, vote}; None = defaults
    # — the round in play —
    started_at     = Column(Float, nullable=True)      # epoch seconds
    durations_json = Column(Text, nullable=True)
    n_players      = Column(Integer, nullable=True)
    thief          = Column(String(100), nullable=True)
    fallback_json  = Column(Text, nullable=True)       # shuffled non-thieves
    pick_json      = Column(Text, nullable=True)       # the thief's own choice
    vote_at        = Column(Float, nullable=True)      # host opened the vote early
    result_at      = Column(Float, nullable=True)      # last ballot came in
    discuss_extra  = Column(Integer, nullable=False, default=0)   # seconds the host added
    created_at     = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at     = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class CTPlayer(Base):
    __tablename__ = 'ct_players'
    id           = Column(Integer, primary_key=True, autoincrement=True)
    room_code    = Column(String(8), nullable=False, index=True)
    username     = Column(String(100), nullable=False)
    display_name = Column(String(100), nullable=True)
    joined_at    = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    seat         = Column(Integer, nullable=True)      # 1 to 8
    look         = Column(Integer, nullable=True)      # 0 to LOOKS - 1
    die1         = Column(Integer, nullable=True)
    die2         = Column(Integer, nullable=True)      # four-player rounds only
    peek_target  = Column(String(100), nullable=True)
    vote         = Column(String(100), nullable=True)

    __table_args__ = (
        UniqueConstraint('room_code', 'username', name='uq_ct_player'),
    )


def init_ct_db():
    Base.metadata.create_all(engine)
    _migrate_columns()


def _migrate_columns():
    """Additive and idempotent, the same pattern as travel_db: rooms with
    people from before these columns (open during the release, or joined while
    an older version ran) get seats in the order people came in, and the mouse
    that used to follow that order."""
    with engine.begin() as conn:
        conn.execute(text('BEGIN IMMEDIATE'))   # several workers boot at once
        cols = {row[1] for row in conn.execute(text('PRAGMA table_info(ct_players)'))}
        for col in {'seat', 'look'} - cols:
            conn.execute(text(f'ALTER TABLE ct_players ADD COLUMN {col} INTEGER'))
        conn.execute(text(
            'UPDATE ct_players SET seat = (SELECT COUNT(*) FROM ct_players p '
            'WHERE p.room_code = ct_players.room_code AND '
            '(p.joined_at, p.id) <= (ct_players.joined_at, ct_players.id)) '
            'WHERE room_code IN (SELECT room_code FROM ct_players WHERE seat IS NULL)'))
        conn.execute(text(
            'UPDATE ct_players SET look = (seat - 1) % 8 * 9 '
            'WHERE room_code IN (SELECT room_code FROM ct_players WHERE look IS NULL)'))


def _now(now=None) -> float:
    return time.time() if now is None else float(now)


def _touch(s, code: str):
    s.execute(text('UPDATE ct_rooms SET updated_at = :t WHERE code = :c'),
              {'t': datetime.now(timezone.utc).replace(tzinfo=None), 'c': code})


def _dice(p) -> tuple:
    return tuple(d for d in (p.die1, p.die2) if d)


def _dice_map(players) -> dict:
    return {p.username: _dice(p) for p in players}


def _players(s, code):
    return (s.query(CTPlayer).filter_by(room_code=code)
            .order_by(CTPlayer.seat).all())


def _phase(room, now: float) -> dict:
    return rules.phase_at(room.n_players, json.loads(room.durations_json),
                          room.started_at, now, room.vote_at, room.result_at,
                          room.discuss_extra or 0)


def _settings(room) -> dict:
    try:
        stored = json.loads(room.settings_json) if room.settings_json else {}
    except ValueError:
        stored = {}
    return {**rules.default_settings(), **{k: v for k, v in stored.items() if k in rules.SETTINGS}}


def _pick(room):
    try:
        return json.loads(room.pick_json) if room.pick_json else None
    except ValueError:
        return None


def _accomplices(room, players):
    return rules.resolve_accomplices(room.n_players, _dice_map(players), room.thief,
                                     _pick(room), json.loads(room.fallback_json or '[]'))


# ── Rooms ────────────────────────────────────────────────────────────────────

def _new_code(s) -> str:
    for _ in range(20):
        code = ''.join(_rng.choice(CODE_ALPHABET) for _ in range(6))
        if not s.get(CTRoom, code):
            return code
    raise RuntimeError('Could not allocate a room code')


def purge_stale(s, now_dt=None):
    """Rooms nobody has touched for a day go when someone opens a new one."""
    cutoff = ((now_dt or datetime.now(timezone.utc)) - STALE_AFTER).replace(tzinfo=None)
    old = [r.code for r in s.query(CTRoom.code).filter(CTRoom.updated_at < cutoff).all()]
    if old:
        s.query(CTPlayer).filter(CTPlayer.room_code.in_(old)).delete(synchronize_session=False)
        s.query(CTRoom).filter(CTRoom.code.in_(old)).delete(synchronize_session=False)
    return len(old)


# A random look for :u in room :c: a coat nobody else there wears, so no two
# mice look alike, and not the look :u has now. An accessory nobody wears comes
# first: the night tiles draw no coat.
_NEW_LOOK = (
    f'(WITH RECURSIVE k(n) AS (SELECT 0 UNION ALL SELECT n + 1 FROM k WHERE n < {LOOKS - 1}) '
    'SELECT n FROM k WHERE '
    'n % 8 NOT IN (SELECT look % 8 FROM ct_players WHERE room_code = :c AND username <> :u) AND '
    'n NOT IN (SELECT look FROM ct_players WHERE room_code = :c AND username = :u) '
    'ORDER BY n / 8 IN (SELECT look / 8 FROM ct_players WHERE room_code = :c AND username <> :u), '
    'RANDOM() LIMIT 1)')


def create_room(host: str, display_name: str, now=None) -> dict:
    with Session() as s:
        purge_stale(s)
        code = _new_code(s)
        s.add(CTRoom(code=code, host=host, status='lobby'))
        s.add(CTPlayer(room_code=code, username=host, display_name=display_name, seat=1,
                       look=_rng.randrange(LOOKS)))
        s.commit()
    return state(code, host, now)


def join_room(code: str, username: str, display_name: str, now=None):
    code = (code or '').upper()
    with Session() as s:
        room = s.get(CTRoom, code)
        if not room:
            return None, 'ROOM_NOT_FOUND'
        if s.query(CTPlayer).filter_by(room_code=code, username=username).first():
            return state(code, username, now), None      # a reload, mid-round included
        if room.status != 'lobby':
            return None, 'GAME_STARTED'
        # One statement: the seat is taken only while the room is still in the
        # lobby and not full, so a join cannot slip in behind a start. The
        # number is the lowest free one.
        done = s.execute(text(
            'INSERT INTO ct_players (room_code, username, display_name, joined_at, seat, look) '
            'SELECT :c, :u, :d, :t, (SELECT MIN(f) FROM '
            '(SELECT 1 AS f UNION SELECT seat + 1 FROM ct_players WHERE room_code = :c) '
            'WHERE f NOT IN (SELECT seat FROM ct_players WHERE room_code = :c)), '
            f'{_NEW_LOOK} WHERE '
            "(SELECT status FROM ct_rooms WHERE code = :c) = 'lobby' AND "
            '(SELECT COUNT(*) FROM ct_players WHERE room_code = :c) < :cap AND '
            'NOT EXISTS (SELECT 1 FROM ct_players WHERE room_code = :c AND username = :u)'
        ), {'c': code, 'u': username, 'd': display_name, 'cap': rules.MAX_PLAYERS,
            't': datetime.now(timezone.utc).replace(tzinfo=None)})
        _touch(s, code)
        s.commit()
        if not done.rowcount:
            s.expire_all()
            if s.query(CTPlayer).filter_by(room_code=code, username=username).first():
                return state(code, username, now), None
            room = s.get(CTRoom, code)
            return None, ('GAME_STARTED' if room and room.status != 'lobby' else 'ROOM_FULL')
    return state(code, username, now), None


def leave_room(code: str, username: str) -> bool:
    """Only from the waiting room. Once a round is on, a phone that goes away
    is just a player who stopped tapping; the round carries on."""
    code = (code or '').upper()
    with Session() as s:
        room = s.get(CTRoom, code)
        if not room or room.status != 'lobby':
            return False
        gone = s.execute(text(
            'DELETE FROM ct_players WHERE room_code = :c AND username = :u AND '
            "(SELECT status FROM ct_rooms WHERE code = :c) = 'lobby'"), {'c': code, 'u': username})
        if not gone.rowcount:
            s.rollback()
            return False
        left = _players(s, code)
        if not left:
            s.delete(room)
        elif room.host == username:
            room.host = min(left, key=lambda p: (p.joined_at, p.id)).username
        s.commit()
        return True


def _refused(s, code, otherwise):
    """Why a waiting-room write matched nothing. The room may be gone by now:
    its last player can leave behind their own tap."""
    s.rollback()
    room = s.get(CTRoom, code)
    if not room:
        return 'ROOM_NOT_FOUND'
    return 'WRONG_PHASE' if room.status != 'lobby' else otherwise


def take_seat(code: str, username: str, seat, now=None):
    """Move to an empty seat while the room is waiting. Two people tapping the
    same one: one UPDATE finds it empty, the other is told it is taken."""
    code = (code or '').upper()
    if type(seat) is not int or not 1 <= seat <= rules.MAX_PLAYERS:
        return None, 'BAD_REQUEST'
    with Session() as s:
        room = s.get(CTRoom, code)
        if not room:
            return None, 'ROOM_NOT_FOUND'
        me = s.query(CTPlayer).filter_by(room_code=code, username=username).first()
        if not me:
            return None, 'NOT_IN_ROOM'
        if me.seat == seat:
            return state(code, username, now), None
        done = s.execute(text(
            'UPDATE ct_players SET seat = :n WHERE room_code = :c AND username = :u AND '
            "(SELECT status FROM ct_rooms WHERE code = :c) = 'lobby' AND "
            'NOT EXISTS (SELECT 1 FROM ct_players WHERE room_code = :c AND seat = :n)'),
            {'n': seat, 'c': code, 'u': username})
        if not done.rowcount:
            return None, _refused(s, code, 'SEAT_TAKEN')
        _touch(s, code)
        s.commit()
    return state(code, username, now), None


def new_look(code: str, username: str, now=None):
    """Roll another mouse while the room is waiting. It stays yours through
    a change of seat and the rounds that follow."""
    code = (code or '').upper()
    with Session() as s:
        room = s.get(CTRoom, code)
        if not room:
            return None, 'ROOM_NOT_FOUND'
        done = s.execute(text(
            f'UPDATE ct_players SET look = {_NEW_LOOK} WHERE room_code = :c AND username = :u AND '
            "(SELECT status FROM ct_rooms WHERE code = :c) = 'lobby'"), {'c': code, 'u': username})
        if not done.rowcount:
            return None, _refused(s, code, 'NOT_IN_ROOM')
        _touch(s, code)
        s.commit()
    return state(code, username, now), None


def kick(code: str, username: str, target, now=None):
    """The host sends someone out of the waiting room. Not a ban: the code
    still lets them back in. Already gone counts as done."""
    code = (code or '').upper()
    if not isinstance(target, str) or target == username:
        return None, 'BAD_TARGET'
    with Session() as s:
        room = s.get(CTRoom, code)
        if not room:
            return None, 'ROOM_NOT_FOUND'
        if room.host != username:
            return None, 'HOST_ONLY'
        gone = s.execute(text(
            'DELETE FROM ct_players WHERE room_code = :c AND username = :x AND EXISTS '
            "(SELECT 1 FROM ct_rooms WHERE code = :c AND status = 'lobby' AND host = :h)"),
            {'c': code, 'x': target, 'h': username})
        if not gone.rowcount:
            err = _refused(s, code, None)
            if err:
                return None, err
        else:
            _touch(s, code)
            s.commit()
    return state(code, username, now), None


# ── The round ────────────────────────────────────────────────────────────────

def set_settings(code: str, username: str, changes, now=None):
    """The host sets the pace before a round: seconds per hour, talk time,
    voting time. Waiting room only, so a round in play keeps the lengths it
    started with."""
    code = (code or '').upper()
    with Session() as s:
        room = s.get(CTRoom, code)
        if not room:
            return None, 'ROOM_NOT_FOUND'
        if room.host != username:
            return None, 'HOST_ONLY'
        if room.status != 'lobby':
            return None, 'WRONG_PHASE'
        wanted = rules.clean_settings(_settings(room), changes)
        if wanted is None:
            return None, 'BAD_SETTINGS'
        done = s.execute(text(
            "UPDATE ct_rooms SET settings_json = :j, updated_at = :u "
            "WHERE code = :c AND status = 'lobby' AND host = :h"),
            {'j': json.dumps(wanted), 'u': datetime.now(timezone.utc).replace(tzinfo=None),
             'c': code, 'h': username})
        s.commit()
        if not done.rowcount:
            return None, 'WRONG_PHASE'
    return state(code, username, now), None


def start_game(code: str, username: str, now=None):
    """Deal a round. Host only, 4 to 8 seated. A second tap (or a second
    device) finds the room already playing and gets the same round back.
    The room's settings are copied into the round here."""
    code = (code or '').upper()
    now = _now(now)
    with Session() as s:
        room = s.get(CTRoom, code)
        if not room:
            return None, 'ROOM_NOT_FOUND'
        if room.host != username:
            return None, 'HOST_ONLY'
        if room.status != 'lobby':
            return state(code, username, now), None
        players = _players(s, code)
        if len(players) < rules.MIN_PLAYERS:
            return None, 'NEED_PLAYERS'
        if len(players) > rules.MAX_PLAYERS:
            return None, 'ROOM_FULL'

        n = len(players)
        d = rules.durations(_settings(room))
        thief = _rng.choice(players).username
        fallback = [p.username for p in players if p.username != thief]
        _rng.shuffle(fallback)

        won = s.execute(text(
            "UPDATE ct_rooms SET status = 'playing', round = round + 1, started_at = :t, "
            'durations_json = :d, n_players = :n, thief = :thief, fallback_json = :fb, '
            'pick_json = NULL, vote_at = NULL, result_at = NULL, discuss_extra = 0, '
            'updated_at = :u '
            "WHERE code = :c AND status = 'lobby' AND round = :r AND "
            '(SELECT COUNT(*) FROM ct_players WHERE room_code = :c) = :n'
        ), {'t': now, 'd': json.dumps(d), 'n': n, 'thief': thief, 'fb': json.dumps(fallback),
            'u': datetime.now(timezone.utc).replace(tzinfo=None),
            'c': code, 'r': room.round})
        # Same head count is not the same people: someone may have been sent out
        # and someone else (or the same person again) let in since `players` was read.
        # By time of joining, not id: SQLite hands a deleted last id out again.
        seated = {tuple(row) for row in s.query(
            CTPlayer.username, CTPlayer.joined_at).filter_by(room_code=code)}
        if not won.rowcount or seated != {(p.username, p.joined_at) for p in players}:
            s.rollback()
            return state(code, username, now), None
        for p in players:
            p.die1 = _rng.randint(1, 6)
            p.die2 = _rng.randint(1, 6) if rules.dice_each(n) == 2 else None
            p.peek_target = None
            p.vote = None
        s.commit()
    return state(code, username, now), None


def _playing(s, code, username, now):
    """(room, players, me, phase) or an error code."""
    room = s.get(CTRoom, code)
    if not room:
        return None, 'ROOM_NOT_FOUND'
    players = _players(s, code)
    me = next((p for p in players if p.username == username), None)
    if not me:
        return None, 'NOT_IN_ROOM'
    if room.status != 'playing':
        return None, 'WRONG_PHASE'
    return (room, players, me, _phase(room, now)), None


def night_tap(code: str, username: str, hour, target, now=None):
    """The peek. Only a sleepyhead awake alone has one, and the first one is
    the only one; a repeat is answered with what the first one saw. Anybody
    else who calls this gets an empty answer and nothing changes."""
    code = (code or '').upper()
    now = _now(now)
    with Session() as s:
        got, err = _playing(s, code, username, now)
        if err:
            return None, err
        room, players, me, ph = got
        if ph['name'] != 'night' or ph['hour'] != hour:
            return None, 'WRONG_PHASE'
        dice = _dice_map(players)
        if not rules.can_peek(room.n_players, dice, room.thief, username, hour):
            return {'peek': None}, None
        if me.peek_target is None:
            if target == username or target not in dice:
                return None, 'BAD_TARGET'
            s.execute(text(
                'UPDATE ct_players SET peek_target = :t WHERE id = :id AND peek_target IS NULL'),
                {'t': target, 'id': me.id})
            _touch(s, code)
            s.commit()
            s.refresh(me)
        seen = me.peek_target
        return {'peek': {'target': seen, 'die': dice[seen][0]}}, None


def pick(code: str, username: str, targets, now=None):
    """The accomplice step. Only the thief's choice counts, and only when
    there is a choice to make; the first valid one stands."""
    code = (code or '').upper()
    now = _now(now)
    with Session() as s:
        got, err = _playing(s, code, username, now)
        if err:
            return None, err
        room, players, _me, ph = got
        if ph['name'] != 'pick':
            return None, 'WRONG_PHASE'
        dice = _dice_map(players)
        if username != room.thief or rules.picks_needed(room.n_players, dice, room.thief) == 0:
            return {'picked': None}, None
        if room.pick_json is None:
            if not rules.valid_pick(room.n_players, dice, room.thief, targets):
                return None, 'BAD_TARGET'
            s.execute(text(
                'UPDATE ct_rooms SET pick_json = :p WHERE code = :c AND round = :r AND pick_json IS NULL'),
                {'p': json.dumps(list(targets)), 'c': code, 'r': room.round})
            _touch(s, code)
            s.commit()
            s.refresh(room)
        return {'picked': _pick(room)}, None


def vote_now(code: str, username: str, now=None):
    """The host closes the talking early. The ballot opens a few seconds later
    so every phone has polled by then."""
    code = (code or '').upper()
    now = _now(now)
    with Session() as s:
        got, err = _playing(s, code, username, now)
        if err:
            return None, err
        room, _players_, _me, ph = got
        if room.host != username:
            return None, 'HOST_ONLY'
        if ph['name'] != 'discuss':
            return None, 'WRONG_PHASE'
        s.execute(text(
            'UPDATE ct_rooms SET vote_at = :t WHERE code = :c AND round = :r AND vote_at IS NULL'),
            {'t': now + VOTE_LEAD_IN, 'c': code, 'r': room.round})
        _touch(s, code)
        s.commit()
    return state(code, username, now), None


def extend(code: str, username: str, seen, now=None):
    """The host adds a minute to the talk. `seen` is the added time the host's
    phone was showing when it was tapped: the update only lands on that value,
    so a double tap or a retry adds one minute, not two."""
    code = (code or '').upper()
    now = _now(now)
    with Session() as s:
        got, err = _playing(s, code, username, now)
        if err:
            return None, err
        room, _players_, _me, ph = got
        if room.host != username:
            return None, 'HOST_ONLY'
        if ph['name'] != 'discuss' or room.vote_at is not None:
            return None, 'WRONG_PHASE'
        if isinstance(seen, bool) or not isinstance(seen, int) or seen < 0:
            return None, 'BAD_REQUEST'
        if seen == (room.discuss_extra or 0):
            if seen + rules.EXTEND_STEP > rules.EXTEND_MAX:
                return None, 'EXTEND_LIMIT'
            s.execute(text(
                'UPDATE ct_rooms SET discuss_extra = :n WHERE code = :c AND round = :r '
                'AND discuss_extra = :seen AND vote_at IS NULL'),
                {'n': seen + rules.EXTEND_STEP, 'c': code, 'r': room.round, 'seen': seen})
            _touch(s, code)
            s.commit()
    return state(code, username, now), None


def cast_vote(code: str, username: str, target, now=None):
    """One ballot each, never for yourself, the first one stands. The ballot
    that completes the set closes the vote — once, however many arrive
    together."""
    code = (code or '').upper()
    now = _now(now)
    with Session() as s:
        got, err = _playing(s, code, username, now)
        if err:
            return None, err
        room, players, me, ph = got
        if ph['name'] != 'vote':
            return None, 'WRONG_PHASE'
        if me.vote is None:
            if target == username:
                return None, 'NO_SELF_VOTE'
            if target not in {p.username for p in players}:
                return None, 'BAD_TARGET'
            s.execute(text('UPDATE ct_players SET vote = :t WHERE id = :id AND vote IS NULL'),
                      {'t': target, 'id': me.id})
            s.execute(text(
                'UPDATE ct_rooms SET result_at = :t WHERE code = :c AND round = :r '
                'AND result_at IS NULL AND '
                '(SELECT COUNT(*) FROM ct_players WHERE room_code = :c AND vote IS NULL) = 0'),
                {'t': now, 'c': code, 'r': room.round})
            _touch(s, code)
            s.commit()
    return state(code, username, now), None


def play_again(code: str, username: str, now=None):
    """Back to the waiting room with the same people; the host starts the
    next round from there. Only once the result is on the table."""
    code = (code or '').upper()
    now = _now(now)
    with Session() as s:
        room = s.get(CTRoom, code)
        if not room:
            return None, 'ROOM_NOT_FOUND'
        if room.host != username:
            return None, 'HOST_ONLY'
        if room.status == 'playing':
            if _phase(room, now)['name'] != 'result':
                return None, 'WRONG_PHASE'
            s.execute(text(
                "UPDATE ct_rooms SET status = 'lobby', updated_at = :u "
                "WHERE code = :c AND status = 'playing' AND round = :r"),
                {'u': datetime.now(timezone.utc).replace(tzinfo=None), 'c': code, 'r': room.round})
            s.commit()
    return state(code, username, now), None


# ── What one person may see ──────────────────────────────────────────────────

def _night_view(room, dice, user, hour, peek_target):
    """One hour as `user` lived it. Asleep is `{'awake': False}` and nothing else."""
    if hour not in dice[user]:
        return {'awake': False}
    t_hour = rules.thief_hour(dice[room.thief])
    cheese = rules.cheese_at(hour, t_hour)
    out = {
        'awake': True,
        'others': [u for u in rules.awake_at(dice, hour) if u != user],
        'cheese': cheese,
        'taken_by': room.thief if cheese == 'taken' else None,
        'can_peek': rules.can_peek(room.n_players, dice, room.thief, user, hour),
        'peek': None,
    }
    if out['can_peek'] and peek_target:
        out['peek'] = {'target': peek_target, 'die': dice[peek_target][0]}
    return out


def _memo(room, players, me, with_side: bool):
    """A player's own notes for the talk: their dice, what they saw each hour
    they were up, and (after the second look) their side."""
    dice = _dice_map(players)
    out = {
        'dice': list(dice[me.username]),
        'night': [dict(_night_view(room, dice, me.username, h, me.peek_target), hour=h)
                  for h in rules.wake_hours(dice[me.username])],
    }
    if with_side:
        acc, _how = _accomplices(room, players)
        out['role'] = rules.final_role(me.username, room.thief, acc)
        out['know'] = rules.knowledge(room.n_players, me.username, room.thief, acc)
    return out


def _result(room, players):
    dice = _dice_map(players)
    acc, how = _accomplices(room, players)
    t = rules.tally({p.username: p.vote for p in players}, room.thief)
    t_hour = rules.thief_hour(dice[room.thief])
    night = []
    for h in rules.HOURS:
        up = rules.awake_at(dice, h)
        peeker = next((p for p in players if p.peek_target
                       and rules.can_peek(room.n_players, dice, room.thief, p.username, h)), None)
        night.append({
            'hour': h, 'awake': up, 'cheese_taken': h == t_hour,
            'peek': ({'by': peeker.username, 'target': peeker.peek_target,
                      'die': dice[peeker.peek_target][0]} if peeker else None),
        })
    return {
        'winner': t['winner'],
        'thief': room.thief,
        'thief_hour': t_hour,
        'accomplices': acc,
        'accomplice_how': how,
        'flipped': t['flipped'],
        'total_votes': t['total'],
        'players': [{
            'username': p.username,
            'role': rules.final_role(p.username, room.thief, acc),
            'dice': list(dice[p.username]),
            'vote': p.vote,
            'votes': t['counts'].get(p.username, 0),
            'flipped': p.username in t['flipped'],
        } for p in players],
        'night': night,
    }


def state(code: str, viewer: str, now=None) -> dict | None:
    code = (code or '').upper()
    now = _now(now)
    with Session() as s:
        room = s.get(CTRoom, code)
        if not room:
            return None
        players = _players(s, code)
        me = next((p for p in players if p.username == viewer), None)
        out = {
            'code': room.code,
            'host': room.host,
            'status': room.status,
            'round': room.round,
            'now': now,
            'min_players': rules.MIN_PLAYERS,
            'max_players': rules.MAX_PLAYERS,
            'settings': _settings(room),
            'limits': rules.SETTINGS,
            'extend': {'step': rules.EXTEND_STEP, 'max': rules.EXTEND_MAX,
                       'used': (room.discuss_extra or 0) if room.status == 'playing' else 0},
            'players': [{'username': p.username, 'display_name': p.display_name or p.username,
                         'seat': p.seat, 'look': p.look, 'is_host': p.username == room.host} for p in players],
            'in_room': me is not None,
            'phase': {'name': 'lobby', 'hour': None, 'starts_at': None, 'ends_at': None},
            'config': None,
            'me': None,
            'votes_in': None,
            'result': None,
        }
        # Outsiders get the roster of a waiting room and nothing of a round.
        if room.status != 'playing' or not me:
            if room.status == 'playing':
                out['phase'] = {'name': 'playing', 'hour': None, 'starts_at': None, 'ends_at': None}
            return out

        ph = _phase(room, now)
        n = room.n_players
        dice = _dice_map(players)
        out['phase'] = ph
        out['config'] = {'n': n, 'dice_each': rules.dice_each(n),
                         'accomplice_count': rules.accomplice_count(n),
                         'durations': json.loads(room.durations_json)}
        name = ph['name']

        if name == 'role':
            out['me'] = {'role': 'thief' if viewer == room.thief else 'sleepy',
                         'dice': list(dice[viewer])}
        elif name == 'night':
            out['me'] = _night_view(room, dice, viewer, ph['hour'], me.peek_target)
        elif name == 'pick':
            need = rules.picks_needed(n, dice, room.thief) if viewer == room.thief else 0
            mine = {'choose': need, 'candidates': [], 'picked': None, 'witnesses': None}
            if viewer == room.thief:
                cands = rules.candidates(n, dice, room.thief)
                mine['candidates'] = cands if need else []
                mine['picked'] = _pick(room) if need else None
                if n == 5:
                    mine['witnesses'] = cands        # who saw the thief, if anyone
            out['me'] = mine
        elif name == 'recheck':
            acc, _how = _accomplices(room, players)
            out['me'] = {'role': rules.final_role(viewer, room.thief, acc),
                         'know': rules.knowledge(n, viewer, room.thief, acc),
                         'dice': list(dice[viewer])}
        elif name in ('discuss', 'vote'):
            out['me'] = {'memo': _memo(room, players, me, True)}
            if name == 'vote':
                out['me']['vote'] = me.vote
                out['votes_in'] = sum(1 for p in players if p.vote)
        elif name == 'result':
            out['me'] = {'memo': _memo(room, players, me, True), 'vote': me.vote}
            out['result'] = _result(room, players)
        return out
