"""Storage for Online Gomoku rooms: load, apply one rule, store, all in one write lock.

The rules are in Backend/Service/gomoku.py and know nothing about SQLite. A
room is one `game_rooms` row: its own columns plus `state`, a JSON object with
everything else about the game. There is no history: a new game overwrites the
last one, and an empty room is deleted. What stays of a ranked game is its
`gomoku_scores` rows, written with the move or deadline that ended it.

`game_presence` holds one row per socket that has a room open. It is a lease:
the process that owns the socket renews it, so rows left behind by a crash or
a restart run out by themselves and work with more than one worker. A player
whose last row is gone is "away"; the two-minute deadline counts from there.
"""

from contextlib import contextmanager
from datetime import datetime
import json
import time
import uuid

from sqlalchemy import BigInteger, Boolean, Column, Integer, String, func, inspect, text

from Backend.Controller.market_db import Base, GameRoom, Session, User, engine
from Backend.Service import gomoku, gomoku_rank
from Backend.Service.ai.service import BUSINESS_TZ

LEASE_MS = 45_000     # a presence row not renewed for this long is dead
MAX_NAME = 50
LEADERS = 100


class GamePresence(Base):
    __tablename__ = 'game_presence'

    sid = Column(String(64), primary_key=True)
    room_id = Column(String(36), nullable=False, index=True)
    username = Column(String(100), nullable=False)
    seen_at = Column(BigInteger, nullable=False)   # epoch ms


class GomokuScore(Base):
    """One player's side of one game that counted. The key pays a game once."""
    __tablename__ = 'gomoku_scores'

    room_id = Column(String(36), primary_key=True)
    game_no = Column(Integer, primary_key=True)
    username = Column(String(100), primary_key=True, index=True)
    opponent = Column(String(100), nullable=False)
    day = Column(String(10), nullable=False)       # business day the game started
    won = Column(Boolean, nullable=False)
    delta = Column(Integer, nullable=False)


def now_ms() -> int:
    return int(time.time() * 1000)


# ── Schema ────────────────────────────────────────────────────────────────────

_TABLES = [GameRoom.__table__, GamePresence.__table__, GomokuScore.__table__]
_ROOM_COLUMNS = (
    ('state', "TEXT NOT NULL DEFAULT '{}'"),
    ('rev', 'INTEGER NOT NULL DEFAULT 0'),
)


def _missing_room_columns(conn) -> list:
    seen = inspect(conn)
    if not all(seen.has_table(t.name) for t in _TABLES):
        return list(_ROOM_COLUMNS)
    existing = {c['name'] for c in seen.get_columns('game_rooms')}
    return [(name, ddl) for name, ddl in _ROOM_COLUMNS if name not in existing]


def init_gomoku_db():
    """Create the tables that are missing, add what an older `game_rooms` lacks. Safe to re-run.

    Everything is read again under the write lock, so workers starting together
    cannot both create a table or add a column. Rooms from before have an empty `state` and
    load as a waiting room; with nobody connected they expire on their own.
    """
    with engine.connect() as conn:
        if not _missing_room_columns(conn):
            return
    with engine.connect() as conn:
        if conn.dialect.name == 'sqlite':
            conn.exec_driver_sql('BEGIN IMMEDIATE')
        Base.metadata.create_all(conn, tables=_TABLES)
        for name, ddl in _missing_room_columns(conn):
            conn.execute(text(f'ALTER TABLE game_rooms ADD COLUMN {name} {ddl}'))
        conn.commit()


# ── Row <-> room ──────────────────────────────────────────────────────────────

@contextmanager
def _write_session():
    with Session() as s:
        s.execute(text('BEGIN IMMEDIATE'))
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise


def _load(row) -> dict:
    stored = json.loads(row.state or '{}')
    room = {**gomoku.new_state(), **stored}
    room.update(id=row.id, name=row.name, host=row.host, player2=row.player2,
                status=row.status if stored else 'waiting', rev=row.rev)
    return room


def _points(s, names) -> dict:
    total = dict(s.query(GomokuScore.username, func.sum(GomokuScore.delta))
                 .filter(GomokuScore.username.in_(names)).group_by(GomokuScore.username))
    return {u: total.get(u, 0) for u in names}


def _day(ms) -> str:
    return datetime.fromtimestamp(ms / 1000, BUSINESS_TZ).date().isoformat()


def _counts(s, room, a, b, points, at) -> bool:
    """Whether a game between these two, started at `at`, is worth points."""
    if room['mode'] != 'ranked':
        return False
    played = s.query(GomokuScore).filter_by(username=a, opponent=b, day=_day(at)).count()
    return gomoku_rank.may_score(points[a], points[b], played)


def _pay(s, room):
    """The game just ended: write its points, and into the result for everyone to see."""
    result = room['result']
    black, white = result['black'], result['white']
    points = _points(s, (black, white))
    if not result['winner'] or not _counts(s, room, black, white, points, room['started_at']):
        return
    result['points'] = gomoku_rank.deltas(result, points)
    for username, delta in result['points'].items():
        s.add(GomokuScore(room_id=room['id'], game_no=room['game_no'], username=username,
                          opponent=white if username == black else black, day=_day(room['started_at']),
                          won=username == result['winner'], delta=delta))


def _store(s, row, room):
    """Write the room back, or delete it once both seats are empty."""
    if row.status == 'playing' and room['status'] == 'finished':
        _pay(s, room)
    if not gomoku.seats(room):
        s.query(GamePresence).filter_by(room_id=row.id).delete()
        s.delete(row)
        return None
    result = room['result'] or {}
    row.host, row.player2, row.status = room['host'], room['player2'], room['status']
    row.state = json.dumps({k: room[k] for k in gomoku.new_state()})
    row.rev = room['rev'] = room['rev'] + 1
    # Readable copies of what `state` says, in the columns that always had it.
    row.board = json.dumps(gomoku.board_of(room))
    row.current_turn = gomoku.turn_of(room)
    row.winner = result.get('winner')
    row.win_cells = json.dumps(result.get('cells', []))
    return room


def _present(s, room_id) -> set:
    return {u for (u,) in s.query(GamePresence.username).filter_by(room_id=room_id)}


def _with_people(s, room, now) -> dict:
    """The room plus what only the database knows: names, ranks and who is watching."""
    result = room['result'] or {}
    names = {u for u in (*gomoku.seats(room), result.get('black'), result.get('white')) if u}
    points = _points(s, names)
    room['people'] = {
        u.username: {'display_name': u.display_name or '', 'avatar_url': u.avatar_url,
                     'points': points[u.username], 'rank': gomoku_rank.rank_of(points[u.username])}
        for u in s.query(User).filter(User.username.in_(names))}
    pair = gomoku.seats(room)
    room['counts'] = len(pair) < 2 or _counts(
        s, room, *pair, points, room['started_at'] if gomoku.is_playing(room) else now)
    room['watchers'] = len(_present(s, room['id']) - set(gomoku.seats(room)))
    return room


def public(room, now=None) -> dict:
    """What every client in the room gets; the same for players and watchers.

    Times are durations measured at `now`, never server timestamps to compare
    with a phone's own clock.
    """
    now = now_ms() if now is None else now
    playing = gomoku.is_playing(room)
    leave = room['leave']
    return {
        'id': room['id'], 'name': room['name'], 'rev': room['rev'],
        'mode': room['mode'], 'counts': room['counts'],
        'status': room['status'], 'game_no': room['game_no'],
        'host': room['host'], 'player2': room['player2'],
        'people': {u: room['people'].get(u, {'display_name': '', 'avatar_url': None})
                   for u in {*gomoku.seats(room), *(v for v in ((room['result'] or {}).get('black'),
                                                              (room['result'] or {}).get('white')) if v)}},
        'black': gomoku.black_of(room),
        'white': gomoku.other(room, gomoku.black_of(room)),
        'ready': room['ready'],
        'away': {u: max(0, since + gomoku.GRACE_MS - now) for u, since in room['away'].items()},
        'moves': room['moves'],
        'turn': gomoku.turn_of(room),
        'turn_ms': gomoku.turn_elapsed(room, now) if playing else 0,
        'used': room['used'],
        'frozen': gomoku.is_frozen(room),
        'age_ms': max(0, now - room['started_at']) if room['started_at'] else None,
        'undo_by': room['undo_by'],
        'undo_used': room['undo_used'],
        'undo_can': [u for u in gomoku.seats(room) if gomoku.can_ask_undo(room, u)],
        'leave': {'by': leave['by'], 'ms': max(0, leave['at'] - now)} if leave else None,
        'result': room['result'],
        'watchers': room['watchers'],
    }


def summary(room) -> dict:
    """One line of the lobby."""
    view = public(room)
    return {k: view[k] for k in ('id', 'name', 'mode', 'status', 'host', 'player2', 'people', 'black', 'white',
                                 'away', 'watchers')} | {'move_count': len(room['moves'])}


# ── Reads ─────────────────────────────────────────────────────────────────────

def get_room(room_id):
    with Session() as s:
        row = s.get(GameRoom, str(room_id or ''))
        return _with_people(s, _load(row), now_ms()) if row else None


def leaderboard(username) -> dict:
    """The best LEADERS people who have a game that counted, and the asker."""
    points = func.sum(GomokuScore.delta).label('points')
    wins = func.sum(GomokuScore.won, type_=Integer).label('wins')
    with Session() as s:
        found = (s.query(User.username, User.display_name, User.avatar_url, points, wins,
                         (func.count() - wins).label('losses'))
                 .join(GomokuScore, GomokuScore.username == User.username)
                 .filter(User.is_active.is_(True))
                 .group_by(User.username).order_by(points.desc(), wins.desc(), User.username).all())
        rows = [{**row._mapping, 'place': n, 'rank': gomoku_rank.rank_of(row.points)}
                for n, row in enumerate(found, 1)]
    me = next((r for r in rows if r['username'] == username),
              {'username': username, 'place': None, 'points': 0, 'rank': gomoku_rank.rank_of(0),
               'wins': 0, 'losses': 0})
    return {'rows': rows[:LEADERS], 'me': me}


def list_rooms() -> list:
    """Every room there is: waiting, playing, and finished ones someone is still in."""
    with Session() as s:
        now = now_ms()
        return [_with_people(s, _load(row), now)
                for row in s.query(GameRoom).order_by(GameRoom.created_at.desc())]


# ── Writes ────────────────────────────────────────────────────────────────────

def _settle_row(s, row, now) -> bool:
    room = _load(row)
    if not gomoku.is_due(room, now):
        return False
    gomoku.settle(room, now)
    _store(s, row, room)
    return True


def settle_room(room_id, now=None) -> bool:
    """Apply the room's passed deadlines. True when something changed."""
    now = now_ms() if now is None else now
    with _write_session() as s:
        row = s.get(GameRoom, room_id)
        return bool(row) and _settle_row(s, row, now)


@contextmanager
def _settled_first(room_id, now):
    """Passed deadlines count even if the action itself then fails; the
    error says so (`settled`), because everyone then has to see the new state."""
    settled = settle_room(str(room_id or ''), now)
    try:
        yield
    except Exception as exc:
        exc.settled = settled
        raise


def apply(room_id, rule, *args, now=None, timed=False):
    """Run one rule from Backend.Service.gomoku on a room and store the result.

    Passed deadlines are applied first, in their own transaction: an action
    that arrives after the countdown ended must not undo it, whether or not
    the sweep has been round. Returns the room, or None when it is now empty.
    """
    now = now_ms() if now is None else now
    with _settled_first(room_id, now), _write_session() as s:
        row = s.get(GameRoom, str(room_id or ''))
        if row is None:
            raise gomoku.GomokuError('GOMOKU_ROOM_GONE')
        room = _load(row)
        rule(room, *args, *((now,) if timed else ()))
        stored = _store(s, row, room)
        s.flush()
        return _with_people(s, stored, now) if stored else None


def _give_up_other_seats(s, username, keep=None) -> list:
    """One seat per person. An idle seat elsewhere is given up; a game is not."""
    changed = []
    rows = s.query(GameRoom).filter((GameRoom.host == username) | (GameRoom.player2 == username)).all()
    for row in rows:
        if row.id == keep:
            continue
        room = _load(row)
        if gomoku.is_playing(room):
            raise gomoku.GomokuError('GOMOKU_IN_ANOTHER_GAME')
        gomoku.leave(room, username, 0)
        _store(s, row, room)
        changed.append(row.id)
    return changed


def create_room(name, username, mode='casual'):
    """Returns (room id, ids of rooms the person left to open it)."""
    with _write_session() as s:
        left = _give_up_other_seats(s, username)
        room_id = str(uuid.uuid4())
        s.add(GameRoom(id=room_id, name=name[:MAX_NAME], host=username, status='waiting',
                       state=json.dumps({**gomoku.new_state(), 'mode': mode}), rev=1))
        return room_id, left


def sit(room_id, username):
    with _settled_first(room_id, now_ms()), _write_session() as s:
        row = s.get(GameRoom, str(room_id or ''))
        if row is None:
            raise gomoku.GomokuError('GOMOKU_ROOM_GONE')
        room = _load(row)
        gomoku.sit(room, username)
        left = _give_up_other_seats(s, username, keep=row.id)
        _store(s, row, room)
        return left


# ── Presence ──────────────────────────────────────────────────────────────────

def _sync_presence(s, row, now) -> bool:
    """Make `away` match the presence rows. True when a player came or went."""
    room, here = _load(row), _present(s, row.id)
    before = dict(room['away'])
    for username in gomoku.seats(room):
        (gomoku.set_back if username in here else gomoku.set_away)(room, username, now)
    if room['away'] == before:
        return False
    _store(s, row, room)
    return True


def enter(sid, room_id, username, now=None):
    """This socket shows this room now. A socket shows one room at a time."""
    now = now_ms() if now is None else now
    with _settled_first(room_id, now):
        with Session() as s:   # before letting go of the room it shows now
            if s.get(GameRoom, str(room_id or '')) is None:
                raise gomoku.GomokuError('GOMOKU_ROOM_GONE')
        left = detach(sid, now, keep=room_id)
        with _write_session() as s:
            row = s.get(GameRoom, str(room_id or ''))
            if row is None:
                raise gomoku.GomokuError('GOMOKU_ROOM_GONE')
            s.merge(GamePresence(sid=sid, room_id=row.id, username=username, seen_at=now))
            s.flush()
            _sync_presence(s, row, now)
    return left


def detach(sid, now=None, keep=None):
    """The socket is gone or shows something else. Returns the room it was on."""
    now = now_ms() if now is None else now
    with Session() as s:     # most disconnects never opened a room: no write lock
        seen = s.get(GamePresence, sid)
        if seen is None or seen.room_id == keep:
            return None
    with _write_session() as s:
        seen = s.get(GamePresence, sid)
        if seen is None:
            return None
        room_id = seen.room_id
        s.delete(seen)
        s.flush()
        row = s.get(GameRoom, room_id)
        if row is not None:
            _sync_presence(s, row, now)
        return room_id


def renew(held, now=None):
    """Extend the leases of the sockets this process holds, `{sid: (room id,
    username)}`. A lease that ran out while the socket lived is written again;
    the next sweep then finds the player present and calls them back."""
    if held:
        now = now_ms() if now is None else now
        with _write_session() as s:
            rooms = {r for (r,) in s.query(GameRoom.id)}
            for sid, (room_id, username) in held.items():
                if room_id in rooms:
                    s.merge(GamePresence(sid=sid, room_id=room_id, username=username, seen_at=now))


def sweep(now=None) -> list:
    """Drop dead leases and apply passed deadlines. Returns the rooms that changed.

    Looks first and takes the write lock only for a room that needs it, so an
    idle site does one or two small reads per round.
    """
    now = now_ms() if now is None else now
    with Session() as s:
        dead = {r for (r,) in s.query(GamePresence.room_id).filter(GamePresence.seen_at < now - LEASE_MS)}
        todo = []
        for row in s.query(GameRoom):
            room = _load(row)
            here = _present(s, row.id)
            moved = any((u in here) == (u in room['away']) for u in gomoku.seats(room))
            if row.id in dead or moved or gomoku.is_due(room, now):
                todo.append(row.id)
    changed = []
    if dead:
        with _write_session() as s:
            s.query(GamePresence).filter(GamePresence.seen_at < now - LEASE_MS).delete()
    for room_id in todo:
        with _write_session() as s:
            row = s.get(GameRoom, room_id)
            if row is None:
                continue
            synced = _sync_presence(s, row, now)
            if _settle_row(s, row, now) or synced:
                changed.append(room_id)
    return changed
