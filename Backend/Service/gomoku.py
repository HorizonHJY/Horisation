"""Online Gomoku rules: a pure state machine over one room dict.

No Flask, no database, no clock of its own: every function takes the room and
`now` (epoch milliseconds, the server's) and changes the room in place, or
raises GomokuError with a stable code and changes nothing. gomoku_db loads a
room, applies one of these inside a write transaction and stores the result.

A room has two seats, `host` and `player2`. `status` is
  waiting   nobody has played here yet, or a new opponent just sat down
  playing   a game is running
  finished  the last game is over; its board and result stay up until the
            next one starts
Waiting and finished are both "idle": people may sit, get ready, leave or be
removed without anyone losing. Black always moves first, so the colour of
move n is its parity and the board is always derived from `moves`.
"""

SIZE = 15
CELLS = SIZE * SIZE
GRACE_MS = 120_000    # a dropped player keeps the seat this long
ALONE_MS = 600_000    # alone in the room: time to send the link in another app
LEAVE_MS = 3_000      # pressing Leave in a game: time to change your mind

DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))


class GomokuError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def new_state() -> dict:
    """Everything about a room that is not one of its own columns."""
    return {
        'mode': 'casual',       # or 'ranked': set when the room is made, worth points
        'black': None,          # username playing black in the current / last game
        'next_black': None,     # set after a game, so the pair swaps colours
        'ready': [],            # usernames
        'away': {},             # username -> ms since which no connection is on the room
        'moves': [],            # [[cell index, thinking ms], ...]
        'used': {'black': 0, 'white': 0},   # thinking ms of completed turns
        'turn_started': None,   # None while the clock is stopped
        'turn_banked': 0,       # ms of this turn from before the clock was stopped
        'undo_used': [],
        'undo_by': None,        # an unanswered request
        'undo_refused_at': {},  # username -> move count when they were refused
        'leave': None,          # {'by': username, 'at': deadline ms}
        'result': None,
        'game_no': 0,
        'started_at': None,
    }


# ── Reading a room ────────────────────────────────────────────────────────────

def seats(room) -> list:
    return [u for u in (room['host'], room['player2']) if u]


def other(room, username):
    return next((u for u in seats(room) if u != username), None)


def is_playing(room) -> bool:
    return room['status'] == 'playing'


def black_of(room):
    """Who holds black: in a game, the current player; otherwise, the next one."""
    if is_playing(room):
        return room['black']
    return room['next_black'] if room['next_black'] in seats(room) else room['host']


def color_of(room, username):
    if username not in seats(room):
        return None
    return 'black' if username == black_of(room) else 'white'


def turn_color(room) -> str:
    return 'white' if len(room['moves']) % 2 else 'black'


def turn_of(room):
    if not is_playing(room):
        return None
    black = room['black']
    return black if turn_color(room) == 'black' else other(room, black)


def board_of(room) -> list:
    board = [None] * CELLS
    for n, (index, _) in enumerate(room['moves']):
        board[index] = 'white' if n % 2 else 'black'
    return board


def is_frozen(room) -> bool:
    return is_playing(room) and any(u in room['away'] for u in seats(room))


def turn_elapsed(room, now) -> int:
    started = room['turn_started']
    return room['turn_banked'] + (max(0, now - started) if started is not None else 0)


def win_line(board, index) -> list:
    """Every stone of a line of five or more through `index`, in order, or []."""
    color = board[index]
    row, col = divmod(index, SIZE)
    for dr, dc in DIRECTIONS:
        line = [index]
        for sign in (-1, 1):
            r, c = row + dr * sign, col + dc * sign
            while 0 <= r < SIZE and 0 <= c < SIZE and board[r * SIZE + c] == color:
                line.append(r * SIZE + c)
                r, c = r + dr * sign, c + dc * sign
        if len(line) >= 5:
            return sorted(line)
    return []


# ── Internals ─────────────────────────────────────────────────────────────────

def _require_seat(room, username):
    if username not in seats(room):
        raise GomokuError('GOMOKU_NOT_SEATED')


def _require_playing(room, username):
    _require_seat(room, username)
    if not is_playing(room):
        raise GomokuError('GOMOKU_NOT_PLAYING')


def _bank_turn(room, now) -> int:
    """Close the current turn: add its time to the player's total, restart the clock."""
    spent = turn_elapsed(room, now)
    room['used'][turn_color(room)] += spent
    room['turn_banked'] = 0
    room['turn_started'] = now
    return spent


def _finish(room, now, reason, winner=None, cells=()):
    black = room['black']
    white = other(room, black)
    if reason not in ('five', 'draw'):   # the last mover's turn is already closed
        _bank_turn(room, now)
    loser = other(room, winner) if winner else None
    room.update(status='finished', turn_started=None, turn_banked=0, undo_by=None, leave=None,
                ready=[], next_black=white)
    room['result'] = {
        'reason': reason, 'winner': winner, 'loser': loser,
        'black': black, 'white': white, 'moves': len(room['moves']),
        'used': dict(room['used']), 'cells': list(cells),
    }


def _vacate(room, username):
    """Empty a seat outside a game. The one who stays becomes the host."""
    if username == room['host']:
        room['host'], room['player2'] = room['player2'], None
    elif username == room['player2']:
        room['player2'] = None
    room['away'].pop(username, None)
    room['ready'] = []
    room['next_black'] = None


def _clear_game(room):
    """Forget the last game (a new opponent sat down, or a new game starts)."""
    room.update(moves=[], used={'black': 0, 'white': 0}, turn_started=None, turn_banked=0,
                undo_used=[], undo_by=None, undo_refused_at={}, leave=None, result=None,
                started_at=None)


# ── Before a game ─────────────────────────────────────────────────────────────

def sit(room, username, now):
    if username in seats(room):
        return
    if room['player2'] is not None or is_playing(room):
        raise GomokuError('GOMOKU_ROOM_FULL')
    room['player2'] = username
    room['away'] = dict.fromkeys(room['away'], now)   # company now: the shorter wait starts here
    _clear_game(room)
    room.update(status='waiting', ready=[], next_black=None)


def set_ready(room, username, ready, now):
    """Each player says so for themselves; the game starts when both have."""
    _require_seat(room, username)
    if is_playing(room):
        raise GomokuError('GOMOKU_ALREADY_PLAYING')
    room['ready'] = [u for u in room['ready'] if u != username] + ([username] if ready else [])
    both = seats(room)
    if len(both) == 2 and all(u in room['ready'] and u not in room['away'] for u in both):
        black = black_of(room)
        _clear_game(room)
        room.update(status='playing', black=black, ready=[], next_black=None,
                    game_no=room['game_no'] + 1, started_at=now, turn_started=now)


def kick(room, username):
    _require_seat(room, username)
    if room['host'] != username:
        raise GomokuError('GOMOKU_HOST_ONLY')
    if is_playing(room):
        raise GomokuError('GOMOKU_ALREADY_PLAYING')
    if room['player2'] is None:
        raise GomokuError('GOMOKU_NO_OPPONENT')
    _vacate(room, room['player2'])


# ── During a game ─────────────────────────────────────────────────────────────

def move(room, username, index, move_no, now):
    """`move_no` is how many stones the client saw; a stale click is refused."""
    _require_playing(room, username)
    if is_frozen(room):
        raise GomokuError('GOMOKU_FROZEN')
    if turn_of(room) != username:
        raise GomokuError('GOMOKU_NOT_YOUR_TURN')
    if type(index) is not int or not 0 <= index < CELLS:
        raise GomokuError('GOMOKU_BAD_CELL')
    if move_no != len(room['moves']):
        raise GomokuError('GOMOKU_STALE')
    if any(index == played for played, _ in room['moves']):
        raise GomokuError('GOMOKU_CELL_TAKEN')
    spent = _bank_turn(room, now)
    room['moves'].append([index, spent])
    room['undo_by'] = None    # playing on answers (or withdraws) an open request
    cells = win_line(board_of(room), index)
    if cells:
        _finish(room, now, 'five', winner=username, cells=cells)
    elif len(room['moves']) == CELLS:
        _finish(room, now, 'draw')


def _undo_count(room, username) -> int:
    """How many stones go back: my last one, plus the reply if there was one."""
    mine = 0 if username == room['black'] else 1
    count = 1 if (len(room['moves']) - 1) % 2 == mine else 2
    return count if len(room['moves']) >= count + mine else 0


def can_ask_undo(room, username) -> bool:
    return (is_playing(room) and username in seats(room) and not is_frozen(room)
            and username not in room['undo_used'] and room['undo_by'] is None
            and room['undo_refused_at'].get(username) != len(room['moves']) and _undo_count(room, username) > 0)


def ask_undo(room, username):
    _require_playing(room, username)
    if username in room['undo_used']:
        raise GomokuError('GOMOKU_UNDO_USED')
    if not can_ask_undo(room, username):
        raise GomokuError('GOMOKU_UNDO_UNAVAILABLE')
    room['undo_by'] = username


def answer_undo(room, username, accept, now):
    _require_playing(room, username)
    asker = room['undo_by']
    if asker is None or asker == username:
        raise GomokuError('GOMOKU_NO_UNDO_REQUEST')
    if is_frozen(room):
        raise GomokuError('GOMOKU_FROZEN')
    room['undo_by'] = None
    if not accept:
        room['undo_refused_at'][asker] = len(room['moves'])
        return
    _bank_turn(room, now)     # thinking already done stays in the totals
    del room['moves'][-_undo_count(room, asker):]
    room['undo_used'].append(asker)
    room['undo_refused_at'] = {}


def resign(room, username, now):
    _require_playing(room, username)
    _finish(room, now, 'resign', winner=other(room, username))


# ── Leaving and dropping ──────────────────────────────────────────────────────

def leave(room, username, now):
    """Idle: the seat empties at once. In a game: start the countdown."""
    _require_seat(room, username)
    if not is_playing(room):
        _vacate(room, username)
    elif room['leave'] is None:
        room['leave'] = {'by': username, 'at': now + LEAVE_MS}
    elif room['leave']['by'] != username:
        # Both are on the way out; the first one to press loses the game,
        # after which this player can simply leave.
        raise GomokuError('GOMOKU_LEAVE_PENDING')


def cancel_leave(room, username):
    _require_playing(room, username)
    if room['leave'] and room['leave']['by'] == username:
        room['leave'] = None


def set_away(room, username, now):
    """The player's last connection to the room is gone. Not a loss yet."""
    if username not in seats(room) or username in room['away']:
        return
    if is_playing(room) and not is_frozen(room):
        room['turn_banked'] = turn_elapsed(room, now)
        room['turn_started'] = None
    room['away'][username] = now
    room['ready'] = [u for u in room['ready'] if u != username]


def set_back(room, username, now):
    if room['away'].pop(username, None) is None:
        return
    if is_playing(room) and not is_frozen(room):
        room['turn_started'] = now


def away_left(room, username, now) -> int:
    """How long the seat of someone who is away is still kept."""
    return room['away'][username] + (GRACE_MS if len(seats(room)) == 2 else ALONE_MS) - now


def is_due(room, now) -> bool:
    return bool(room['leave'] and room['leave']['at'] <= now) or any(
        away_left(room, u, now) <= 0 for u in room['away'])


def settle(room, now):
    """Apply every deadline that has passed: leave countdown, then absences."""
    if room['leave'] and room['leave']['at'] <= now:
        leaver = room['leave']['by']
        _finish(room, now, 'leave', winner=other(room, leaver))
        _vacate(room, leaver)
    expired = [u for u in seats(room) if u in room['away'] and away_left(room, u, now) <= 0]
    if expired and is_playing(room):
        # Both gone (a server restart, say): nobody won.
        _finish(room, now, 'timeout', winner=None if len(expired) == 2 else other(room, expired[0]))
    for username in expired:
        _vacate(room, username)
