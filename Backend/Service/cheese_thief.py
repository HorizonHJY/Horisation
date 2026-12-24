"""
cheese_thief.py
Cheese Thief (奶酪大盗) — the rules, as arithmetic. No Flask, no database.

Everything a round needs is decided by three things: the deal (who is the
thief, everybody's dice, a pre-shuffled fallback order), what people did (one
peek, the thief's pick, the votes) and the clock. Nothing here writes; ct_db
stores those three and asks this module what they mean right now.

    4 players   two dice each, no peeking, no accomplice
    5 players   a sleepyhead awake in the thief's hour becomes the accomplice
                (the thief picks one when there are several; none if nobody saw)
    6 players   the thief picks 1; they know each other
    7 players   the thief picks 2; the two know each other, not the thief
    8 players   the thief picks 2; all three know each other
"""

MIN_PLAYERS = 4
MAX_PLAYERS = 8
HOURS = (1, 2, 3, 4, 5, 6)

# Seconds. `prep` is the short lead-in after the host taps Start, so phones
# that poll every three seconds are all on the role screen when it opens.
DEFAULT_DURATIONS = {
    'prep': 5, 'role': 15, 'hour': 10, 'pick': 12, 'recheck': 8,
    'discuss': 180, 'vote': 30,
}
DISCUSS_MIN, DISCUSS_MAX = 60, 600

ACCOMPLICES = {4: 0, 5: 1, 6: 1, 7: 2, 8: 2}


def dice_each(n: int) -> int:
    return 2 if n == 4 else 1


def accomplice_count(n: int) -> int:
    return ACCOMPLICES.get(n, 0)


def durations(discuss_seconds=None) -> dict:
    d = dict(DEFAULT_DURATIONS)
    if discuss_seconds is not None:
        d['discuss'] = max(DISCUSS_MIN, min(DISCUSS_MAX, int(discuss_seconds)))
    return d


# ── The clock ────────────────────────────────────────────────────────────────

def schedule(n: int, d: dict) -> list[dict]:
    """The fixed part of a round as offsets from the start, in order.
    Ends with `discuss`; voting and the result hang off its end (or earlier,
    see `phase_at`)."""
    out, t = [], 0.0

    def add(name, seconds, hour=None):
        nonlocal t
        out.append({'name': name, 'hour': hour, 'start': t, 'end': t + seconds})
        t += seconds

    add('prep', d['prep'])
    add('role', d['role'])
    for h in HOURS:
        add('night', d['hour'], h)
    if n > 4:
        add('pick', d['pick'])
    add('recheck', d['recheck'])
    add('discuss', d['discuss'])
    return out


def phase_at(n: int, d: dict, started_at: float, now: float,
             vote_at: float | None = None, result_at: float | None = None) -> dict:
    """Which phase `now` falls in. `vote_at` is the host starting the vote
    early, `result_at` the moment the last ballot came in; both only ever move
    a boundary earlier. Returns absolute `starts_at` / `ends_at` (None for the
    result, which has no end)."""
    segs = schedule(n, d)
    discuss = segs[-1]
    vote_start = started_at + discuss['end']
    if vote_at is not None:
        vote_start = min(vote_start, max(vote_at, started_at + discuss['start']))
    vote_end = vote_start + d['vote']
    if result_at is not None:
        vote_end = min(vote_end, max(result_at, vote_start))

    if now >= vote_end:
        return {'name': 'result', 'hour': None, 'starts_at': vote_end, 'ends_at': None}
    if now >= vote_start:
        return {'name': 'vote', 'hour': None, 'starts_at': vote_start, 'ends_at': vote_end}
    off = max(0.0, now - started_at)
    for s in segs:
        if off < s['end']:
            end = vote_start if s['name'] == 'discuss' else started_at + s['end']
            return {'name': s['name'], 'hour': s['hour'],
                    'starts_at': started_at + s['start'], 'ends_at': end}
    return {'name': 'vote', 'hour': None, 'starts_at': vote_start, 'ends_at': vote_end}


PHASE_ORDER = ('prep', 'role', 'night', 'pick', 'recheck', 'discuss', 'vote', 'result')


def reached(phase_name: str, target: str) -> bool:
    return PHASE_ORDER.index(phase_name) >= PHASE_ORDER.index(target)


# ── The night ────────────────────────────────────────────────────────────────
# `dice` maps username -> tuple of that person's dice.

def wake_hours(dice) -> list[int]:
    return sorted(set(dice))


def thief_hour(dice) -> int:
    """The thief takes the cheese the first time they wake."""
    return min(dice)


def awake_at(dice: dict, hour: int) -> list[str]:
    return [u for u, ds in dice.items() if hour in ds]


def cheese_at(hour: int, t_hour: int) -> str:
    """What someone awake at `hour` finds on the table."""
    if hour < t_hour:
        return 'here'
    return 'taken' if hour == t_hour else 'gone'


def can_peek(n: int, dice: dict, thief: str, user: str, hour: int) -> bool:
    """Only a sleepyhead who is awake alone may look at one die. Never with
    four players (two dice each), never the thief."""
    if n == 4 or user == thief:
        return False
    return awake_at(dice, hour) == [user]


# ── Accomplices ──────────────────────────────────────────────────────────────

def candidates(n: int, dice: dict, thief: str) -> list[str]:
    """Who the thief may end up with. Five players: the sleepyheads who were
    awake when the cheese went. Six and up: anybody else."""
    if n <= 4:
        return []
    if n == 5:
        h = thief_hour(dice[thief])
        return [u for u in awake_at(dice, h) if u != thief]
    return [u for u in dice if u != thief]


def picks_needed(n: int, dice: dict, thief: str) -> int:
    """How many names the thief actually has to choose. With five players a
    single witness (or none) leaves nothing to decide."""
    c = candidates(n, dice, thief)
    k = accomplice_count(n)
    if n == 5:
        return 1 if len(c) > 1 else 0
    return min(k, len(c))


def valid_pick(n: int, dice: dict, thief: str, pick) -> bool:
    need = picks_needed(n, dice, thief)
    if need == 0 or not isinstance(pick, (list, tuple)):
        return False
    c = candidates(n, dice, thief)
    return len(pick) == need and len(set(pick)) == need and all(p in c for p in pick)


def resolve_accomplices(n: int, dice: dict, thief: str, pick, fallback) -> tuple[list[str], str]:
    """(accomplices, how). `how` is none / witness / chosen / random.
    `fallback` is the order shuffled at the deal: when the thief let the time
    run out, the first eligible names in it are taken — so the "random" answer
    is fixed from the start and every read gives the same one."""
    c = candidates(n, dice, thief)
    need = picks_needed(n, dice, thief)
    if not c:
        return [], 'none'
    if need == 0:
        return list(c), 'witness'
    if valid_pick(n, dice, thief, pick):
        return list(pick), 'chosen'
    order = [u for u in (fallback or []) if u in c] + [u for u in c if u not in (fallback or [])]
    return order[:need], 'random'


def knowledge(n: int, user: str, thief: str, accomplices: list[str]) -> dict:
    """What `user` is told about the thief's side at the second look.
    {'thief': name|None, 'accomplices': [names other than user]}"""
    if user == thief:
        return {'thief': None, 'accomplices': list(accomplices)}
    if user not in accomplices:
        return {'thief': None, 'accomplices': []}
    others = [a for a in accomplices if a != user]
    if n == 7:                       # the two know each other, not the thief
        return {'thief': None, 'accomplices': others}
    return {'thief': thief, 'accomplices': others}


def final_role(user: str, thief: str, accomplices: list[str]) -> str:
    if user == thief:
        return 'thief'
    return 'accomplice' if user in accomplices else 'sleepy'


# ── The vote ─────────────────────────────────────────────────────────────────

def tally(votes: dict, thief: str) -> dict:
    """`votes` maps voter -> target or None (abstained).
    The most-voted are turned over, ties all together. A thief among them means
    the sleepyheads win; anything else — an accomplice turned over, or no vote
    at all — is the thief's night."""
    counts: dict[str, int] = {}
    for target in votes.values():
        if target:
            counts[target] = counts.get(target, 0) + 1
    if not counts:
        return {'counts': {}, 'flipped': [], 'winner': 'thief', 'total': 0}
    top = max(counts.values())
    flipped = sorted(u for u, c in counts.items() if c == top)
    return {'counts': counts, 'flipped': flipped,
            'winner': 'sleepy' if thief in flipped else 'thief',
            'total': sum(counts.values())}
