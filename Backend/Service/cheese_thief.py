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

An advanced round (6 players and up) hides one scapegoat among the
sleepyheads. Its night is a sleepyhead's and the thief may pick it like
anybody else, but it is out for itself: turned over in the vote, it wins alone.
"""

from Backend.Service import party_settings

MIN_PLAYERS = 4
MAX_PLAYERS = 8
HOURS = (1, 2, 3, 4, 5, 6)

# Seconds. `prep` is the short lead-in after the host taps Start, so phones
# that poll every three seconds are all on the role screen when it opens.
#
# The night is led by a voice (the host's phone). Each hour is three fixed
# parts: `call` ("three o'clock mice, open your eyes"), `hour` (the time to
# look and act) and `close` ("close your eyes"). The accomplice step has the
# same three parts. An hour nobody wakes in is exactly as long as any other.
DEFAULT_DURATIONS = {
    'prep': 5, 'role': 15, 'dusk': 6, 'call': 5, 'hour': 5, 'close': 4,
    'pick': 12, 'dawn': 5, 'recheck': 8, 'discuss': 300, 'vote': 30,
}

# What the host may change in the waiting room. Defined here and nowhere
# else: the API hands this table to the page (see `limits`). `advanced` is a
# switch, 0 or 1; the others are seconds.
SETTINGS = {
    'hour':    {'min': 5,   'max': 30,  'step': 5,  'default': 5},
    'discuss': {'min': 120, 'max': 600, 'step': 60, 'default': 300},
    'vote':    {'min': 15,  'max': 60,  'step': 15, 'default': 30},
    'advanced': {'min': 0,  'max': 1,   'step': 1,  'default': 0},
}
ADVANCED_MIN = 6          # fewer people than this always play the plain game
EXTEND_STEP = 60          # one tap of "+1 minute" during the talk
EXTEND_MAX = 300          # at most this much added to one round

ACCOMPLICES = {4: 0, 5: 1, 6: 1, 7: 2, 8: 2}


def dice_each(n: int) -> int:
    return 2 if n == 4 else 1


def accomplice_count(n: int) -> int:
    return ACCOMPLICES.get(n, 0)


def default_settings() -> dict:
    return party_settings.defaults(SETTINGS)


def clean_settings(current: dict, changes) -> dict | None:
    return party_settings.clean(SETTINGS, current, changes)


def limits(n: int) -> dict:
    """SETTINGS as they stand with `n` people in the room."""
    return {**SETTINGS, 'advanced': {**SETTINGS['advanced'], 'max': int(n >= ADVANCED_MIN)}}


def durations(settings=None) -> dict:
    d = dict(DEFAULT_DURATIONS)
    for key in d:
        if settings and key in settings:
            d[key] = int(settings[key])
    return d


# ── The clock ────────────────────────────────────────────────────────────────

def schedule(n: int, d: dict) -> list[dict]:
    """The fixed part of a round as offsets from the start, in order.
    Ends with `discuss`; voting and the result hang off its end (or earlier,
    see `phase_at`). Voiced phases carry `act_start` / `act_end`: the part
    between the two calls."""
    out, t = [], 0.0

    def add(name, seconds, hour=None, voiced=False):
        nonlocal t
        seg = {'name': name, 'hour': hour, 'start': t, 'end': t + seconds}
        if voiced:
            seg['act_start'] = t + d['call']
            seg['act_end'] = t + seconds - d['close']
        out.append(seg)
        t += seconds

    add('prep', d['prep'])
    add('role', d['role'])
    add('dusk', d['dusk'])
    for h in HOURS:
        add('night', d['call'] + d['hour'] + d['close'], h, voiced=True)
    if n > 4:
        add('pick', d['call'] + d['pick'] + d['close'], voiced=True)
    add('dawn', d['dawn'])
    add('recheck', d['recheck'])
    add('discuss', d['discuss'])
    return out


def phase_at(n: int, d: dict, started_at: float, now: float,
             vote_at: float | None = None, result_at: float | None = None,
             extra: float = 0) -> dict:
    """Which phase `now` falls in. `extra` is talk time the host added;
    `vote_at` is the host starting the vote early, `result_at` the moment the
    last ballot came in; those two only ever move a boundary earlier. Returns
    absolute `starts_at` / `ends_at` (None for the result, which has no end),
    and for a voiced phase `step` (call / act / close) with the act window."""
    segs = schedule(n, d)
    discuss = segs[-1]
    vote_start = started_at + discuss['end'] + max(0, extra or 0)
    if vote_at is not None:
        vote_start = min(vote_start, max(vote_at, started_at + discuss['start']))
    vote_end = vote_start + d['vote']
    if result_at is not None:
        vote_end = min(vote_end, max(result_at, vote_start))

    def out(name, hour, start, end, seg=None, off=0.0):
        ph = {'name': name, 'hour': hour, 'starts_at': start, 'ends_at': end,
              'step': None, 'act_starts_at': None, 'act_ends_at': None}
        if seg and 'act_start' in seg:
            ph['act_starts_at'] = started_at + seg['act_start']
            ph['act_ends_at'] = started_at + seg['act_end']
            ph['step'] = ('call' if off < seg['act_start']
                          else 'act' if off < seg['act_end'] else 'close')
        return ph

    if now >= vote_end:
        return out('result', None, vote_end, None)
    if now >= vote_start:
        return out('vote', None, vote_start, vote_end)
    off = max(0.0, now - started_at)
    for s in segs:
        if s['name'] == 'discuss':
            return out('discuss', None, started_at + s['start'], vote_start)
        if off < s['end']:
            return out(s['name'], s['hour'], started_at + s['start'], started_at + s['end'], s, off)
    return out('vote', None, vote_start, vote_end)


PHASE_ORDER = ('prep', 'role', 'dusk', 'night', 'pick', 'dawn', 'recheck', 'discuss', 'vote', 'result')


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


def role_of(user: str, thief: str, accomplices=(), scapegoat: str | None = None) -> str:
    """A scapegoat the thief picked stays the scapegoat."""
    if user == thief:
        return 'thief'
    if user == scapegoat:
        return 'scapegoat'
    return 'accomplice' if user in accomplices else 'sleepy'


# ── The vote ─────────────────────────────────────────────────────────────────

def tally(votes: dict, thief: str, scapegoat: str | None = None) -> dict:
    """`votes` maps voter -> target or None (abstained).
    The most-voted are turned over, ties all together. A scapegoat among them
    wins alone, whoever else is there. Otherwise a thief among them means the
    sleepyheads win; anything else — an accomplice turned over, or no vote at
    all — is the thief's night."""
    counts: dict[str, int] = {}
    for target in votes.values():
        if target:
            counts[target] = counts.get(target, 0) + 1
    if not counts:
        return {'counts': {}, 'flipped': [], 'winner': 'thief', 'total': 0}
    top = max(counts.values())
    flipped = sorted(u for u, c in counts.items() if c == top)
    return {'counts': counts, 'flipped': flipped,
            'winner': ('scapegoat' if scapegoat in flipped
                       else 'sleepy' if thief in flipped else 'thief'),
            'total': sum(counts.values())}
