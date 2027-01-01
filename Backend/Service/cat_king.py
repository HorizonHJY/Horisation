"""
cat_king.py
Who's the Cat King (谁是猫猫王) — the rules, as arithmetic. No Flask, no
database, no clock of its own: every function that needs the time is given it.

A match is one plain dict (`new_match`), so ck_db can keep it as JSON.

    Cards 1 to 104, each with 1 to 7 cat heads. Ten in every hand, one face up
    at the front of each of four rows; the rest sit out until the next round.
    Everybody picks a card in secret and all of them turn over together. From
    the lowest up, each card joins the row whose last card is below it and
    closest. The sixth card of a row sends the five before it, and their cat
    heads, to whoever played it. A card below every row end takes a row of its
    player's choice. Ten turns make a round. The match ends with the round in
    which someone reaches the goal; fewest cat heads is the Cat King.

Stages:  choose -> reveal -> (take -> reveal)* -> choose | round | over
`reveal` lasts as long as the cards take to walk to their rows. Every step has
the second it happens at, so a phone that comes back late draws the same table
as everyone else. A stage that ran out moves on when someone next asks: with
every phone in a pocket the table simply waits.
"""

from Backend.Service import party_settings

MIN_PLAYERS = 2
MAX_PLAYERS = 10
CARDS = range(1, 105)
ROWS = 4
ROW_MAX = 5           # a row holds five; the sixth card takes them
HAND = 10

SETTINGS = {
    'turn': {'min': 15, 'max': 60, 'step': 15, 'default': 30},    # seconds to pick a card
    'goal': {'min': 33, 'max': 99, 'step': 33, 'default': 66},    # cat heads that end the match
}

# Seconds. Phones ask once a second, so the cards turn over a beat after the
# last pick: by then every phone knows.
LEAD = 1.2            # last pick in -> cards turn over
FLIP = 1.6            # cards face up -> the first one walks
STEP = 0.9            # one card joins a row
SWEEP = 1.1           # extra when that card takes a row
TAIL = 0.8            # a last look before the next turn
TAKE = 15             # to choose a row
ROUND_PAUSE = 20      # the score between rounds
GRACE = 1.0           # a tap sent in the last second still counts
AWAY_AFTER = 2        # turns missed in a row before the others stop waiting


def heads(card: int) -> int:
    """Cat heads on a card: 55 has 7, other multiples of 11 have 5, tens 3,
    fives 2, the rest 1."""
    if card == 55:
        return 7
    if card % 11 == 0:
        return 5
    if card % 10 == 0:
        return 3
    return 2 if card % 5 == 0 else 1


def total(cards) -> int:
    return sum(heads(c) for c in cards)


def default_settings() -> dict:
    return party_settings.defaults(SETTINGS)


def row_for(rows, card) -> int | None:
    """The row whose last card is below `card` and closest; None when it is
    below them all."""
    below = [(r[-1], i) for i, r in enumerate(rows) if r[-1] < card]
    return max(below)[1] if below else None


def cheapest_row(rows) -> int:
    """Fewest cat heads; of equals the topmost."""
    return min(range(len(rows)), key=lambda i: (total(rows[i]), i))


def careful_card(rows, hand) -> int:
    """What the table plays for someone who is away: the card that costs least
    as the rows stand, and of those the one that lands closest."""
    def cost(card):
        i = row_for(rows, card)
        if i is None:
            return total(rows[cheapest_row(rows)]), card
        full = len(rows[i]) >= ROW_MAX
        return (total(rows[i]) if full else 0), card - rows[i][-1]
    return min(hand, key=lambda c: (*cost(c), c))


# ── A match ──────────────────────────────────────────────────────────────────

def new_match(users, settings, rng, now) -> dict:
    m = {
        'users': list(users), 'turn_time': settings['turn'], 'goal': settings['goal'],
        'round': 0, 'turn': 0, 'stage': None, 'starts': now, 'ends': now,
        'rows': [], 'hands': {}, 'picks': {}, 'queue': [], 'steps': [],
        'flip': None, 'round_heads': {}, 'scores': {u: 0 for u in users}, 'history': [],
        'missed': {u: 0 for u in users}, 'left': [],
    }
    _deal(m, rng, now)
    return m


def _deal(m, rng, now):
    deck = list(CARDS)
    rng.shuffle(deck)
    for u in m['users']:
        m['hands'][u] = sorted(deck.pop() for _ in range(HAND))
    m['rows'], m['steps'] = [[deck.pop()] for _ in range(ROWS)], []     # last round's steps are not for these rows
    m['round'] += 1
    m['turn'] = 0
    m['round_heads'] = {u: 0 for u in m['users']}
    _next_turn(m, now)


def _next_turn(m, now):
    m['rows'] = rows_now(m)
    m['turn'] += 1
    m['picks'], m['queue'], m['steps'] = {}, [], []
    _stage(m, 'choose', now, m['turn_time'])


def _stage(m, name, now, seconds):
    m['stage'], m['starts'], m['ends'] = name, now, (None if seconds is None else now + seconds)


def rows_now(m) -> list:
    """The rows with every step of this turn played. `m['rows']` stays as the
    turn found it, so a page can show the cards arriving."""
    rows = [list(r) for r in m['rows']]
    for st in m['steps']:
        rows[st['row']] = [st['card']] if st['took'] else rows[st['row']] + [st['card']]
    return rows


def is_away(m, user) -> bool:
    """Left the table, or let the clock run out AWAY_AFTER times in a row."""
    return user in m['left'] or m['missed'][user] >= AWAY_AFTER


def back(m, user):
    m['missed'][user] = 0
    if user in m['left']:
        m['left'].remove(user)


def taker(m) -> str | None:
    return m['queue'][0][0] if m['stage'] == 'take' else None


def pick(m, user, card, now) -> str | None:
    """Put a card face down. It can be swapped until the last one is in."""
    if m['stage'] != 'choose' or now > m['ends'] + GRACE:
        return 'WRONG_PHASE'
    if type(card) is not int or card not in m['hands'][user]:
        return 'NOT_YOUR_CARD'
    back(m, user)
    m['picks'][user] = card
    _close_if_ready(m, now)
    return None


def leave(m, user, now):
    """Away on purpose: the others need not wait for this player's turn."""
    if user not in m['left']:
        m['left'].append(user)
    if m['stage'] == 'choose':
        _close_if_ready(m, now)
    elif taker(m) == user:
        _take(m, cheapest_row(rows_now(m)), now, auto=True)


def _close_if_ready(m, now):
    """Turn the cards once everyone who is here has picked. With nobody here
    the clock runs out on its own."""
    here = [u for u in m['users'] if not is_away(m, u)]
    if here and all(u in m['picks'] for u in here):
        _reveal(m, now)


def _reveal(m, now):
    rows = m['rows']
    for u in m['users']:
        if u not in m['picks']:
            m['picks'][u] = careful_card(rows, m['hands'][u])
        m['hands'][u].remove(m['picks'][u])
    m['queue'] = sorted(([u, c] for u, c in m['picks'].items()), key=lambda p: p[1])
    m['flip'] = now + LEAD
    _place(m, now, m['flip'] + FLIP)


def _place(m, now, at):
    """Walk cards to their rows until one needs a choice or none are left."""
    while m['queue']:
        user, card = m['queue'][0]
        rows = rows_now(m)
        i = row_for(rows, card)
        if i is None:
            if is_away(m, user):
                low = cheapest_row(rows)
                at = _step(m, low, at, taken=rows[low], auto=True)
                continue
            break
        full = len(rows[i]) >= ROW_MAX
        at = _step(m, i, at, taken=rows[i] if full else [])
    _stage(m, 'reveal', now, at - now + (0 if m['queue'] else TAIL))


def _step(m, row, at, taken, auto=False) -> float:
    user, card = m['queue'].pop(0)
    m['steps'].append({'user': user, 'card': card, 'row': row, 'took': list(taken), 'at': at, 'auto': auto})
    m['round_heads'][user] += total(taken)
    return at + STEP + (SWEEP if taken else 0)


def take_row(m, user, row, now) -> str | None:
    if taker(m) != user or now > m['ends'] + GRACE:
        return 'WRONG_PHASE'
    if type(row) is not int or not 0 <= row < ROWS:
        return 'BAD_REQUEST'
    back(m, user)
    _take(m, row, now)
    return None


def _take(m, row, now, auto=False):
    at = _step(m, row, now + 0.3, taken=rows_now(m)[row], auto=auto)
    _place(m, now, at)


def advance(m, rng, now) -> bool:
    """Move on from a stage whose time is up. True when something changed."""
    moved = False
    while m['ends'] is not None and now >= m['ends'] + (GRACE if m['stage'] in ('choose', 'take') else 0):
        moved = True
        if m['stage'] == 'choose':
            for u in m['users']:
                if u not in m['picks']:
                    m['missed'][u] += 1
            _reveal(m, now)
        elif m['stage'] == 'take':
            m['missed'][taker(m)] += 1
            _take(m, cheapest_row(rows_now(m)), now, auto=True)
        elif m['stage'] == 'round':
            _deal(m, rng, now)
        elif m['queue']:
            _stage(m, 'take', now, TAKE)
            if is_away(m, taker(m)):       # left while the cards were walking
                _take(m, cheapest_row(rows_now(m)), now, auto=True)
        elif m['turn'] < HAND:
            _next_turn(m, now)
        else:
            _end_round(m, now)
    return moved


def _end_round(m, now):
    for u in m['users']:
        m['scores'][u] += m['round_heads'][u]
    m['history'].append(dict(m['round_heads']))
    if max(m['scores'].values()) >= m['goal']:
        _stage(m, 'over', now, None)
    else:
        _stage(m, 'round', now, ROUND_PAUSE)


def next_round(m, rng, now):
    if m['stage'] == 'round':
        _deal(m, rng, now)


def again_at(m) -> float | None:
    """From when anyone, not only the host, may ask for another match."""
    return m['starts'] + ROUND_PAUSE if m.get('stage') == 'over' else None


def winners(m) -> list:
    best = min(m['scores'].values())
    return [u for u in m['users'] if m['scores'][u] == best]


# ── What one player may see ──────────────────────────────────────────────────

def view(m, viewer) -> dict:
    """Hands and face-down cards of the others never leave this function: only
    that someone has picked, and after the reveal the cards of this turn."""
    choosing = m['stage'] == 'choose'
    closed = m['stage'] in ('round', 'over')        # the round is already in the score
    return {
        'phase': {'name': m['stage'], 'starts_at': m['starts'], 'ends_at': m['ends']},
        'match': {
            'round': m['round'], 'turn': m['turn'], 'turns': HAND, 'goal': m['goal'],
            'rows': m['rows'], 'steps': m['steps'],
            'plays': [] if choosing else [{'user': u, 'card': c} for u, c in
                                          sorted(m['picks'].items(), key=lambda p: p[1])],
            'flip_at': None if choosing else m['flip'],
            'taker': taker(m),
            'seats': {u: {'picked': u in m['picks'], 'away': is_away(m, u),
                          'round': m['round_heads'][u],
                          'total': m['scores'][u] + (0 if closed else m['round_heads'][u])} for u in m['users']},
            'history': m['history'],
            'winners': winners(m) if m['stage'] == 'over' else [],
            'again_at': again_at(m),
        },
        'me': {'hand': m['hands'][viewer], 'pick': m['picks'].get(viewer), 'away': is_away(m, viewer)},
    }
