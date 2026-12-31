"""Online Gomoku points and ranks: every number of the ranking in one place.

Pure, like gomoku.py. A person's points are the sum of their rows in
`gomoku_scores` (gomoku_db.py) and the rank follows from the points, so
changing RANKS re-ranks everyone on the next read.
"""

WIN = 25
LOSS = 15
RANK_GAP = 1          # ranks two players may be apart for the game to count
PAIR_DAILY_MAX = 10   # games a day that count between the same two people
QUIT_MOVES = 10       # won by the opponent quitting before this many stones: no points

# (key, points needed), ascending; the first is 0 and nobody drops below it.
RANKS = (
    ('bronze', 0),
    ('silver', 100),
    ('gold', 250),
    ('platinum', 450),
    ('emerald', 700),
    ('diamond', 1000),
    ('master', 1350),
    ('king', 1750),
)


def _level(points) -> int:
    return sum(points >= needed for _, needed in RANKS) - 1


def rank_of(points) -> str:
    return RANKS[_level(points)][0]


def may_score(points, other_points, played_today) -> bool:
    return abs(_level(points) - _level(other_points)) <= RANK_GAP and played_today < PAIR_DAILY_MAX


def deltas(result, points) -> dict:
    """{username: change} for a finished game; empty when nobody won.

    Quitting early always costs the quitter, so it saves nobody from a loss,
    and pays the other nothing, so two people cannot trade instant wins.
    """
    winner, loser = result['winner'], result['loser']
    if not winner:
        return {}
    quit_early = result['reason'] != 'five' and result['moves'] < QUIT_MOVES
    return {winner: 0 if quit_early else WIN, loser: -min(LOSS, points[loser])}
