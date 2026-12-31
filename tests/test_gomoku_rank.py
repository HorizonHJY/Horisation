"""Online Gomoku points and ranks: the numbers."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Service import gomoku_rank as rank


def test_ranks_start_at_their_points():
    names = [rank.rank_of(needed) for _, needed in rank.RANKS]
    assert names == ['bronze', 'silver', 'gold', 'platinum', 'emerald', 'diamond', 'master', 'king']
    assert [rank.rank_of(needed - 1) for _, needed in rank.RANKS[1:]] == names[:-1]
    assert rank.rank_of(99_999) == 'king'


@pytest.mark.parametrize('a, b, played, ok', [
    (0, 0, 0, True), (0, 249, 0, True), (0, 250, 0, False), (250, 0, 0, False), (99, 100, 9, True), (0, 0, 10, False)])
def test_who_may_score(a, b, played, ok):
    assert rank.may_score(a, b, played) is ok


@pytest.mark.parametrize('reason, moves, loser_has, change', [
    ('five', 9, 100, (25, -15)), ('five', 9, 7, (25, -7)), ('five', 9, 0, (25, 0)),
    ('resign', 9, 100, (0, -15)), ('resign', 10, 100, (25, -15))])
def test_deltas(reason, moves, loser_has, change):
    result = {'reason': reason, 'moves': moves, 'winner': 'w', 'loser': 'l'}
    assert rank.deltas(result, {'w': 0, 'l': loser_has}) == dict(zip('wl', change))


def test_no_winner_no_points():
    assert rank.deltas({'reason': 'draw', 'moves': 225, 'winner': None, 'loser': None}, {}) == {}
