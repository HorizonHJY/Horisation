"""Online Gomoku rules, without a database: turns, clocks, undo, leaving, drops."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Backend.Service import gomoku as g

T0 = 1_000_000


def make_room(host='ann', player2='bob'):
    return {'id': 'r', 'name': 'n', 'host': host, 'player2': player2, 'status': 'waiting', 'rev': 1,
            **g.new_state()}


def start(room, now=T0):
    for user in g.seats(room):
        g.set_ready(room, user, True, now)
    return room


def play(room, cells, now=T0, step=1000):
    for index in cells:
        now += step
        g.move(room, g.turn_of(room), index, len(room['moves']), now)
    return now


def code(fn, *args):
    with pytest.raises(g.GomokuError) as e:
        fn(*args)
    return e.value.code


WIN = [0, 15, 1, 16, 2, 17, 3, 18, 4]   # black takes the top row


def test_game_starts_only_when_both_are_ready():
    room = make_room()
    g.set_ready(room, 'ann', True, T0)
    assert room['status'] == 'waiting' and room['ready'] == ['ann']
    assert code(g.move, room, 'ann', 0, 0, T0) == 'GOMOKU_NOT_PLAYING'
    g.set_ready(room, 'ann', False, T0)
    g.set_ready(room, 'bob', True, T0)
    assert room['status'] == 'waiting'
    g.set_ready(room, 'ann', True, T0)
    assert room['status'] == 'playing' and g.turn_of(room) == 'ann' and room['game_no'] == 1
    assert code(g.set_ready, room, 'ann', True, T0) == 'GOMOKU_ALREADY_PLAYING'


def test_ready_alone_or_as_a_watcher_does_not_start():
    room = make_room(player2=None)
    g.set_ready(room, 'ann', True, T0)
    assert room['status'] == 'waiting'
    assert code(g.set_ready, room, 'eve', True, T0) == 'GOMOKU_NOT_SEATED'
    g.sit(room, 'bob', T0)
    assert room['ready'] == [], 'a new opponent means getting ready again'


def test_an_absent_player_cannot_be_started_on():
    room = make_room()
    g.set_ready(room, 'bob', True, T0)
    g.set_away(room, 'bob', T0)
    g.set_ready(room, 'ann', True, T0)
    assert room['status'] == 'waiting' and room['ready'] == ['ann']


@pytest.mark.parametrize('args,expected', [
    (('bob', 0, 0), 'GOMOKU_NOT_YOUR_TURN'), (('eve', 0, 0), 'GOMOKU_NOT_SEATED'),
    (('ann', 225, 0), 'GOMOKU_BAD_CELL'), (('ann', -1, 0), 'GOMOKU_BAD_CELL'),
    (('ann', '7', 0), 'GOMOKU_BAD_CELL'), (('ann', True, 0), 'GOMOKU_BAD_CELL'),
    (('ann', None, 0), 'GOMOKU_BAD_CELL'), (('ann', 0, 3), 'GOMOKU_STALE'), (('ann', 0, None), 'GOMOKU_STALE'),
])
def test_refused_moves_change_nothing(args, expected):
    room = start(make_room())
    assert code(g.move, room, *args, T0) == expected
    assert room['moves'] == []


def test_taken_cell_is_refused():
    room = start(make_room())
    now = play(room, [7])
    assert code(g.move, room, 'bob', 7, 1, now) == 'GOMOKU_CELL_TAKEN'


@pytest.mark.parametrize('line', [
    [0, 1, 2, 3, 4], [0, 15, 30, 45, 60], [0, 16, 32, 48, 64], [14, 28, 42, 56, 70],
    [220, 221, 222, 223, 224], [0, 1, 2, 3, 4, 5]])
def test_five_or_more_wins_in_every_direction(line):
    board = [None] * g.CELLS
    for i in line:
        board[i] = 'black'
    assert g.win_line(board, line[2]) == line


def test_a_line_does_not_wrap_around_the_edge():
    board = [None] * g.CELLS
    for i in (12, 13, 14, 15, 16):
        board[i] = 'white'
    assert g.win_line(board, 14) == []


def test_win_result_and_colour_swap_for_the_rematch():
    room = start(make_room())
    now = play(room, WIN)
    result = room['result']
    assert room['status'] == 'finished' and g.turn_of(room) is None
    assert (result['reason'], result['winner'], result['loser'], result['moves']) == ('five', 'ann', 'bob', 9)
    assert result['cells'] == [0, 1, 2, 3, 4] and result['used'] == {'black': 5000, 'white': 4000}
    assert g.black_of(room) == 'bob', 'the pair swaps colours'
    assert code(g.move, room, 'bob', 200, 9, now) == 'GOMOKU_NOT_PLAYING'
    g.set_ready(room, 'ann', True, now)
    assert room['result'] is not None, 'the result stays until the next game starts'
    g.set_ready(room, 'bob', True, now)
    assert room['status'] == 'playing' and room['result'] is None and room['moves'] == []
    assert g.turn_of(room) == 'bob' and room['game_no'] == 2 and room['used'] == {'black': 0, 'white': 0}
    play(room, WIN, now)
    assert g.black_of(room) == 'ann', 'and swaps back'


def test_full_board_is_a_draw():
    room = start(make_room())
    # Pairs of stones, shifted by two on every second row: no five anywhere.
    colour = lambda r, c: ((c + 2 * (r % 2)) % 4) // 2
    black = [r * 15 + c for r in range(15) for c in range(15) if colour(r, c) == 0]
    white = [r * 15 + c for r in range(15) for c in range(15) if colour(r, c) == 1]
    while len(black) < 113:
        black.append(white.pop())
    while len(black) > 113:
        white.append(black.pop())
    for n in range(225):
        g.move(room, g.turn_of(room), (white if n % 2 else black)[n // 2], n, T0 + n)
    assert room['status'] == 'finished'
    assert room['result']['reason'] == 'draw' and room['result']['winner'] is None


def test_clock_uses_server_time_and_keeps_every_turn():
    room = start(make_room())
    g.move(room, 'ann', 0, 0, T0 + 4200)
    assert room['moves'] == [[0, 4200]] and room['used']['black'] == 4200
    assert g.turn_elapsed(room, T0 + 5000) == 800


def test_undo_takes_back_one_stone_before_the_reply():
    room = start(make_room())
    now = play(room, [0, 15, 1])            # ann just played, bob to move
    g.ask_undo(room, 'ann')
    assert code(g.answer_undo, room, 'ann', True, now) == 'GOMOKU_NO_UNDO_REQUEST'
    g.answer_undo(room, 'bob', True, now)
    assert [i for i, _ in room['moves']] == [0, 15] and g.turn_of(room) == 'ann'
    assert code(g.ask_undo, room, 'ann') == 'GOMOKU_UNDO_USED'


def test_undo_takes_the_reply_back_too():
    room = start(make_room())
    now = play(room, [0, 15, 1, 16])        # bob replied, ann to move
    g.ask_undo(room, 'ann')
    g.answer_undo(room, 'bob', True, now + 700)
    assert [i for i, _ in room['moves']] == [0, 15] and g.turn_of(room) == 'ann'
    assert room['used'] == {'black': 2700, 'white': 2000}, 'time already spent is not refunded'
    now = play(room, [2], now + 700)
    g.ask_undo(room, 'bob')                 # each player has their own
    g.answer_undo(room, 'ann', True, now)
    assert [i for i, _ in room['moves']] == [0] and g.turn_of(room) == 'bob'


def test_undo_needs_a_stone_of_your_own():
    room = start(make_room())
    assert code(g.ask_undo, room, 'ann') == 'GOMOKU_UNDO_UNAVAILABLE'
    play(room, [0])
    assert code(g.ask_undo, room, 'bob') == 'GOMOKU_UNDO_UNAVAILABLE'
    assert g.can_ask_undo(room, 'ann')


def test_refused_undo_is_not_used_up_but_cannot_be_repeated_at_once():
    room = start(make_room())
    now = play(room, [0])
    g.ask_undo(room, 'ann')
    g.answer_undo(room, 'bob', False, now)
    assert room['undo_used'] == [] and len(room['moves']) == 1
    assert code(g.ask_undo, room, 'ann') == 'GOMOKU_UNDO_UNAVAILABLE'
    now = play(room, [15], now)
    g.ask_undo(room, 'ann')
    g.answer_undo(room, 'bob', False, now)
    assert g.can_ask_undo(room, 'bob')           # being refused concerns only the one who asked
    play(room, [1], now)
    g.ask_undo(room, 'ann')
    assert room['undo_by'] == 'ann'


def test_playing_on_closes_an_open_request():
    room = start(make_room())
    now = play(room, [0])
    g.ask_undo(room, 'ann')
    g.move(room, 'bob', 15, 1, now)
    assert room['undo_by'] is None and room['undo_used'] == []
    assert code(g.answer_undo, room, 'bob', True, now) == 'GOMOKU_NO_UNDO_REQUEST'


def test_resign():
    room = start(make_room())
    play(room, [0])
    g.resign(room, 'ann', T0 + 9000)
    assert room['result']['reason'] == 'resign' and room['result']['winner'] == 'bob'
    assert room['result']['used'] == {'black': 1000, 'white': 8000}
    assert g.seats(room) == ['ann', 'bob']


def test_leaving_a_game_counts_down_then_loses():
    room = start(make_room())
    g.leave(room, 'ann', T0)
    g.leave(room, 'ann', T0 + 2000)
    assert room['leave'] == {'by': 'ann', 'at': T0 + 3000}, 'pressing again does not extend it'
    g.settle(room, T0 + 2999)
    assert room['status'] == 'playing'
    g.settle(room, T0 + 3000)
    assert (room['result']['reason'], room['result']['winner']) == ('leave', 'bob')
    assert room['host'] == 'bob' and room['player2'] is None, 'the one who stays owns the room'
    assert room['status'] == 'finished'


def test_leave_can_be_cancelled_by_the_leaver_only():
    room = start(make_room())
    g.leave(room, 'ann', T0)
    g.cancel_leave(room, 'bob')
    assert room['leave'] and code(g.leave, room, 'bob', T0) == 'GOMOKU_LEAVE_PENDING'
    g.cancel_leave(room, 'ann')
    g.settle(room, T0 + 60_000)
    assert room['status'] == 'playing'


def test_dropping_during_the_leave_countdown_does_not_save_the_game():
    room = start(make_room())
    g.leave(room, 'bob', T0)
    g.set_away(room, 'bob', T0 + 500)
    g.settle(room, T0 + 3000)
    assert room['result']['reason'] == 'leave' and room['result']['loser'] == 'bob'
    assert room['host'] == 'ann' and room['player2'] is None and room['away'] == {}


def test_leaving_outside_a_game_is_not_a_loss():
    room = make_room()
    g.leave(room, 'ann', T0)
    assert room['result'] is None and room['host'] == 'bob' and room['status'] == 'waiting'
    g.leave(room, 'bob', T0)
    assert g.seats(room) == []


def test_drop_freezes_the_game_and_the_clock():
    room = start(make_room())
    g.set_away(room, 'bob', T0 + 2000)
    assert g.is_frozen(room)
    assert code(g.move, room, 'ann', 0, 0, T0 + 3000) == 'GOMOKU_FROZEN'
    assert g.turn_elapsed(room, T0 + 60_000) == 2000
    g.settle(room, T0 + 2000 + g.GRACE_MS - 1)
    assert room['status'] == 'playing'
    g.set_back(room, 'bob', T0 + 60_000)
    assert g.turn_elapsed(room, T0 + 61_000) == 3000
    g.move(room, 'ann', 0, 0, T0 + 61_000)
    assert room['moves'] == [[0, 3000]]


def test_clock_waits_for_both_players():
    room = start(make_room())
    g.set_away(room, 'ann', T0 + 1000)
    g.set_away(room, 'bob', T0 + 2000)
    g.set_back(room, 'ann', T0 + 5000)
    assert g.is_frozen(room) and g.turn_elapsed(room, T0 + 9000) == 1000
    g.set_back(room, 'bob', T0 + 9000)
    assert g.turn_elapsed(room, T0 + 9500) == 1500


def test_two_minutes_away_loses_and_the_seat_opens():
    room = start(make_room())
    g.set_away(room, 'ann', T0)
    g.settle(room, T0 + g.GRACE_MS)
    assert (room['result']['reason'], room['result']['winner']) == ('timeout', 'bob')
    assert room['host'] == 'bob' and room['player2'] is None


def test_the_first_to_run_out_loses_even_if_the_other_dropped_later():
    room = start(make_room())
    g.set_away(room, 'ann', T0)
    g.set_away(room, 'bob', T0 + 5000)
    g.settle(room, T0 + g.GRACE_MS)
    assert room['result']['winner'] == 'bob' and g.seats(room) == ['bob']
    g.set_back(room, 'bob', T0 + g.GRACE_MS + 100)
    assert room['away'] == {}


def test_both_gone_together_is_nobodys_win_and_empties_the_room():
    room = start(make_room())
    g.set_away(room, 'ann', T0)
    g.set_away(room, 'bob', T0)
    g.settle(room, T0 + g.GRACE_MS)
    assert room['result']['winner'] is None and g.seats(room) == []


def test_new_opponent_after_a_game_starts_clean():
    room = start(make_room())
    now = play(room, WIN)
    g.leave(room, 'ann', now)
    assert room['status'] == 'finished' and room['result'], 'the one who stays still sees the result'
    g.sit(room, 'eve', T0)
    assert room['status'] == 'waiting' and room['result'] is None and room['moves'] == []
    assert g.black_of(room) == 'bob'
    assert code(g.sit, room, 'zed', T0) == 'GOMOKU_ROOM_FULL'


def test_alone_the_seat_is_kept_long_enough_to_send_the_link():
    room = make_room()
    g.leave(room, 'bob', T0)
    g.set_away(room, 'ann', T0)
    g.settle(room, T0 + g.ALONE_MS - 1)
    assert g.seats(room) == ['ann']
    g.sit(room, 'eve', T0 + g.ALONE_MS - 1)   # with company the shorter wait starts, from now
    assert g.away_left(room, 'ann', T0 + g.ALONE_MS) == g.GRACE_MS - 1
    g.settle(room, T0 + g.ALONE_MS)
    assert g.seats(room) == ['ann', 'eve']
    g.settle(room, T0 + g.ALONE_MS + g.GRACE_MS)
    assert g.seats(room) == ['eve']


def test_kick_rules():
    room = make_room()
    assert code(g.kick, room, 'bob') == 'GOMOKU_HOST_ONLY'
    g.kick(room, 'ann')
    assert room['player2'] is None
    assert code(g.kick, room, 'ann') == 'GOMOKU_NO_OPPONENT'
    room = start(make_room())
    assert code(g.kick, room, 'ann') == 'GOMOKU_ALREADY_PLAYING'
