# Online Gomoku / 线上五子棋

Page `/fun/gomoku-online`, open to every signed-in member since 2026-12-25 (before that:
horizon, admin, svip). A visitor who is not signed in is sent to the login page. Two friends play on a bamboo board, others can watch.
No history, no points, no XP. One person can also play the computer, see below.

## A game, from the players' side

1. Create a room; someone joins from the lobby. **Both press Ready**, then the
   start banner shows and the clock runs. Black moves first.
2. You are always at the bottom, your opponent on top, each with a name and a
   stone of their colour. A watcher sees black below and white above and cannot
   touch anything.
3. Tap a crossing to pick it, then Confirm to play it. The turn is lit on the
   player's bar.
4. The clock shows this turn and each player's total. It never ends a game.
5. The result says who won and how (five, resign, left, away too long, or a
   full board = draw), the number of moves and both totals. *Play again* needs
   both to be ready again and swaps the colours. The room keeps no older game.

## Rules the server keeps

All in `Backend/Service/gomoku.py`, with the server's clock.

| Case | What happens |
|---|---|
| Undo | Once per player per game, only with the opponent's agreement. Takes back your last stone, and the reply to it if there is one. Used up only when agreed. After a refusal the one who asked can ask again once another stone is down. Time already spent stays spent |
| Resign | After a second question |
| Leave during a game | 3 s warning with *Keep playing*; then you are out and have lost. While one player's 3 s run the other cannot start leaving |
| Leave outside a game | Free. The room stays in the lobby; if the host left, the one who stayed is host. An empty room is deleted |
| Refresh, closed page, lost network, another page of the site | Not leaving: the game freezes, the seat is kept for 2 minutes (`GRACE_MS`), the opponent sees a countdown, and the lobby offers *Back to the game*. Not back in time = lost |
| Both away at the deadline | Nobody wins, the room is deleted |
| Remove a player | Host only, outside a game |
| One seat per person | Sitting down elsewhere gives up an idle seat; during a game it is refused |

A tab that dies without closing its connection (phone out of signal) is noticed
by Socket.IO's ping or the 45 s lease, so the 2 minutes can start up to about
45 s late. A page that reloads or closes is noticed at once.

## How it is built

| File | Does |
|---|---|
| `Backend/Service/gomoku.py` | The rules: a pure state machine, no Flask, no database, `now` is an argument |
| `Backend/Controller/gomoku_db.py` | Load a room, settle what is overdue, apply one rule, store; each write under `BEGIN IMMEDIATE`. Presence leases, lobby list, additive migration |
| `Backend/Controller/game_controller.py` | The socket events below and the one-second worker that settles deadlines |
| `frontend/src/pages/fun/OnlineGomoku.jsx` / `.css` | Lobby, and `?room=<id>` opens the room, so a refresh returns to it |
| `frontend/src/components/gomoku/` | `useGomoku` (socket and state), `Room`, `GomokuBoard`, `PlayerBar`, `Stone`, `Clock`, `Dialogs` |
| `frontend/src/lib/gomoku.js` | Cell names, clock text, sides, nearest crossing |
| `frontend/src/lib/gomokuArt.js` | The bamboo, tatami, walnut and the ink brush, drawn on canvas; no image files |
| `frontend/src/lib/sound.js`, `gomokuSound.js` | Synthesised sounds; `sound.js` is shared with the farm. Mute is kept per browser |

### Socket events

Client to server, each answered by an ack `{ok, code?, …}`; codes are translated
through `errors.GOMOKU_*`:
`game_join_lobby`, `game_leave_lobby`, `game_create {name}`, `game_sit`,
`game_open`, `game_close`, `game_ready {ready}`, `game_move {index, move_no}`,
`game_undo_ask`, `game_undo_answer {accept}`, `game_resign`, `game_leave`,
`game_leave_cancel`, `game_kick`. `game_leave` answers `countdown`: true when the
3 s run, false when the seat is already empty. All but the first three carry `room_id`.

Server to client: `rooms_updated` (lobby), `game_state` (the whole room, same for
everyone in it), `game_gone`. A room carries `rev`; the client drops anything
older than what it shows. Times are durations measured when the message was
built, never timestamps, so a wrong phone clock does not matter.

`friends_socket.py` still owns the only `connect` / `disconnect` handlers;
gomoku registers with `socketio_instance.on_disconnect`.

Every event checks the login again (`validate_session`, as `chat_send` does), so
an open socket stops working once the account is deactivated or suspended, or the
login has ended. The answer is `INVALID_SESSION`, and that socket lets go of its
room: a player then counts as away, with the usual two minutes. The check runs
when a socket sends something, and only that socket lets go. One that stays
silent, a second tab included, keeps receiving the room, and a player in it still
counts as present until it sends something or closes.

A room name goes through the shared `Backend/Service/content_filter.py`; a hit
answers `CONTENT_BLOCKED` and no room is made. An empty name is not checked.
Blocking someone does not affect Gomoku, and events have no rate limit; both are
Horizon's decisions (2026-12-25).

Tables: [`game_rooms`, `game_presence`](data_storage.md#table-game_rooms-online-gomoku).

The server checks that a socket is signed in, not its role: `features.js` hides
the page from vip and user, but the events themselves are open to any member, as
before.

## Playing the computer

The second button in the lobby (`?ai=easy`). The whole game runs in the browser:
no room on the server, no game event, no LLM call.

- `lib/gomokuLocal.js` keeps the room in the shape the server sends, so `Room`,
  the board, the bars, the sounds and the result are the ones above. The player
  has black in the first game and the colours swap on *Play again*. One undo per
  game, agreed at once.
- `lib/gomokuAi.js` picks the move by scoring. For every free crossing it reads
  the line through it in four directions, once with a stone of its own and once
  with one of the other side: five, open four, four or open three, down to a
  lone two. Its own shapes count full, the other side's half, and the highest
  crossing wins; equal ones are drawn at random. So it takes a win first, then
  blocks a four, then an open three. It looks no move ahead.
- `LEVELS` maps a level to its function; `?ai=<level>` accepts its keys.
- The game is kept in `sessionStorage` (`gomoku.computer.v1.<level>`): a
  refresh or a walk back to the lobby does not lose it (only the running turn's
  clock starts again), closing the tab does.

## Tests

- `tests/test_gomoku_rules.py`, `tests/test_gomoku_online.py` (real Socket.IO
  test clients, races, migration from the old table).
- `frontend/src/lib/__tests__/gomoku.test.js`; `gomokuAi.test.js` (wins, blocks,
  edges, full board, speed) and `gomokuLocal.test.js` for the computer.
- `frontend/tests/gomoku-live-check.mjs`: two players and a watcher in separate
  browser sessions against a running local server; see `frontend/tests/README.md`.
