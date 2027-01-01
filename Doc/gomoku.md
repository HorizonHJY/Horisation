# Online Gomoku / 线上五子棋

Page `/fun/gomoku-online`, open to every signed-in member since 2026-12-25 (before that:
horizon, admin, svip). A visitor who is not signed in is sent to the login page
and comes back to the same address, a shared room included, after signing in or up. Two friends play on a bamboo board, others can watch.
No history, no XP. A ranked game is worth points, see below. One person can also play the computer, see below.

## A game, from the players' side

1. Create a room, *Ranked* or *Casual*; someone joins from the lobby
   from the card that *Invite friends* puts in a friend's chat,
   or from the link that *Share room* gives while the seat is free. **Both press Ready**, then the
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
| Refresh, closed page, lost network, another page of the site | Not leaving: the game freezes, the seat is kept for 2 minutes (`GRACE_MS`), the opponent sees a countdown, and the lobby offers *Back to the game*. Not back in time = lost. Someone alone in a room has 10 minutes (`ALONE_MS`): sharing the link means going to another app; the 2 minutes start when somebody sits down |
| Both away at the deadline | Nobody wins, the room is deleted |
| Remove a player | Host only, outside a game |
| One seat per person | Sitting down elsewhere gives up an idle seat; during a game it is refused |

A tab that dies without closing its connection (phone out of signal) is noticed
by Socket.IO's ping or the 45 s lease, so the 2 minutes can start up to about
45 s late. A page that reloads or closes is noticed at once.

## Points and ranks

Since 2026-12-30. The numbers are all in `Backend/Service/gomoku_rank.py`.

| Rule | Value |
|---|---|
| A win / a loss | +25 / -15; everyone starts at 0 and nobody drops below it |
| Ranks, by points | bronze 0, silver 100, gold 250, platinum 450, emerald 700, diamond 1000, master 1350, king 1750 (*Challenger* in English). A rank can be lost again |
| Which games count | Ranked rooms only, between players of the same or neighbouring ranks, at most 10 games a day for the same two people (Chicago date on which the game started). Anything else can still be played; the page says *No points* |
| Resign, leaving, away too long | A loss like any other. With fewer than 10 stones on the board the one who stayed gets 0, so two people cannot trade instant wins |
| Draw, both away | No points, not one of the 10 |
| A deleted account | Its points go with it |
| Casual rooms, the computer | Never |

A room is casual unless `game_create` says `mode: 'ranked'`, so a page from
before this, or a room that was open during the release, never scores by surprise.
The type cannot be changed later.

The points of a game are written by `gomoku_db._store`, in the transaction that
turns the room from playing to finished, whatever ended it. The key of
`gomoku_scores` is (room, game number, player), so a game cannot pay twice. A
person's points are the sum of their rows and the rank follows from the points:
nothing else is stored, and changing a threshold re-ranks everyone.

`GET /api/game/leaderboard` (sign-in required) answers the first 100 people with
a game that counted, most points first, then most wins, and `me`. Deleted and
deactivated accounts are left out.

## How it is built

| File | Does |
|---|---|
| `Backend/Service/gomoku.py` | The rules: a pure state machine, no Flask, no database, `now` is an argument |
| `Backend/Service/gomoku_rank.py` | Points, ranks and which game counts: numbers and four small functions |
| `Backend/Controller/gomoku_db.py` | Load a room, settle what is overdue, apply one rule, store and pay; each write under `BEGIN IMMEDIATE`. Presence leases, lobby list, leaderboard, additive migration |
| `Backend/Controller/game_controller.py` | The socket events below, the leaderboard route and the one-second worker that settles deadlines |
| `frontend/src/pages/fun/OnlineGomoku.jsx` / `.css` | Lobby and leaderboard (`?tab=ranks`); `?room=<id>` opens the room, so a refresh returns to it, and it is what *Share room* shares: whoever opens it watches, with *Join* while a seat is free |
| `frontend/src/components/gomoku/` | `useGomoku` (socket and state), `Room`, `GomokuBoard`, `PlayerBar`, `Stone`, `Clock`, `Dialogs`, `Rank` (the rank stones, drawn as SVG), `Leaderboard` |
| `frontend/src/lib/gomoku.js` | Cell names, clock text, sides, nearest crossing |
| `frontend/src/lib/bgm.js`, `assets/gomoku-bgm.mp3` | The music of a room, from the first tap on; it follows the mute button |
| `frontend/src/lib/gomokuArt.js` | The bamboo, tatami, walnut and the ink brush, drawn on canvas; no image files |
| `frontend/src/lib/sound.js`, `gomokuSound.js` | Synthesised sounds; `sound.js` is shared with the farm and Cats in Place. Mute is kept per browser |

### Socket events

Client to server, each answered by an ack `{ok, code?, …}`; codes are translated
through `errors.GOMOKU_*`:
`game_join_lobby`, `game_leave_lobby`, `game_create {name, mode}`, `game_sit`,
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

Tables: [`game_rooms`, `game_presence`, `gomoku_scores`](data_storage.md#table-game_rooms-online-gomoku).

The server checks that a socket is signed in, not its role: `features.js` hides
the page from vip and user, but the events themselves are open to any member, as
before.

## Playing the computer

The second button in the lobby asks for a level, easy or medium
(`?ai=<level>`). The whole game runs in the browser:
no room on the server, no game event, no LLM call.

- `lib/gomokuLocal.js` keeps the room in the shape the server sends, so `Room`,
  the board, the bars, the sounds and the result are the ones above. The player
  has black in the first game and the colours swap on *Play again*. One undo per
  game, agreed at once.
- `lib/gomokuAi.js` picks the move by scoring. For every free crossing it reads
  the line through it in four directions, once with a stone of its own and once
  with one of the other side: five, open four, four or open three, down to a
  lone two. Its own shapes count full, the other side's a part (`defence`).
- **Easy** plays the highest crossing and looks no move ahead; equal ones are
  drawn at random. So it takes a win first, then blocks a four, then an open
  three.
- **Medium** tries the eight highest (`width`) and looks three moves ahead
  (`depth`, negamax with alpha-beta). The answer to a four does not count as
  a move, and a line that ends under an open threat is played on a little. Among
  moves within `slack` points of the best it draws one.
- `LEVELS` holds these numbers for each level; `?ai=<level>` and the lobby's
  choice follow its keys. A stronger level is another row, plus what it needs
  in `search`.
- The game is kept in `sessionStorage` (`gomoku.computer.v1.<level>`): a
  refresh or a walk back to the lobby does not lose it (only the running turn's
  clock starts again), closing the tab does.

## Tests

- `tests/test_gomoku_rules.py`, `tests/test_gomoku_rank.py`, `tests/test_gomoku_online.py` (real Socket.IO
  test clients, races, migration from the old table).
- `frontend/src/lib/__tests__/gomoku.test.js`; `gomokuAi.test.js` (wins, blocks,
  edges, full board, medium against easy) and `gomokuLocal.test.js` for the computer.
- `frontend/tests/gomoku-live-check.mjs`: two players and a watcher in separate
  browser sessions against a running local server; see `frontend/tests/README.md`.
