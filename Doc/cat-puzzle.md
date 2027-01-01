# Cats in Place / 猫猫归位

Page `/fun/cat-puzzle`, for every signed-in member. An N×N board in N colours. Put one
cat in every row, every column and every colour; no two cats touch, corners included.

## Playing

- One tap (or click) marks a cell with a cross, another takes the cross away.
- Two taps put a cat there. A right one stays. A wrong one leaves a red cross and costs
  one of two hearts; without hearts the puzzle starts again with the same button as *Restart*.
- A finger or the mouse drawn over cells crosses all of them. The board never scrolls or zooms.
- On a phone the whole puzzle fits the screen and the bottom bar steps aside.
- Keyboard: arrow keys move, Space crosses, Enter places a cat.
- The rules are three small pictures above the button. On a first visit a hand on the board
  shows the two taps and the swipe until the first touch.

## Levels

`Backend/data/cat_levels.json` holds 100 levels and 366 daily puzzles (7×7), each a string with one
letter per cell. `node scripts/build-cat-levels.mjs` writes it (about 35 s, always the same
result). A puzzle is kept only when it has exactly one solution and plain reasoning gets there
without a guess. Inside a size the levels are ordered by how many steps of reasoning they take.

| Levels | Size |
|---|---|
| 1–20 | 5×5 |
| 21–40 | 6×6 |
| 41–60 | 7×7 |
| 61–80 | 8×8 |
| 81–100 | 9×9 |

All levels are open from the start. The page opens on the first one not cleared.

## Daily puzzle and leaderboards

- One puzzle a day, the same for everybody; the day changes at midnight in Chicago.
- The clock is the server's. It starts when somebody presses *Start* for the first time that
  day; restarting or leaving the page does not stop it. The first clear sets the time for good.
- *Daily*: today's clears, fastest first. *Levels*: most levels cleared, then who got there first.
- Both show 100 people, and the reader below them when further down. Closed accounts are left out.

The page works the answer out itself to say at once whether a cat is right, so a determined
person can read it there. The server only takes a real solution and measures the time itself.

## API

All need a login. `cats` is the column of the cat in each row.

| Call | Answer |
|---|---|
| `GET /api/cat-puzzle/levels` | `levels`, `cleared` |
| `POST /api/cat-puzzle/levels/<n>` `{cats}` | `cleared` |
| `GET /api/cat-puzzle/daily` | the same as below when today's puzzle was opened, else nothing |
| `POST /api/cat-puzzle/daily` | `day`, `regions`, `elapsed`, `ms` (null until cleared); the first call starts the clock |
| `POST /api/cat-puzzle/daily/clear` `{day, cats}` | the same, with `ms` |
| `GET /api/cat-puzzle/leaderboard/daily` or `/levels` | `rows`, `me` |

A wrong answer is 400 `CAT_PUZZLE_WRONG`.

## Files and tests

| File | What |
|---|---|
| `Backend/Controller/cat_puzzle_db.py`, `cat_puzzle_controller.py` | Tables `cat_clears` and `cat_dailies` (`Doc/data_storage.md`), API |
| `frontend/src/lib/catPuzzle.js` | Solver and game state; the generator uses the same solver |
| `frontend/src/lib/catArt.js` | Paints the board on a canvas |
| `frontend/src/components/catpuzzle/` | The board, and one puzzle with its hearts and progress |
| `frontend/src/pages/fun/CatPuzzle.jsx` | The three tabs |
| `tests/test_cat_puzzle.py` | Server: answers, clock, leaderboards |
| `frontend/src/lib/__tests__/catPuzzle.test.js` | Every puzzle has one solution and needs no guess; the game state |
| `frontend/tests/cat-puzzle-check.mjs` | The page in Chromium and WebKit, in CI; leaves screenshots and recordings |
