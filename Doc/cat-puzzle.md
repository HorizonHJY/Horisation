# Cats in Place / 猫猫归位

Page `/fun/cat-puzzle`, for every signed-in member. An N×N board in N colours. Put one
cat in every row, every column and every colour; no two cats touch, corners included.

## Playing

- One tap (or click) marks a cell with a cross, another takes the cross away.
- Two taps put a cat there. A right one stays. A wrong one leaves a red cross and costs
  one of two hearts; without hearts the puzzle starts again with the same button as *Restart*.
  In the levels that turns the board, see *Trying out answers*.
- A finger or the mouse drawn over cells crosses all of them. Started on a cross it takes the
  crosses away instead. Cats and red crosses stay. The board never scrolls or zooms.
- Every cell that changes is heard: a cross, a cross taken away, a cat, a wrong cat, the last
  cat. The button beside *Restart* turns the sound off, kept per browser.
- On a phone the whole puzzle fits the screen and the bottom bar steps aside.
- Keyboard: arrow keys move, Space crosses, Enter places a cat.
- The rules are three small pictures above the button. On a first visit a hand on the board
  shows the two taps and the swipe until the first touch.

## Levels

The server hands out the levels one after another: everybody is at their own, and nobody
can choose, skip or go back.

- **Starter**, five 5×5 boards. They do not count on the leaderboard.
- **1000 levels**, 6×6 to 9×9, in five tiers of difficulty. *Level n* is the number of counted
  clears plus one, and the server gives the nth of `levels`.
- Twenty levels can be cleared every six hours (0:00, 6:00, 12:00 and 18:00 in Chicago).
  Then the page says when the next ones open, and shows the next level by itself at that time.
  Starter levels and the daily puzzle do not use any of the twenty.

`Backend/data/cat_levels.json` holds them: `start` by number, `levels` in playing order from
number 201, and `daily` (366 puzzles). A puzzle is a string with one letter per cell.
Every one has exactly one solution and plain reasoning gets there without a guess. The page
never says which tier a puzzle has.

### Tiers

`reason` solves a board the way a person does and always takes the easiest deduction there is:
the only cell left in a row, column or colour; a cell that would leave one of them without a
cell; two or three colours in as many rows or columns, or the other way round. `effort` adds up, over all deductions, the
cells to look at together to the power of 1.5, so one look at twelve cells counts more than
three at four. That one deduction nobody sees is what people get stuck on.

| Tier | `effort` | Boards | Hardest single look (median) |
|---|---|---|---|
| 1 | 30 to 55 | 6×6, 7×7 | 4 cells |
| 2 | 65 to 95 | 6×6 to 8×8 | 7 |
| 3 | 105 to 140 | 7×7 to 9×9 | 9 |
| 4 | 150 to 190 | 7×7 to 9×9 | 12 |
| 5 | 210 to 290 | 8×8, 9×9 | 17 |

For comparison: the hundred levels before these had a median of 130, and six of them reached 210.

Which tier comes when is `RHYTHM`: 1, 2, 3, 4 in turn up to level 50; then 2, 3 and 4 with one 5
in ten; from 101 two in ten, from 301 three in ten and hardly any 4, from 601 only 2, 3 and 5.
A 5 always follows a 2. No board size comes twice in a row.

### More levels

`node scripts/build-cat-levels.mjs levels 2000` goes on from the last level until there are 2000
(about a second each, always the same result) and changes none of the others. Nothing else needs
to change. It recolours single cells of a random board until it is in its tier, and keeps it only
when no colour has fewer than three cells, so none gives its cat away, and the colours reach
around each other (`wrap`). The test checks every puzzle: one solution, no guess, its tier, and
that no two are the same when turned, mirrored or recoloured.

The numbers up to 200 were the puzzles of releases up to 1.1.70. Their clears stay in `cat_clears`:
21 to 200 count on the leaderboard and in the level number, 1 to 20 were the old starter levels
and do not. Somebody who had cleared 37 goes on with level 38 of the new ones. Puzzles that
replace others need new numbers.

### Trying out answers

Restart gives the hearts back, so guessing until it fits must not pay. Only in the levels, and
only after a wrong cat in this game:

- Restart turns the board (`turned`): all eight ways, rotated and mirrored, come by before one
  comes back. Rows, columns, colours and neighbours are the same from every side, so it still
  has exactly one solution and is as hard as before. A cell remembered by its place is of little
  use.
- Three such retries are free. After that Restart waits from the last wrong cat on: 5, 10, 20, 40,
  then always 60 seconds (`WAITS`), counted down on the button. The next level starts from zero.

Restart without a wrong cat keeps the board and counts nothing. The game is kept in the browser
(`cat-puzzle.game.v1:<username>`), so leaving the page or a reload brings back the same board,
marks, hearts and wait. Another device, cleared browser data, or a second tab opened before the
wrong cats still has a fresh game: that is accepted.
The server only knows the untouched board: a solved one is sent as that board's solution.

## Daily puzzle and leaderboards

- One puzzle a day, the same for everybody; the day changes at midnight in Chicago.
- Tiers 3, 4 and 5 in random order, equally often. A puzzle must not change on a day somebody may
  have opened it, so the places of 1 to 3 January 2027 in `daily` keep the easy 7×7 they had.
- The clock is the server's. It starts when somebody presses *Start* for the first time that
  day; restarting or leaving the page does not stop it. The first clear sets the time for good.
- *Daily*: today's clears, fastest first. *Levels*: most levels cleared after the starter ones, then who got there first.
- Both show 100 people, and the reader below them when further down. Closed accounts are left out.

The page works the answer out itself to say at once whether a cat is right, so a determined
person can read it there. The server only takes a real solution and measures the time itself.

## API

All need a login. `cats` is the column of the cat in each row.

| Call | Answer |
|---|---|
| `GET /api/cat-puzzle/level` | The level I am at: `level`, `regions`, `number` (and `of` for a starter one). After twenty: `limit`, `opens_at` (epoch ms). After the last: nothing |
| `POST /api/cat-puzzle/level/<level>` `{cats}` | The same, after the clear |
| `GET /api/cat-puzzle/daily` | the same as below when today's puzzle was opened, else nothing |
| `POST /api/cat-puzzle/daily` | `day`, `regions`, `elapsed`, `ms` (null until cleared); the first call starts the clock |
| `POST /api/cat-puzzle/daily/clear` `{day, cats}` | the same, with `ms` |
| `GET /api/cat-puzzle/leaderboard/daily` or `/levels` | `rows`, `me` |

A wrong answer, or a level I am not at, is 400 `CAT_PUZZLE_WRONG`.

## Files and tests

| File | What |
|---|---|
| `Backend/Controller/cat_puzzle_db.py`, `cat_puzzle_controller.py` | Tables `cat_clears` and `cat_dailies` (`Doc/data_storage.md`), API |
| `frontend/src/lib/catPuzzle.js` | Solver and game state; the generator uses the same solver |
| `frontend/src/lib/catArt.js` | Paints the board on a canvas |
| `frontend/src/lib/catSound.js`, `assets/cat-bgm.mp3` | The five cues, synthesised by `lib/sound.js`, and the music (`lib/bgm.js`), which starts with the first tap, follows the sound button and stops wherever there is no board |
| `frontend/src/components/catpuzzle/` | The board, and one puzzle with its hearts and progress |
| `frontend/src/pages/fun/CatPuzzle.jsx` | The three tabs |
| `tests/test_cat_puzzle.py` | Server: answers, whose level it is, twenty in six hours, clock, leaderboards |
| `frontend/src/lib/__tests__/catPuzzle.test.js` | Every puzzle has one solution, needs no guess and has its tier; the game state and its cues |
| `frontend/tests/cat-puzzle-check.mjs` | The page in Chromium and WebKit, in CI; leaves screenshots and recordings |
