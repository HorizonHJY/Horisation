/** The cat puzzle: the rules and the solver. One cat per colour, per row and per column,
 *  and no two cats touch, corners included. A board is `n` and `regions`, one
 *  letter per cell, row by row. The page, scripts/build-cat-levels.mjs and the
 *  level test all use this file. */

export const xy = (n, i) => [Math.floor(i / n), i % n]

/** Can cats on both cells never stand together? */
export function clash({ n, regions }, a, b) {
  if (a === b) return false
  const [r, c] = xy(n, a), [q, d] = xy(n, b)
  return r === q || c === d || regions[a] === regions[b] || (Math.abs(r - q) < 2 && Math.abs(c - d) < 2)
}

/** Every solution, up to `limit`, as the column of the cat in each row. */
export function solutions({ n, regions }, limit = 2) {
  const found = [], cols = []
  const used = new Set(), colours = new Set()
  const place = (r) => {
    if (r === n) { found.push([...cols]); return }
    for (let c = 0; c < n && found.length < limit; c++) {
      const colour = regions[r * n + c]
      if (used.has(c) || colours.has(colour) || (r && Math.abs(cols[r - 1] - c) < 2)) continue
      used.add(c); colours.add(colour); cols.push(c)
      place(r + 1)
      used.delete(c); colours.delete(colour); cols.pop()
    }
  }
  place(0)
  return found
}

/** The same board turned `way % 4` quarters, seen in a mirror from 4 on; 0 leaves it as it is.
 *  The rules look the same from every side, so the one solution only turns along. */
export const WAYS = [0, 1, 2, 3, 4, 5, 6, 7]
export function turned({ n, regions }, way) {
  const cells = Array.from({ length: n * n }, (_, i) => {
    let [r, c] = xy(n, i)
    for (let k = way % 4; k; k--) [r, c] = [n - 1 - c, r]
    return regions[r * n + (way > 3 ? n - 1 - c : c)]
  })
  return { n, regions: cells.join('') }
}

/** The cells a wiped finger went over between two samples, so a fast wipe skips none. */
export function between(n, a, b) {
  const [r, c] = xy(n, a), [q, d] = xy(n, b)
  const steps = Math.max(Math.abs(q - r), Math.abs(d - c))
  return Array.from({ length: steps }, (_, k) =>
    Math.round(r + (q - r) * (k + 1) / steps) * n + Math.round(c + (d - c) * (k + 1) / steps))
}

// ── A game in progress ───────────────────────────────────────────────────────
// `marks` has one entry per cell: '' | 'cross' | 'cat' | 'miss'. Only right
// cats are ever on the board, so a full one is solved; a wrong guess stays as a miss.
// `retries` counts the fresh starts after a wrong cat, `missed` the time of the last one in this game.

export const HEARTS = 2

export function start({ n, regions, retries = 0 }) {
  return { n, regions, answer: solutions({ n, regions }, 1)[0], marks: Array(n * n).fill(''), hearts: HEARTS, retries, missed: 0 }
}

export const catsOn = game => game.marks.filter(m => m === 'cat').length
export const isSolved = game => catsOn(game) === game.n
export const isLost = game => !game.hearts

/** How long Restart waits after a wrong cat, in ms: three are free, then it grows to a minute. */
const WAITS = [0, 0, 0, 5, 10, 20, 40, 60]
export const wait = game => game.missed ? WAITS[Math.min(game.retries, WAITS.length - 1)] * 1000 : 0

/** The game this browser kept under `key`, if it is this puzzle, turned or not; else a new one. */
export function resume(puzzle, key) {
  try {
    const kept = JSON.parse(localStorage.getItem(key))
    if (WAYS.some(way => turned(puzzle, way).regions === kept.regions) && kept.marks.length === kept.regions.length) {
      return { ...start(kept), ...kept, missed: Math.min(kept.missed, Date.now()) }     // a clock set back does not wait for the old time
    }
  } catch { /* nothing kept, or private mode */ }
  return start(puzzle)
}
export function keep({ answer, ...game }, key) {
  try { localStorage.setItem(key, JSON.stringify(game)) } catch { /* private mode: it lasts as long as the page */ }
}

/** Returns the next state. `{ type: 'toggle', cell }` sets or clears a cross,
 *  `{ type: 'wipe', cells, clear }` adds crosses or takes them away, `{ type: 'cat', cell }`
 *  says the cat is here (`time` in ms): a wrong one costs a heart; `{ type: 'restart', turn }`
 *  starts again. With `turn`, a wrong cat before it turns the board: two mirrors in turn go
 *  through all eight ways before one comes back. */
export function play(game, { type, cell, cells = [cell], clear, time, turn }) {
  if (type === 'restart') return start({ ...turned(game, turn && game.missed ? 5 - game.retries % 2 : 0), retries: game.retries + !!game.missed })
  if (isSolved(game) || isLost(game)) return game
  const open = i => !['cat', 'miss'].includes(game.marks[i])
  const put = (at, mark) => game.marks.map((m, i) => at.includes(i) && open(i) ? mark : m)
  if (type === 'toggle') return { ...game, marks: put(cells, game.marks[cell] ? '' : 'cross') }
  if (type === 'wipe') return { ...game, marks: put(cells, clear ? '' : 'cross') }
  if (!open(cell)) return game
  const [r, c] = xy(game.n, cell)
  if (game.answer[r] === c) return { ...game, marks: put(cells, 'cat') }
  return { ...game, marks: put(cells, 'miss'), hearts: game.hearts - 1, missed: time }
}

/** What changed from one state to the next, a name for each cell: 'cross', 'clear',
 *  'cat' ('done' for the last one) or 'miss'. Starting again is no change. */
export function changes(was, now) {
  if (was.answer !== now.answer) return []
  return now.marks.flatMap((mark, i) => mark === was.marks[i] ? [] : [mark === 'cat' && isSolved(now) ? 'done' : mark || 'clear'])
}
