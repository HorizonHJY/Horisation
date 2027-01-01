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

export const HEARTS = 2

export function start({ n, regions }) {
  return { n, regions, answer: solutions({ n, regions }, 1)[0], marks: Array(n * n).fill(''), hearts: HEARTS }
}

export const catsOn = game => game.marks.filter(m => m === 'cat').length
export const isSolved = game => catsOn(game) === game.n
export const isLost = game => !game.hearts

/** Returns the next state. `{ type: 'toggle', cell }` sets or clears a cross,
 *  `{ type: 'wipe', cells, clear }` adds crosses or takes them away, `{ type: 'cat', cell }`
 *  says the cat is here: a wrong one costs a heart; `{ type: 'restart' }`. */
export function play(game, { type, cell, cells = [cell], clear }) {
  if (type === 'restart') return start(game)
  if (isSolved(game) || isLost(game)) return game
  const open = i => !['cat', 'miss'].includes(game.marks[i])
  const put = (at, mark) => game.marks.map((m, i) => at.includes(i) && open(i) ? mark : m)
  if (type === 'toggle') return { ...game, marks: put(cells, game.marks[cell] ? '' : 'cross') }
  if (type === 'wipe') return { ...game, marks: put(cells, clear ? '' : 'cross') }
  if (!open(cell)) return game
  const [r, c] = xy(game.n, cell)
  if (game.answer[r] === c) return { ...game, marks: put(cells, 'cat') }
  return { ...game, marks: put(cells, 'miss'), hearts: game.hearts - 1 }
}

/** What changed from one state to the next, a name for each cell: 'cross', 'clear',
 *  'cat' ('done' for the last one) or 'miss'. Starting again is no change. */
export function changes(was, now) {
  if (was.answer !== now.answer) return []
  return now.marks.flatMap((mark, i) => mark === was.marks[i] ? [] : [mark === 'cat' && isSolved(now) ? 'done' : mark || 'clear'])
}
