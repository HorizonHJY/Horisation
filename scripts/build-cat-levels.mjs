#!/usr/bin/env node
/** Fills in the puzzles of 猫猫归位 in Backend/data/cat_levels.json: `levels`, in the order
 *  they are played, and `daily`, one a day in turn.
 *
 *    node scripts/build-cat-levels.mjs levels 2000     (goes on until there are 2000)
 *    node scripts/build-cat-levels.mjs daily 366       (always 366: another number would move every day)
 *
 *  What is there already stays, because people may have played it; only what is missing is
 *  made, so a run that was stopped goes on where it was. Each puzzle has its own seed, so the
 *  result is always the same.
 *
 *  A puzzle is only its region letters, row by row. Every one has exactly one
 *  solution and `reason` gets there by reasoning alone. */
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { WAYS, clash, solutions, turned, xy } from '../frontend/src/lib/catPuzzle.js'
import { randomFrom } from '../frontend/src/lib/gomokuArt.js'

const FILE = new URL('../Backend/data/cat_levels.json', import.meta.url)
export const SMALLEST = 3                // cells of a colour: fewer give its cat away
const WRAP = 1.6                         // see `wrap`

/** The five tiers: the `effort` from which one begins and up to which its puzzles go, and its board
 *  sizes. Sizes overlap, so a hard one does not show at once. */
export const TIERS = {
  1: { from: 30, to: 55, sizes: [6, 7] },
  2: { from: 65, to: 95, sizes: [6, 7, 8] },
  3: { from: 105, to: 140, sizes: [7, 8, 9] },
  4: { from: 150, to: 190, sizes: [7, 8, 9] },
  5: { from: 210, to: 290, sizes: [8, 9] },
}

/** Which tiers come when: from this one on, these runs in random order, again and again.
 *  In the levels a 5 always follows a 2, so that it is a surprise. */
const RHYTHM = {
  levels: [
    [1, ['1234']],
    [51, ['25', '2', '2', '3', '3', '3', '4', '4', '4']],
    [101, ['25', '25', '2', '3', '3', '3', '4', '4']],
    [301, ['25', '25', '25', '3', '3', '3', '4']],
    [601, ['25', '25', '25', '2', '3', '3', '3']],
  ],
  daily: [[1, ['3', '3', '4', '4', '5', '5']]],
}

/** Tier and size of the first `count` puzzles. No size comes twice in a row. */
export function plan(kind, count) {
  const puzzles = []
  while (puzzles.length < count) {
    const at = puzzles.length + 1, random = randomFrom(at)
    const end = RHYTHM[kind].find(([from]) => from > at)?.[0] ?? Infinity
    const runs = RHYTHM[kind].findLast(([from]) => from <= at)[1].map(run => [random(), run]).sort((a, b) => a[0] - b[0])
    for (const tier of runs.map(([, run]) => run).join('').slice(0, end - at)) {
      const sizes = TIERS[tier].sizes.filter(n => n !== puzzles.at(-1)?.n)
      puzzles.push({ tier: Number(tier), n: sizes[Math.floor(random() * sizes.length)] })
    }
  }
  return puzzles.slice(0, count)
}

/** How a person gets to the solution: for each deduction how many cells they have to look
 *  at together, or null when reasoning alone does not finish it. Each round makes the easiest
 *  one there is: the only cell left for a row, column or colour; a cell that would leave one
 *  of them without a cell; two or three colours in as many rows or columns, or the other way round. */
export function reason(puzzle) {
  const { n, regions } = puzzle
  const key = { row: i => xy(n, i)[0], col: i => xy(n, i)[1], colour: i => regions.charCodeAt(i) - 65 }
  const units = Object.values(key).flatMap(of => Array.from({ length: n }, (_, name) => ({ of, name })))
  let open = Array.from({ length: n * n }, (_, i) => i)
  const cats = new Set(), steps = []
  while (cats.size < n) {
    const todo = units.map(({ of, name }) => ({ of, all: open.filter(i => of(i) === name) })).filter(u => !u.all.some(i => cats.has(i)))
    const only = todo.find(u => u.all.length === 1)
    if (only) cats.add(only.all[0])
    const looks = (only ? [only] : todo).map(({ all }) => ({ all, out: i => all.every(j => clash(puzzle, i, j)) }))
    const share = (mine, to, all, taken, count) => mine.forEach((u, k) => {
      const more = new Set([...taken, ...u.all.map(to)]), both = [...all, ...u.all]
      if (more.size > 3) return
      if (count && more.size === count + 1) looks.push({ all: both, out: i => more.has(to(i)) && !both.includes(i) })
      if (count < 2) share(mine.slice(k + 1), to, both, more, count + 1)
    })
    if (!only) for (const [of, to] of [[key.colour, key.row], [key.colour, key.col], [key.row, key.colour], [key.col, key.colour]]) {
      share(todo.filter(u => u.of === of), to, [], [], 0)
    }
    const easiest = looks.sort((a, b) => a.all.length - b.all.length).find(look => open.some(look.out))
    if (!only && !easiest) return null
    if (easiest) open = open.filter(i => !easiest.out(i))
    steps.push((easiest || only).all.length)
  }
  return steps
}

/** How hard a puzzle is. One look at twelve cells is more than three at four, hence the power. */
export const effort = steps => steps.reduce((sum, cells) => sum + cells ** 1.5, 0)
export const tierOf = (puzzle) => {
  const hard = effort(reason(puzzle))
  return Number(Object.keys(TIERS).find(t => hard >= TIERS[t].from && hard <= TIERS[t].to))
}

/** How far the colours reach around each other: the box around a colour over its cells, on average. */
export function wrap(n, regions) {
  const span = list => Math.max(...list) - Math.min(...list) + 1
  const colours = [...new Set(regions)].map(x => [...regions].flatMap((y, i) => y === x ? [xy(n, i)] : []))
  return colours.reduce((sum, at) => sum + span(at.map(p => p[0])) * span(at.map(p => p[1])) / at.length, 0) / n
}

export const smallest = regions => Math.min(...[...new Set(regions)].map(x => regions.split(x).length - 1))

/** One name for a board and all it is equal to: turned, in a mirror, with its colours swapped. */
export const canonical = puzzle => WAYS.map((way) => {
  const names = new Map()
  return [...turned(puzzle, way).regions].map(x => names.get(x) ?? (names.set(x, String.fromCharCode(65 + names.size)), names.get(x))).join('')
}).sort()[0]

const around = (n, i) => {
  const [r, c] = xy(n, i)
  return [r > 0 && i - n, r < n - 1 && i + n, c > 0 && i - 1, c < n - 1 && i + 1].filter(j => j !== false)
}

export function connected(n, regions) {
  return [...new Set(regions)].every((colour) => {
    const all = [...regions].flatMap((x, i) => x === colour ? [i] : [])
    const seen = new Set([all[0]])
    for (const i of seen) around(n, i).forEach(j => regions[j] === colour && seen.add(j))
    return seen.size === all.length
  })
}

/** Cats first, regions grown around them, then cells recoloured until every other
 *  solution is gone. null when that does not work out. */
function make(n, random) {
  const pick = list => list[Math.floor(random() * list.length)]
  const cats = []
  while (cats.length < n) {
    const free = Array.from({ length: n }, (_, c) => c).filter(c => !cats.includes(c) && !(Math.abs(cats.at(-1) - c) < 2))
    if (!free.length) return null
    cats.push(pick(free))
  }
  const grid = Array(n * n).fill('')
  cats.forEach((c, r) => { grid[r * n + c] = 'ABCDEFGHI'[r] })
  const appetite = Object.fromEntries([...'ABCDEFGHI'].map(x => [x, 0.15 + random()]))
  while (grid.includes('')) {
    const i = pick(grid.flatMap((x, j) => x && around(n, j).some(k => !grid[k]) ? [j] : []))
    if (random() < appetite[grid[i]]) grid[pick(around(n, i).filter(k => !grid[k]))] = grid[i]
  }
  if (smallest(grid.join('')) < SMALLEST) return null
  for (let tries = 0; tries < 60; tries++) {
    const other = solutions({ n, regions: grid }, 2).find(s => s.some((c, r) => c !== cats[r]))
    if (!other) return grid.join('')
    const moves = other.flatMap((c, r) => c === cats[r] ? [] : around(n, r * n + c).map(k => [r * n + c, grid[k]]))
      .filter(([i, colour]) => colour !== grid[i] && grid.filter(x => x === grid[i]).length > SMALLEST)
    let next = null
    while (moves.length && !next) {
      const [i, colour] = moves.splice(Math.floor(random() * moves.length), 1)[0]
      if (connected(n, grid.with(i, colour))) next = [i, colour]
    }
    if (!next) return null
    grid[next[0]] = next[1]
  }
  return null
}

/** Recolours one cell after another, as long as effort and winding together do not go down,
 *  until it is a puzzle of this tier. null when 250 tries in a row bring nothing. */
function harden(n, regions, tier, random) {
  const { from, to } = TIERS[tier], goal = from + (to - from) * .8 * random()
  const rate = (r) => {
    const steps = reason({ n, regions: r }), hard = steps && effort(steps), wound = wrap(n, r)
    return hard && hard <= to && { sum: hard + 30 * wound, done: hard >= goal && wound >= WRAP }
  }
  let best = rate(regions)
  for (let idle = 0; best && !best.done && idle < 250; idle++) {
    const i = Math.floor(random() * n * n), near = around(n, i)
    const next = [...regions].with(i, regions[near[Math.floor(random() * near.length)]]).join('')
    if (next === regions || smallest(next) < SMALLEST || !connected(n, next) || solutions({ n, regions: next }).length > 1) continue
    const now = rate(next)
    if (!now || now.sum < best.sum) continue
    if (now.sum > best.sum) idle = 0
    regions = next; best = now
  }
  return best?.done ? regions : null
}

export function build({ tier, n }, seed) {
  const random = randomFrom(seed)
  for (;;) {
    const regions = make(n, random), done = regions && harden(n, regions, tier, random)
    if (done) return done
  }
}
export const seedOf = (kind, i) => (kind === 'daily' ? 2e6 : 1e6) + i

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [kind, count] = process.argv.slice(2), set = JSON.parse(readFileSync(FILE))
  plan(kind, Number(count)).forEach((puzzle, i) => {
    if (set[kind][i]) return
    set[kind][i] = build(puzzle, seedOf(kind, i))
    writeFileSync(FILE, JSON.stringify(set, null, 1) + '\n')
  })
}
