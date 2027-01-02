#!/usr/bin/env node
/** Writes `levels` in Backend/data/cat_levels.json, the puzzles of 猫猫归位 after the
 *  five of `start`, in the order they are played. Run it again only to replace them
 *  all: progress is kept by number, so new puzzles also need new numbers
 *  (cat_puzzle_db.FIRST). `start` and `daily` (one 7×7 a day, in turn) stay.
 *
 *    node scripts/build-cat-levels.mjs        (about five minutes, always the same result)
 *
 *  A puzzle is only its region letters, row by row. Every one has exactly one
 *  solution and `reason` gets there by reasoning alone. */
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { clash, solutions, xy } from '../frontend/src/lib/catPuzzle.js'
import { randomFrom } from '../frontend/src/lib/gomokuArt.js'

const FILE = new URL('../Backend/data/cat_levels.json', import.meta.url)
/** Per size: how many, the least a puzzle needs (see `reason` and `wrap`), and the
 *  stretch of the 100 that they are spread over. */
export const SIZES = {
  6: { count: 10, work: 45, wrap: 1.6, over: [0, 45] },
  7: { count: 25, work: 60, wrap: 1.7, over: [0, 85] },
  8: { count: 35, work: 72, wrap: 1.8, over: [10, 100] },
  9: { count: 30, work: 90, wrap: 1.8, over: [30, 100] },
}
export const SMALLEST = 3                // cells of a colour: fewer give its cat away

/** How a person gets to the solution: for each deduction how many cells they have to
 *  look at, or null when reasoning alone does not finish it. Each round makes the
 *  easiest one there is: the only cell left for a row, column or colour; a cell that
 *  would leave one of them without a cell; two of them that share two lines. */
export function reason(puzzle) {
  const { n, regions } = puzzle
  let open = new Set(Array.from({ length: n * n }, (_, i) => i))
  const cats = new Set(), steps = []
  const key = { row: i => xy(n, i)[0], col: i => xy(n, i)[1], colour: i => regions[i] }
  const names = { row: [...Array(n).keys()], col: [...Array(n).keys()], colour: [...new Set(regions)] }
  const units = Object.keys(key).flatMap(kind => names[kind].map(name => ({ kind, name })))
  const cells = u => [...open].filter(i => key[u.kind](i) === u.name)
  const drop = (test) => {
    const left = [...open].filter(i => !test(i))
    const changed = left.length < open.size
    open = new Set(left)
    return changed
  }
  const deduce = () => {
    const todo = units.map(u => ({ kind: u.kind, all: cells(u) })).filter(u => !u.all.some(i => cats.has(i)))
    const only = todo.find(u => u.all.length === 1)
    if (only) { const [cat] = only.all; cats.add(cat); drop(i => clash(puzzle, i, cat)); return 1 }
    for (const { all } of todo) if (drop(i => all.every(j => clash(puzzle, i, j)))) return all.length
    for (const [from, to] of [['colour', 'row'], ['colour', 'col'], ['row', 'colour'], ['col', 'colour']]) {
      const mine = todo.filter(u => u.kind === from)
      for (const [k, a] of mine.entries()) for (const b of mine.slice(k + 1)) {
        const inside = new Set([...a.all, ...b.all]), taken = new Set([...inside].map(key[to]))
        if (taken.size === 2 && drop(i => taken.has(key[to](i)) && !inside.has(i))) return inside.size
      }
    }
    return 0
  }
  while (cats.size < n) {
    const seen = deduce()
    if (!seen) return null
    steps.push(seen)
  }
  return steps
}

/** How far the colours reach around each other: the box around a colour over its cells, on average. */
export function wrap(n, regions) {
  const span = list => Math.max(...list) - Math.min(...list) + 1
  const colours = [...new Set(regions)].map(x => [...regions].flatMap((y, i) => y === x ? [xy(n, i)] : []))
  return colours.reduce((sum, at) => sum + span(at.map(p => p[0])) * span(at.map(p => p[1])) / at.length, 0) / n
}

export const smallest = regions => Math.min(...[...new Set(regions)].map(x => regions.split(x).length - 1))

/** The steps before the first cat is certain. */
export const before = steps => steps.indexOf(1)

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

/** Recolours one cell after another as long as the puzzle gets no easier and no
 *  less wound up, until 250 tries in a row bring nothing. */
function harden(n, regions, random) {
  const pick = list => list[Math.floor(random() * list.length)]
  const rate = (r) => { const steps = reason({ n, regions: r }); return steps && steps.reduce((a, b) => a + b) + 30 * wrap(n, r) }
  let best = rate(regions)
  for (let idle = 0; best && idle < 250; idle++) {
    const i = Math.floor(random() * n * n), next = [...regions].with(i, regions[pick(around(n, i))]).join('')
    if (next === regions || smallest(next) < SMALLEST || !connected(n, next) || solutions({ n, regions: next }).length > 1) continue
    const now = rate(next)
    if (!now || now < best) continue
    if (now > best) idle = 0
    regions = next; best = now
  }
  return regions
}

export const fits = (n, regions) => {
  const steps = reason({ n, regions })
  return !!steps && smallest(regions) >= SMALLEST && before(steps) >= n
    && steps.reduce((a, b) => a + b) >= SIZES[n].work && wrap(n, regions) >= SIZES[n].wrap
}

export function collect(n) {
  const random = randomFrom(20270100 + n), found = new Set()
  while (found.size < SIZES[n].count) {
    const regions = make(n, random), hard = regions && harden(n, regions, random)
    if (hard && fits(n, hard)) found.add(hard)
  }
  return [...found]
}

/** Small boards mostly early and big ones mostly late, never four of a size in a row. */
export function mix(levels) {
  const random = randomFrom(20270101), order = []
  const place = regions => { const [from, to] = SIZES[Math.sqrt(regions.length)].over; return from + (to - from) * random() }
  const queue = levels.map(regions => [place(regions), regions]).sort((a, b) => a[0] - b[0]).map(([, regions]) => regions)
  while (queue.length) {
    const other = queue.findIndex(r => order.length < 3 || order.slice(-3).some(o => o.length !== r.length))
    order.push(...queue.splice(other, 1))
  }
  return order
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const levels = mix(Object.keys(SIZES).flatMap(n => collect(Number(n))))
  writeFileSync(FILE, JSON.stringify({ ...JSON.parse(readFileSync(FILE)), levels }, null, 1) + '\n')
}
