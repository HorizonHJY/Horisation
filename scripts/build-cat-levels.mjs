#!/usr/bin/env node
/** Writes Backend/data/cat_levels.json, the puzzles of 猫猫归位. Run it again only
 *  to replace every level: people's progress is kept by level number.
 *
 *    node scripts/build-cat-levels.mjs
 *
 *  `levels`: PER_SIZE of each size, 5×5 to 9×9, each level at least as hard as
 *  the one before. `daily`: one 7×7 a day, in turn. A puzzle is only its region
 *  letters, row by row. Every one has exactly one solution and `effort` gets
 *  there by reasoning alone. */
import { writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { clash, solutions, xy } from '../frontend/src/lib/catPuzzle.js'
import { randomFrom } from '../frontend/src/lib/gomokuArt.js'

export const SIZES = [5, 6, 7, 8, 9], PER_SIZE = 20, DAILY = 366
const EFFORT = { 5: [5, 11], 6: [12, 18], 7: [19, 26], 8: [27, 34], 9: [35, 42] }, DAILY_EFFORT = [15, 22]
const WORK = { single: 1, blocked: 2, pair: 4, group: 7 }

/** All ways to take `k` of `list`. */
function choose(list, k) {
  if (!k) return [[]]
  return list.flatMap((x, i) => choose(list.slice(i + 1), k - 1).map(rest => [x, ...rest]))
}

/** How much reasoning a puzzle takes, or null when logic alone does not finish it.
 *  Each round makes the easiest deduction there is: the only cell left for a row,
 *  column or colour; a cell that would leave one of them without a cell; k colours
 *  that fill k lines between them. */
export function effort(puzzle) {
  const { n, regions } = puzzle
  let open = new Set(Array.from({ length: n * n }, (_, i) => i))
  const cats = new Set()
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
    const todo = units.filter(u => !cells(u).some(i => cats.has(i)))
    for (const u of todo) {
      const only = cells(u)
      if (only.length === 1) { cats.add(only[0]); drop(i => clash(puzzle, i, only[0])); return WORK.single }
    }
    for (const u of todo) {
      const all = cells(u)
      if (drop(i => all.every(j => clash(puzzle, i, j)))) return WORK.blocked
    }
    const kinds = [['colour', 'row'], ['colour', 'col'], ['row', 'colour'], ['col', 'colour']]
    for (let k = 2; k < todo.length / 3; k++) {
      for (const [from, to] of kinds) {
        for (const group of choose(todo.filter(u => u.kind === from), k)) {
          const inside = new Set(group.flatMap(cells)), taken = new Set([...inside].map(key[to]))
          if (taken.size === k && drop(i => taken.has(key[to](i)) && !inside.has(i))) return k === 2 ? WORK.pair : WORK.group
        }
      }
    }
    return 0
  }
  let total = 0
  while (cats.size < n) {
    const work = deduce()
    if (!work) return null
    total += work
  }
  return total
}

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
  for (let tries = 0; tries < 60; tries++) {
    const other = solutions({ n, regions: grid }, 2).find(s => s.some((c, r) => c !== cats[r]))
    if (!other) return grid.join('')
    const moves = other.flatMap((c, r) => c === cats[r] ? [] : around(n, r * n + c).map(k => [r * n + c, grid[k]]))
      // A colour of one cell gives its cat away: only the small boards have any.
      .filter(([i, colour]) => colour !== grid[i] && (n < 7 || grid.filter(x => x === grid[i]).length > 2))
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

/** `count` different puzzles of one size with an effort between `min` and `max`, easiest
 *  first: every third of a larger find, so that they spread over the range. */
function collect(n, count, [min, max], random) {
  const found = new Map()
  while (found.size < count * 3) {
    const regions = make(n, random)
    const work = regions && effort({ n, regions })
    if (work >= min && work <= max) found.set(regions, work)
  }
  return [...found].sort((a, b) => a[1] - b[1]).filter((_, i) => i % 3 === 1).map(([regions]) => regions)
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const random = randomFrom(20270101)
  const levels = SIZES.flatMap(n => collect(n, PER_SIZE, EFFORT[n], random))
  const daily = collect(7, DAILY, DAILY_EFFORT, random).map(p => [random(), p]).sort((a, b) => a[0] - b[0]).map(([, p]) => p)
  writeFileSync(new URL('../Backend/data/cat_levels.json', import.meta.url), JSON.stringify({ levels, daily }, null, 1) + '\n')
}
