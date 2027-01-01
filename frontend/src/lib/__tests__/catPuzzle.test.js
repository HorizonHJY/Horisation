// The cat puzzle: every shipped puzzle has one answer that reasoning reaches, and no level is a giveaway.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { HEARTS, between, catsOn, clash, isLost, isSolved, play, solutions, start } from '../catPuzzle.js'
import { SIZES, connected, fits, reason } from '../../../../scripts/build-cat-levels.mjs'

const { start: starters, levels, daily } = JSON.parse(readFileSync(new URL('../../../../Backend/data/cat_levels.json', import.meta.url)))
const board = regions => ({ n: Math.sqrt(regions.length), regions })
const all = [...Object.values(starters), ...levels, ...daily]

test('the set: five to learn with, the SIZES, a year of daily puzzles, none twice', () => {
  assert.deepEqual(Object.values(starters).map(r => board(r).n), [5, 5, 5, 5, 5])
  for (const n in SIZES) assert.equal(levels.filter(l => board(l).n === Number(n)).length, SIZES[n].count)
  assert.equal(daily.length, 366)
  assert.ok(daily.every(d => board(d).n === 7))
  assert.equal(new Set(all).size, all.length)
})

test('every puzzle has n joined-up colours, exactly one solution, and needs no guess', () => {
  for (const regions of all) {
    const puzzle = board(regions)
    assert.equal(new Set(regions).size, puzzle.n, regions)
    assert.ok(connected(puzzle.n, regions), regions)
    assert.equal(solutions(puzzle, 2).length, 1, regions)
    assert.ok(reason(puzzle), regions)
  }
})

test('every level after the five is hard enough, and never four of a size in a row', () => {
  levels.forEach((regions, i) => {
    assert.ok(fits(board(regions).n, regions), regions)
    assert.ok(i < 3 || [1, 2, 3].some(k => levels[i - k].length !== regions.length), `level ${i + 1}`)
  })
})

test('the solver agrees with trying every arrangement', () => {
  const perms = list => list.length ? list.flatMap((x, i) => perms(list.toSpliced(i, 1)).map(p => [x, ...p])) : [[]]
  for (const regions of ['AABBBACBBDCCEDDCEEDDEEEDD', ...Object.values(starters)]) {
    const puzzle = board(regions)
    const brute = perms([0, 1, 2, 3, 4]).filter(p => p.every((c, r) => p.every((d, q) => !clash(puzzle, r * 5 + c, q * 5 + d))))
    assert.deepEqual(solutions(puzzle, 99), brute)
  }
})

test('a fast wipe skips no cell', () => {
  assert.deepEqual(between(5, 0, 4), [1, 2, 3, 4])
  assert.deepEqual(between(5, 20, 0), [15, 10, 5, 0])
  assert.deepEqual(between(5, 0, 24), [6, 12, 18, 24])
  assert.deepEqual(between(5, 7, 7), [])
})

test('a game: crosses, cats, hearts', () => {
  let game = start(board(starters[1]))
  const n = game.n, right = game.answer.map((c, r) => r * n + c), wrong = [...Array(n * n).keys()].filter(i => !right.includes(i))
  const move = (...m) => { game = m.reduce(play, game) }

  move({ type: 'toggle', cell: wrong[0] })
  assert.equal(game.marks[wrong[0]], 'cross')
  move({ type: 'toggle', cell: wrong[0] })
  assert.equal(game.marks[wrong[0]], '')

  move({ type: 'cat', cell: right[0] })
  assert.equal(catsOn(game), 1)
  move({ type: 'toggle', cell: right[0] }, { type: 'wipe', cells: [right[0], wrong[1], wrong[1]] }, { type: 'cat', cell: right[0] })
  assert.deepEqual([game.marks[right[0]], game.marks[wrong[1]], game.hearts], ['cat', 'cross', HEARTS])   // a cat stays; a wipe never clears

  move({ type: 'cat', cell: wrong[0] })
  move({ type: 'toggle', cell: wrong[0] }, { type: 'cat', cell: wrong[0] })                                  // a miss stays, and costs once
  assert.deepEqual([game.marks[wrong[0]], game.hearts], ['miss', HEARTS - 1])
  move({ type: 'cat', cell: wrong[2] })
  assert.ok(isLost(game))
  const over = game
  move({ type: 'cat', cell: right[1] }, { type: 'toggle', cell: wrong[3] })
  assert.equal(game, over)

  move({ type: 'restart' }, ...right.map(cell => ({ type: 'cat', cell })))
  assert.ok(isSolved(game) && !isLost(game))
})
