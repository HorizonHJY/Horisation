import { test } from 'node:test'
import assert from 'node:assert/strict'
import { LEVELS, SHAPES, chooseMove, shapeOf } from '../gomokuAi.js'
import { move, newGame, winLine } from '../gomokuLocal.js'

const cell = (r, c) => r * 15 + c
const row = (r, ...cs) => cs.map(c => cell(r, c))
/** A position with the computer (white) to move: black has one stone more. */
const position = (black, white) => black.flatMap((b, i) => (i < white.length ? [[b, 0], [white[i], 0]] : [[b, 0]]))
const levels = Object.keys(LEVELS)
const reply = (black, white) => {
  assert.equal(black.length, white.length + 1)
  // Every level, and whatever it picks among equals, must do.
  return levels.flatMap(level => [0, 0.5, 0.999].map(r => chooseMove(level, position(black, white), () => r)))
}

test('shapes are told apart', () => {
  const cases = {
    'xxxxx....': 'five', 'xxxxxx#..': 'five', '..xxxx...': 'openFour', '#xxxx....': 'four', '..xx.xx..': 'four', '.x.xxx.x.': 'openFour',
    '...xxx...': 'openThree', '..x.xx...': 'openThree', '.#xxx....': 'three', '..#xxx.#.': 'none', '...xx....': 'openTwo', '...#x....': 'none', '..#xx....': 'two',
  }
  for (const [line, name] of Object.entries(cases)) assert.equal(SHAPES[shapeOf(line)], name, line)
})
test('it opens in the middle and answers next to the first stone', () => {
  const apart = (a, b) => Math.max(Math.abs(Math.floor(a / 15) - Math.floor(b / 15)), Math.abs(a % 15 - b % 15))
  for (const level of levels) {
    assert.ok(apart(chooseMove(level, []), 112) <= 1)
    for (const first of [112, 0, 14, 224, cell(0, 7)]) {
      const r = chooseMove(level, [[first, 0]])
      assert.ok(apart(r, first) <= 4, `${level}: ${first} -> ${r}`)
    }
  }
})
test('it takes the win: before a block, in every direction, with a gap, at the edge', () => {
  const lines = [row(3, 4, 5, 6, 7, 8), row(14, 10, 11, 12, 13, 14), [0, 1, 2, 3, 4].map(i => cell(i, 0)), [0, 1, 2, 3, 4].map(i => cell(i + 2, i + 3)), [0, 1, 2, 3, 4].map(i => cell(i, 14 - i))]
  for (const line of lines) {
    for (const hole of line) {
      const white = line.filter(i => i !== hole)
      const black = row(9, 2, 3, 4, 5).concat(cell(12, 7))   // black threatens five too
      for (const m of reply(black, white)) assert.ok(winLine(position(black, white).concat([[m, 0]])).length >= 5, `${line} without ${hole} -> ${m}`)
    }
  }
})
test('it takes the win even where one stone would block two fours', () => {
  const black = [...row(7, 3, 4, 5, 6), ...[3, 4, 5, 6].map(r => cell(r, 7))], white = [...row(12, 3, 4, 5, 6), cell(0, 0), cell(0, 14), cell(14, 14)]
  for (const m of [...reply([...black], white)]) assert.ok([cell(12, 2), cell(12, 7)].includes(m), `${m}`)
})
test('it blocks a four, closed or with a gap', () => {
  assert.deepEqual(new Set(reply([...row(7, 3, 4, 5, 6), cell(0, 0)], [cell(7, 2), cell(12, 1), cell(1, 12), cell(13, 13)])), new Set([cell(7, 7)]))
  assert.deepEqual(new Set(reply([...row(7, 3, 4, 6, 7), cell(0, 0)], [cell(12, 1), cell(1, 12), cell(13, 13), cell(3, 2)])), new Set([cell(7, 5)]))
  // Its own open three does not matter more.
  assert.deepEqual(new Set(reply([...row(14, 0, 1, 2, 3), cell(0, 0)], [...row(5, 5, 6, 7), cell(1, 12)])), new Set([cell(14, 4)]))
})
test('it blocks an open three, unless it wins first', () => {
  const white = [cell(1, 1), cell(12, 12)]
  for (const m of reply(row(7, 6, 7, 8), white)) assert.ok(row(7, 5, 9).includes(m), String(m))
  for (const m of reply(row(7, 5, 6, 8), white)) assert.ok(row(7, 4, 7, 9).includes(m), String(m))
  for (const m of reply([cell(5, 5), cell(6, 6), cell(7, 7)], white)) assert.ok([cell(4, 4), cell(8, 8)].includes(m), String(m))
  const mine = row(3, 6, 7, 8)
  for (const m of reply([...row(10, 6, 7, 8), cell(0, 0)], mine)) assert.ok(row(3, 5, 9).includes(m), String(m))
})
test('it never plays on a stone, off the board, or past the last crossing', () => {
  for (let game = 0; game < 30; game++) {
    let room = newGame('me', 'me', 0)
    while (room.status === 'playing') {
      const m = chooseMove(levels[game % 2], room.moves), before = room.moves.length
      assert.ok(Number.isInteger(m) && m >= 0 && m < 225)
      // One side plays at random, so that games also run into the edges.
      const free = Array.from({ length: 225 }, (_, i) => i).filter(i => !room.moves.some(x => x[0] === i))
      assert.ok(free.includes(m))
      room = move(room, room.turn, before % 2 ? m : free[Math.floor(Math.random() * free.length)], 0)
      assert.equal(room.moves.length, before + 1)
    }
  }
})
test('one crossing left, then none', () => {
  const all = Array.from({ length: 225 }, (_, i) => [i, 0])
  for (const level of levels) {
    assert.equal(chooseMove(level, all.filter(m => m[0] !== 37)), 37)
    assert.equal(chooseMove(level, all), null)
  }
})
test('medium finds a win that easy, not looking ahead, walks past', () => {
  const moves = [112, 96, 82, 67, 111, 83, 113, 114, 109, 110, 99, 85, 127, 95, 141, 155].map(i => [i, 0])
  for (const r of [0, 0.5, 0.999]) {
    assert.equal(chooseMove('medium', moves, () => r), 142)
    assert.equal(chooseMove('easy', moves, () => r), 157)
  }
})
test('medium beats easy, with either colour', () => {
  let seed = 1, won = 0
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647
  for (let game = 0; game < 10; game++) {
    const moves = [[112, 0]]
    while (moves.length < 225 && !winLine(moves).length) moves.push([chooseMove(moves.length % 2 === game % 2 ? 'medium' : 'easy', moves, random), 0])
    if (winLine(moves).length && (moves.length - 1) % 2 === game % 2) won++
  }
  assert.ok(won >= 7, `medium won ${won} of 10`)
})
