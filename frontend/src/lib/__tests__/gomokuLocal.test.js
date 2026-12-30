import { test } from 'node:test'
import assert from 'node:assert/strict'
import { sides } from '../gomoku.js'
import { COMPUTER, move, newGame, resign, undo, winLine } from '../gomokuLocal.js'

const play = (room, ...cells) => cells.reduce((r, c, i) => move(r, r.turn, c, (i + 1) * 100), room)

test('black moves first and the turns alternate', () => {
  const room = newGame('me', 'me', 0)
  assert.deepEqual([room.turn, room.black, room.white], ['me', 'me', COMPUTER])
  assert.equal(play(room, 112).turn, COMPUTER)
  assert.equal(newGame('me', COMPUTER, 0).turn, COMPUTER)
})
test('a taken crossing, a wrong turn and a crossing off the board change nothing', () => {
  const room = play(newGame('me', 'me', 0), 112)
  for (const [who, index] of [[COMPUTER, 112], ['me', 113], [COMPUTER, 225], [COMPUTER, -1], [COMPUTER, null]]) assert.equal(move(room, who, index, 0), room)
})
test('five wins, in order, and the next game swaps the colours', () => {
  const room = play(newGame('me', 'me', 0), 2, 30, 0, 31, 1, 32, 4, 33, 3)
  assert.equal(room.status, 'finished')
  assert.deepEqual([room.result.reason, room.result.winner, room.result.loser, room.result.cells], ['five', 'me', COMPUTER, [0, 1, 2, 3, 4]])
  assert.deepEqual([room.black, room.white], [COMPUTER, 'me'])
  assert.equal(sides(room, 'me').bottom.color, 'black')       // the board still shows this game
  assert.equal(move(room, 'me', 100, 0), room)
})
test('a line does not run round the edge; six also wins', () => {
  const line = cells => winLine(cells.flatMap((c, i) => (i ? [[200 + i, 0], [c, 0]] : [[c, 0]])))
  assert.deepEqual(line([12, 13, 14, 15, 16]), [])
  assert.deepEqual(line([0, 1, 2, 4, 5, 3]), [0, 1, 2, 3, 4, 5])
  assert.deepEqual(line([14, 28, 42, 56, 70]), [14, 28, 42, 56, 70])
})
test('a full board is a draw', () => {
  // Two by two blocks of colour: nobody ever gets five.
  const black = [], white = []
  for (let i = 0; i < 225; i++) ((Math.floor(i / 15) + Math.floor((i % 15) / 2)) % 2 ? white : black).push(i)
  const order = []
  while (black.length || white.length) order.push((order.length % 2 ? white : black).pop() ?? (black.pop() ?? white.pop()))
  const room = play(newGame('me', 'me', 0), ...order)
  assert.deepEqual([room.status, room.result.reason, room.result.winner, room.moves.length], ['finished', 'draw', null, 225])
})
test('one undo takes back my stone and the reply', () => {
  let room = newGame('me', 'me', 0)
  assert.deepEqual(room.undo_can, [])
  room = play(room, 112, 113, 97, 98)
  assert.deepEqual(room.undo_can, ['me'])
  room = undo(room, 500)
  assert.deepEqual([room.moves.map(m => m[0]), room.turn, room.undo_can], [[112, 113], 'me', []])
  assert.equal(undo(room, 0), room)
  const early = undo(play(newGame('me', 'me', 0), 112), 200)   // before the computer has answered
  assert.deepEqual([early.moves, early.turn], [[], 'me'])
  const second = play(newGame('me', COMPUTER, 0), 112)
  assert.deepEqual(second.undo_can, [])                          // none of these stones is mine
})
test('the clocks add up, and resigning loses', () => {
  let room = move(newGame('me', 'me', 1000), 'me', 112, 1400)
  room = move(room, COMPUTER, 113, 1500)
  assert.deepEqual([room.used, room.moves], [{ black: 400, white: 100 }, [[112, 400], [113, 100]]])
  room = resign(room, 1700)
  assert.deepEqual([room.result.reason, room.result.winner, room.result.used.black], ['resign', COMPUTER, 600])
  assert.equal(resign(room, 0), room)
})
