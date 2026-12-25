import { test } from 'node:test'
import assert from 'node:assert/strict'
import { BOARD, CELL, MARGIN, at, cellName, clock, isNewer, lostSeat, nearestCell, outcome, sides, step } from '../gomoku.js'
import { CUES, SOUND_KEY, createGomokuSound } from '../gomokuSound.js'
import { cueSeconds } from '../sound.js'

const room = (over = {}) => ({ id: 'r', rev: 5, status: 'playing', host: 'ann', player2: 'bob', black: 'ann', white: 'bob', result: null, ...over })
const result = (over = {}) => ({ reason: 'five', winner: 'ann', loser: 'bob', black: 'ann', white: 'bob', ...over })

test('a tap goes to the nearest crossing, on the board and free', () => {
  assert.equal(nearestCell(MARGIN, MARGIN, new Set()), 0)
  assert.equal(nearestCell(MARGIN + CELL * 0.49, MARGIN, new Set()), 0)
  assert.equal(nearestCell(MARGIN + CELL * 0.51, MARGIN, new Set()), 1)
  assert.equal(nearestCell(BOARD - 1, BOARD - 1, new Set()), 224)
  assert.equal(nearestCell(...at(112), new Set([112])), null)
  assert.equal(nearestCell(-30, 10, new Set()), null)
})
test('crossings have the names printed on the board', () => {
  assert.deepEqual([0, 14, 112, 210, 224].map(cellName), ['A15', 'O15', 'H8', 'A1', 'O1'])
})
test('arrow keys start in the middle and stop at the edge', () => {
  assert.equal(step(null, 'ArrowUp'), 112)
  assert.equal(step(112, 'ArrowUp'), 97)
  assert.equal(step(0, 'ArrowLeft'), 0)
  assert.equal(step(224, 'ArrowDown'), 224)
  assert.equal(step(5, 'x'), 5)
})
test('I am always at the bottom, whatever my colour', () => {
  assert.deepEqual(sides(room(), 'ann'), { bottom: { color: 'black', username: 'ann' }, top: { color: 'white', username: 'bob' } })
  assert.deepEqual(sides(room(), 'bob'), { bottom: { color: 'white', username: 'bob' }, top: { color: 'black', username: 'ann' } })
  const alone = room({ status: 'waiting', player2: null, white: null })
  assert.deepEqual(sides(alone, 'ann').top, { color: 'white', username: null })
})
test('a watcher sees black at the bottom', () => {
  for (const r of [room(), room({ black: 'bob', white: 'ann' })]) assert.deepEqual([sides(r, 'eve').bottom.color, sides(r, 'eve').bottom.username], ['black', r.black])
})
test('after a game the seats keep its colours until the next one', () => {
  const over = room({ status: 'finished', black: 'bob', white: 'ann', result: result() })
  assert.equal(sides(over, 'ann').bottom.color, 'black')
  const left = room({ status: 'finished', host: 'bob', player2: null, black: 'bob', white: null, result: result({ reason: 'leave', winner: 'bob', loser: 'ann' }) })
  assert.deepEqual(sides(left, 'bob'), { bottom: { color: 'white', username: 'bob' }, top: { color: 'black', username: null } })
})
test('the result from each chair', () => {
  assert.deepEqual(['ann', 'bob', 'eve'].map(u => outcome(result(), u)), ['win', 'lose', 'watch'])
  assert.equal(outcome(result({ reason: 'draw', winner: null, loser: null }), 'ann'), 'draw')
  assert.equal(outcome(result({ reason: 'timeout', winner: null, loser: null }), 'ann'), 'none')
  assert.equal(outcome(null, 'ann'), null)
})
test('late packets are ignored, another room is not', () => {
  assert.equal(isNewer(room(), room({ rev: 4 })), false)
  assert.equal(isNewer(room(), room({ rev: 5 })), true)
  assert.equal(isNewer(room(), room({ id: 'x', rev: 1 })), true)
  assert.equal(isNewer(null, room()), true)
})
test('why my seat is gone', () => {
  const gone = room({ status: 'finished', host: 'bob', player2: null })
  assert.equal(lostSeat(room(), room(), 'ann'), null)
  assert.equal(lostSeat(room(), { ...gone, result: result({ reason: 'leave', winner: 'bob', loser: 'ann' }) }, 'ann'), 'left')
  assert.equal(lostSeat(room(), { ...gone, result: result({ reason: 'timeout', winner: 'bob', loser: 'ann' }) }, 'ann'), 'timeout')
  assert.equal(lostSeat(room({ status: 'waiting' }), room({ status: 'waiting', player2: null }), 'bob'), 'removed')
  assert.equal(lostSeat(null, gone, 'ann'), null)
})
test('clock', () => {
  assert.deepEqual([0, 999, 61_000, 3_600_000, -5, NaN].map(clock), ['0:00', '0:00', '1:01', '1:00:00', '0:00', '0:00'])
})
test('sounds: a stone is a short click, and mute is remembered', () => {
  const store = new Map()
  globalThis.localStorage = { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) }
  assert.ok(cueSeconds(CUES.stone) < 0.15)
  const sound = createGomokuSound(undefined)
  assert.equal(sound.play('stone'), false, 'silent before a tap')
  sound.setOn(false)
  assert.equal(store.get(SOUND_KEY), 'off')
  assert.equal(createGomokuSound(undefined).on, false)
})
