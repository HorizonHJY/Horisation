import { test } from 'node:test'
import assert from 'node:assert/strict'
import { throwDecision, chicagoDay, readRound, writeRound, remaining, THROW_RATIO, FLICK } from '../swipe.js'

test('a card leaves past 28% of its width, on the side it was dragged to', () => {
  const w = 400, edge = w * THROW_RATIO
  assert.equal(throwDecision(edge, 0, w), 'right')
  assert.equal(throwDecision(-edge, 0, w), 'left')
  assert.equal(throwDecision(edge - 1, 0, w), null)
  assert.equal(throwDecision(-(edge - 1), 0, w), null)
  assert.equal(throwDecision(0, 0, w), null)
})

test('a flick throws a card that has barely moved; a flick back keeps it', () => {
  assert.equal(throwDecision(20, FLICK, 400), 'right')
  assert.equal(throwDecision(-20, -FLICK, 400), 'left')
  assert.equal(throwDecision(20, FLICK - 0.01, 400), null)
  assert.equal(throwDecision(300, -FLICK, 400), null)
  assert.equal(throwDecision(-300, FLICK, 400), null)
})

test('the day is the Chicago calendar day', () => {
  assert.equal(chicagoDay(new Date('2026-12-31T05:59:00Z')), '2026-12-30')
  assert.equal(chicagoDay(new Date('2026-12-31T06:00:00Z')), '2026-12-31')
})

function memory(initial) {
  const data = { ...initial }
  return () => ({ getItem: k => data[k] ?? null, setItem: (k, v) => { data[k] = v } })
}

test('a round is read back the same day and forgotten the next', () => {
  const storage = memory()
  const round = { day: '2026-12-30', skipped: ['a', 'b'], saved: [{ id: 'c', url: 'c.jpg' }] }
  writeRound(round, 'ann', storage)
  assert.deepEqual(readRound('2026-12-30', 'ann', storage), round)
  assert.deepEqual(readRound('2026-12-31', 'ann', storage), { day: '2026-12-31', skipped: [], saved: [] })
})

test('each account has its own round, and so does a guest', () => {
  const storage = memory()
  const empty = { day: 'd', skipped: [], saved: [] }
  const ann = { day: 'd', skipped: ['a'], saved: [{ id: 'c', url: 'c.jpg' }] }
  const guest = { day: 'd', skipped: ['b'], saved: [] }
  writeRound(ann, 'ann', storage)
  assert.deepEqual(readRound('d', 'bob', storage), empty)
  assert.deepEqual(readRound('d', undefined, storage), empty)
  writeRound(guest, undefined, storage)
  assert.deepEqual(readRound('d', undefined, storage), guest)
  assert.deepEqual(readRound('d', 'ann', storage), ann)
})

test('storage that throws or holds rubbish reads as an empty round', () => {
  const empty = { day: 'd', skipped: [], saved: [] }
  const broken = () => { throw new Error('denied') }
  assert.deepEqual(readRound('d', 'ann', broken), empty)
  assert.doesNotThrow(() => writeRound(empty, 'ann', broken))
  assert.deepEqual(readRound('d', 'ann', memory({ 'archbay.swipe.round:ann': '{not json' })), empty)
  assert.deepEqual(readRound('d', 'ann', memory({ 'archbay.swipe.round:ann': '{"day":"d","skipped":7}' })), empty)
  assert.deepEqual(readRound('d', 'ann', memory()), empty)
})

test('what remains is neither skipped nor saved, in deck order, the asked one first', () => {
  const items = ['a', 'b', 'c', 'd'].map(id => ({ id }))
  const round = { day: 'd', skipped: ['b'], saved: [{ id: 'a' }] }
  assert.deepEqual(remaining(items, round).map(i => i.id), ['c', 'd'])
  assert.deepEqual(remaining(items, { ...round, skipped: [] }).map(i => i.id), ['b', 'c', 'd'])
  assert.deepEqual(remaining(items, round, 'd').map(i => i.id), ['d', 'c'])
  assert.deepEqual(remaining(items, round, 'a').map(i => i.id), ['c', 'd'])
})
