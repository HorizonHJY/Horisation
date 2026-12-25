// Run with: npm test (from frontend/). Geometry of the dock's ring layout.
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { easeSettle, nearestTurn, restingOffset, ringDistance, ringSlots, ringTwin, ringVisible } from '../dockRing.js'

/** Which page stands in each slot, left to right, for a loop at rest. */
const seen = (n, offset) => {
  const half = (ringSlots(n) - 1) / 2, out = {}
  for (let i = 0; i < n; i++) {
    const d = ringDistance(i, offset, n)
    for (const x of [d, ringTwin(d, n)]) if (Math.abs(x) <= half) { assert.ok(!(x in out), 'one page per slot'); out[x] = i }
  }
  return Array.from({ length: 2 * half + 1 }, (_, k) => out[k - half])
}

test('the current page is in the middle, the rest follow in menu order round the loop', () => {
  assert.deepEqual(seen(5, 0), [3, 4, 0, 1, 2])   // Horizon's example: 4 and 5 show up first
  assert.deepEqual(seen(5, 3), [1, 2, 3, 4, 0])
  assert.deepEqual(seen(3, 1), [0, 1, 2])
  assert.deepEqual(seen(7, 0), [5, 6, 0, 1, 2])
})

test('an even loop shows the page opposite the middle on both sides: never an empty slot', () => {
  assert.deepEqual(seen(4, 0), [2, 3, 0, 1, 2])
  assert.deepEqual(seen(2, 0), [1, 0, 1])
  for (const n of [2, 3, 4, 5, 6, 7]) for (let o = -n; o <= 2 * n; o++) assert.ok(seen(n, o).every(i => i !== undefined), `n=${n} o=${o}`)
})

test('mid-turn no page jumps while it can be seen', () => {
  for (const n of [2, 3, 4, 5, 6, 7]) for (let i = 0; i < n; i++) for (let o = 0; o < n; o += 0.01) {
    const at = (x) => { const d = ringDistance(i, x, n); return [d, ringTwin(d, n)].filter(v => ringVisible(v, n)) }
    for (const v of at(o)) if (ringVisible(Math.abs(v) + 0.02, n)) assert.ok(at(o + 0.01).some(w => Math.abs(w - (v - 0.01)) < 1e-6), `n=${n} i=${i} o=${o}`)
  }
})

test('turning takes the short way and works from any number of turns', () => {
  assert.equal(nearestTurn(0, 4, 5), -1)
  assert.equal(nearestTurn(0, 2, 5), 2)
  assert.equal(nearestTurn(7, 0, 5), 5)
  assert.equal(nearestTurn(-3, 2, 5), -3)
})

test('letting go rests on a whole slot; a flick adds at most two', () => {
  assert.equal(restingOffset(1.4), 1)
  assert.equal(restingOffset(1.6), 2)
  assert.equal(restingOffset(1, 0.008), 2)
  assert.equal(restingOffset(1, 9), 3)
  assert.equal(restingOffset(1, -9), -1)
})

test('the settle curve starts at 0, ends at 1 and overshoots only a little', () => {
  assert.ok(Math.abs(easeSettle(0)) < 1e-9)
  assert.equal(easeSettle(1), 1)
  const peak = Math.max(...Array.from({ length: 100 }, (_, k) => easeSettle(k / 100)))
  assert.ok(peak > 1 && peak < 1.08, String(peak))
})
