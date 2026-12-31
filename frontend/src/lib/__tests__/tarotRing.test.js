import test from 'node:test'
import assert from 'node:assert/strict'
import { CARD_PX, OPEN, RIFFLED, coast, coastAt, frontOf, place, riffle, seats, sizeFor, unfold, wrap } from '../tarotRing.js'

const near = (a, b, e = 1e-9) => assert.ok(Math.abs(a - b) < e, `${a} is not ${b}`)

test('all 78 cards stand on the ring, one place each, one of them in front', () => {
  for (const pos of [0, 5, 77, 78, -3, 412]) {
    const all = seats(78, pos)
    assert.equal(new Set(all.map(u => u.toFixed(6))).size, 78)
    assert.deepEqual(all.flatMap((u, i) => (Math.abs(u) < 1e-9 ? [i] : [])), [frontOf(pos, 78)])
  }
})

test('every card can be brought to the front', () => {
  assert.equal(new Set(Array.from({ length: 78 }, (_, p) => frontOf(p, 78))).size, 78)
})

test('a taken card leaves a gap that closes on the next one, evenly round the ring', () => {
  for (const at of [0, 30, 77]) {
    const steps = (open) => {
      const all = seats(77, at, { at, open }).sort((a, b) => a - b)
      return all.map((u, i) => wrap(all[(i + 1) % 77] - u, 77 + open))
    }
    assert.equal(steps(1).filter(d => Math.abs(d - 2) < 1e-9).length, 1)      // the empty place
    assert.equal(steps(1).filter(d => Math.abs(d - 1) < 1e-9).length, 76)
    steps(0).forEach(d => near(d, 1))
    near(seats(77, at, { at, open: 0 })[at % 77], 0)
    seats(77, at, { at, open: 0 }).forEach((u, i) => near(u, seats(77, at)[i]))
  }
})

test('only the front card faces you; all the others stand at the same angle', () => {
  const size = sizeFor(340)
  near(place(0, 78, size).yaw, 0)
  const yaws = seats(78, 0).filter(u => u).map(u => place(u, 78, size).yaw)
  assert.equal(new Set(yaws).size, 1)
  assert.equal(place(0, 78, size, 0).yaw, yaws[0])                              // rolling fast, it stands like the rest
})

test('the front card is drawn over its neighbours, and those over the back', () => {
  const size = sizeFor(1300)
  const z = u => place(u, 78, size).z
  assert.ok(z(0) > z(-1) && z(-1) > z(-10) && z(-10) > z(39 - 1e-6))
  assert.ok(place(0, 78, size).s > place(39, 78, size).s)
})

test('a flick rolls on in its own direction and stops square on a card', () => {
  for (const v of [2, 13, -13, 30, 300]) {
    const c = coast(4.3, v)
    assert.equal(Math.sign(c.to - 4.3), Math.sign(v))
    assert.ok(Number.isInteger(c.to))
    near(coastAt(c, 0), 4.3)
    near(coastAt(c, c.s), c.to)
    if (Math.abs(v) <= 45) near((coastAt(c, 1e-5) - 4.3) / 1e-5, v, 0.01)       // no jolt at release
  }
  assert.ok(coast(0, 26).to > coast(0, 13).to)
  assert.equal(coast(4.3, 0).to, 4)
  assert.equal(coast(4.3, -0.5).to, 4)
})

test('the shuffle starts and ends as one squared pile, then opens fully', () => {
  for (const i of [0, 38, 39, 77]) {
    for (const t of [0, RIFFLED]) assert.deepEqual(Object.values(riffle(i, 78, t)).map(Math.abs), [0, 0, 0])
  }
  assert.ok(riffle(0, 78, 0.27).x < 0 && riffle(77, 78, 0.37).x > 0)
  for (const u of [0, 5, -39]) { near(unfold(u, 78, RIFFLED), 0); near(unfold(u, 78, OPEN), 1) }
})

test('three sizes: phone, desktop, a very wide screen', () => {
  assert.deepEqual([318, 1300, 3300].map(w => sizeFor(w).w), [84, 112, 132])
  assert.ok(CARD_PX > 0)
})
