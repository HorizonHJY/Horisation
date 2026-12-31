import test from 'node:test'
import assert from 'node:assert/strict'
import { PERCH, advance, newCat, place, stepOf } from '../petRounds.js'

const DT = 1 / 30, WIDTH = 27
/** Run for `s` seconds; returns what it did, one entry per change. */
function watch(cat, s, alone = false, look = () => {}) {
  const seen = []
  for (let t = 0; t < s; t += DT) {
    const now = `${cat.spot} ${stepOf(cat, alone).clip}`
    if (seen.at(-1) !== now) seen.push(now)
    look(cat)
    advance(cat, DT, { width: WIDTH, alone })
  }
  return seen
}

test('it starts asleep on the navigation bar, and wakes up soon the first time', () => {
  const cat = newCat()
  assert.deepEqual([cat.spot, cat.x, stepOf(cat).clip], ['nav', PERCH, 'sleep'])
  assert.deepEqual(watch(cat, 11), ['nav sleep'])
  assert.deepEqual(watch(cat, 4).slice(0, 2), ['nav sleep', 'nav stretch'])
})

test('one round: off the bar, through the top bar, back to the nap', () => {
  const cat = newCat()
  assert.deepEqual(watch(cat, 60),
    ['nav sleep', 'nav stretch', 'nav run', 'topbar run', 'topbar sit', 'topbar run', 'nav run', 'nav sleep'])
  assert.equal(cat.x, PERCH)
})

test('it changes lanes only out of sight, and never strays further', () => {
  const cat = newCat()
  let last = { ...cat }
  watch(cat, 200, false, (c) => {
    if (c.spot !== last.spot) for (const { x } of [c, last]) assert.ok(x < -0.05 || x > 1.05, `in view at ${x}`)
    else assert.ok(Math.abs(c.x - 0.5) < 0.62, `x ${c.x}`)
    last = { ...c }
  })
})

test('it comes in from just out of sight, however wide the lane is', () => {
  for (const width of [17, 77]) {
    const cat = place({}, 'topbar')
    advance(cat, 1e-6, { width })
    assert.equal(Math.round(cat.x * width * 100), -260)
  }
})

test('with no top bar to go to it sleeps on, with no navigation bar it naps in the top bar', () => {
  assert.deepEqual(watch(newCat(), 200, true), ['nav sleep'])
  assert.deepEqual(watch(place({}, 'topbar'), 30, true), ['topbar run', 'topbar sleep'])
})
