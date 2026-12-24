import test from 'node:test'
import assert from 'node:assert/strict'
import {
  ROUTE, pollMs, clockSample, betterSample, secondsLeft, phaseProgress, fmtClock,
  sceneFor, pickTaps, seatOf, nameOf, shareUrl, cleanCode, iWon, tapKey,
} from '../cheeseThief.js'

test('polling: 3 s while waiting, talking and on the result; 1 s otherwise', () => {
  for (const p of ['lobby', 'discuss', 'result']) assert.equal(pollMs(p), 3000)
  for (const p of ['prep', 'role', 'night', 'pick', 'recheck', 'vote']) assert.equal(pollMs(p), 1000)
})

test('clock: offset from the midpoint, best sample is the shortest round trip', () => {
  const s = clockSample(1000, 999000, 999200)
  assert.deepEqual(s, { offset: 900, rtt: 200 })
  const kept = betterSample(null, s, 5000)
  assert.equal(kept.at, 5000)
  assert.equal(betterSample(kept, { offset: 0, rtt: 500 }, 6000), kept)
  assert.equal(betterSample(kept, { offset: 0, rtt: 100 }, 6000).rtt, 100)
  assert.equal(betterSample(kept, { offset: 7, rtt: 500 }, 5000 + 60001).offset, 7)
})

test('countdown follows the server clock and never goes below zero', () => {
  assert.equal(secondsLeft(110, 0, 100000), 10)
  assert.equal(secondsLeft(110, 2000, 100000), 8)
  assert.equal(secondsLeft(110, 0, 109100), 1)
  assert.equal(secondsLeft(110, 0, 200000), 0)
  assert.equal(secondsLeft(null, 0, 0), null)
  assert.equal(phaseProgress({ starts_at: 100, ends_at: 110 }, 0, 105000), 0.5)
  assert.equal(phaseProgress({ starts_at: 100, ends_at: 110 }, 0, 999000), 1)
  assert.equal(phaseProgress({ name: 'result' }, 0, 0), 0)
  assert.equal(fmtClock(177), '2:57')
  assert.equal(fmtClock(-3), '0:00')
})

test('the scene only shows public facts: the dish stays covered all night', () => {
  assert.deepEqual(sceneFor(null), { time: 'evening', hour: 0, cheese: 'open', awake: false })
  for (let h = 1; h <= 6; h++) {
    assert.deepEqual(sceneFor({ name: 'night', hour: h }), { time: 'night', hour: h, cheese: 'covered', awake: false })
  }
  assert.equal(sceneFor({ name: 'pick' }).cheese, 'covered')
  assert.equal(sceneFor({ name: 'recheck' }).cheese, 'covered')
  assert.equal(sceneFor({ name: 'discuss' }).cheese, 'gone')
  assert.equal(sceneFor({ name: 'vote' }).time, 'dawn')
  assert.equal(sceneFor({ name: 'result' }).cheese, 'stolen')
})

test('everybody taps as often as the thief has to', () => {
  assert.equal(pickTaps({ accomplice_count: 0 }), 1)
  assert.equal(pickTaps({ accomplice_count: 1 }), 1)
  assert.equal(pickTaps({ accomplice_count: 2 }), 2)
  assert.equal(pickTaps(undefined), 1)
})

test('roster helpers, link and code', () => {
  const players = [{ username: 'a', display_name: 'Ann' }, { username: 'b', display_name: '' }]
  assert.equal(seatOf(players, 'b'), 1)
  assert.equal(seatOf(players, 'zz'), 0)
  assert.equal(nameOf(players, 'a'), 'Ann')
  assert.equal(nameOf(players, 'b'), 'b')
  assert.equal(nameOf(players, 'gone'), 'gone')
  assert.equal(shareUrl('https://x.test', 'AB12'), `https://x.test${ROUTE}?room=AB12`)
  assert.equal(cleanCode(' kg-l2 ea!'), 'KGL2EA')
})

test('who won, from the viewer side', () => {
  const result = { winner: 'thief', players: [
    { username: 't', role: 'thief' }, { username: 'h', role: 'accomplice' }, { username: 's', role: 'sleepy' }] }
  assert.equal(iWon(result, 't'), true)
  assert.equal(iWon(result, 'h'), true)
  assert.equal(iWon(result, 's'), false)
  assert.equal(iWon({ ...result, winner: 'sleepy' }, 's'), true)
  assert.equal(iWon(result, 'nobody'), null)
})

test('tap key changes with the hour and the round', () => {
  const room = { code: 'K', round: 1, phase: { name: 'night', hour: 2 } }
  assert.notEqual(tapKey(room), tapKey({ ...room, phase: { name: 'night', hour: 3 } }))
  assert.notEqual(tapKey(room), tapKey({ ...room, round: 2 }))
})
