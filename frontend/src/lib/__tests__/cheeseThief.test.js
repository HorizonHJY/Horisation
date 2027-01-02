import test from 'node:test'
import assert from 'node:assert/strict'
import { pollMs, sceneFor, stepAt, cueFor, fmtSetting, lookOf, iWon, tapKey, toggleChoice } from '../cheeseThief.js'
import {
  betterSample, cleanCode, clockSample, fmtClock, nameOf, phaseProgress, secondsLeft, sharePath, stepValue,
} from '../partyRoom.js'

test('polling: 3 s while waiting, talking and on the result; 1 s otherwise', () => {
  for (const p of ['lobby', 'discuss', 'result']) assert.equal(pollMs(p), 3000)
  for (const p of ['prep', 'role', 'dusk', 'night', 'pick', 'dawn', 'recheck', 'vote']) assert.equal(pollMs(p), 1000)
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
  assert.deepEqual(sceneFor({ name: 'dusk' }), { time: 'night', hour: 0, cheese: 'covered', awake: false })
  assert.equal(sceneFor({ name: 'pick' }).cheese, 'covered')
  assert.equal(sceneFor({ name: 'dawn' }).time, 'dawn')
  assert.equal(sceneFor({ name: 'recheck' }).time, 'dawn')
  assert.equal(sceneFor({ name: 'discuss' }).cheese, 'gone')
  assert.equal(sceneFor({ name: 'vote' }).time, 'dawn')
  assert.equal(sceneFor({ name: 'result' }).cheese, 'stolen')
})

test('a voiced phase is call, act, close on the server clock', () => {
  const ph = { name: 'night', hour: 3, starts_at: 100, act_starts_at: 105, act_ends_at: 120, ends_at: 124 }
  assert.equal(stepAt(ph, 0, 100000), 'call')
  assert.equal(stepAt(ph, 0, 104999), 'call')
  assert.equal(stepAt(ph, 0, 105000), 'act')
  assert.equal(stepAt(ph, 2000, 118500), 'close')
  assert.equal(stepAt(ph, 0, 123000), 'close')
  assert.equal(stepAt({ name: 'role', starts_at: 1, ends_at: 2, act_starts_at: null, act_ends_at: null }, 0, 0), null)
  assert.equal(stepAt(null, 0, 0), null)
})

test('sixteen calls, chosen by the clock alone', () => {
  const seen = new Set()
  seen.add(cueFor({ name: 'dusk' }, null))
  for (let h = 1; h <= 6; h++) {
    assert.equal(cueFor({ name: 'night', hour: h }, 'call'), `open${h}`)
    assert.equal(cueFor({ name: 'night', hour: h }, 'act'), `open${h}`)
    assert.equal(cueFor({ name: 'night', hour: h }, 'close'), `close${h}`)
    seen.add(`open${h}`); seen.add(`close${h}`)
  }
  seen.add(cueFor({ name: 'pick' }, 'call')); seen.add(cueFor({ name: 'pick' }, 'close'))
  seen.add(cueFor({ name: 'dawn' }, null))
  assert.equal(cueFor({ name: 'pick' }, 'act'), 'pickOpen')
  assert.equal(seen.size, 16)
  for (const name of ['prep', 'role', 'recheck', 'discuss', 'vote', 'result']) assert.equal(cueFor({ name }, null), null)
  assert.equal(cueFor(null, null), null)
})

test('settings step inside the limits the server sent', () => {
  const hour = { min: 5, max: 30, step: 5, default: 5 }
  assert.equal(stepValue(hour, 15, 1), 20)
  assert.equal(stepValue(hour, 15, -1), 10)
  assert.equal(stepValue(hour, 5, -1), null)
  assert.equal(stepValue(hour, 30, 1), null)
  assert.equal(stepValue(undefined, 15, 1), null)
  assert.deepEqual(fmtSetting('discuss', 300), { n: 5, unit: 'minutes' })
  assert.deepEqual(fmtSetting('hour', 15), { n: 15, unit: 'seconds' })
  assert.deepEqual(fmtSetting('vote', 45), { n: 45, unit: 'seconds' })
  assert.equal(fmtSetting('advanced', 0).unit, 'mode0')
  assert.equal(fmtSetting('advanced', 1).unit, 'mode1')
})

test('roster helpers, link and code', () => {
  const players = [{ username: 'a', display_name: 'Ann' }, { username: 'b', display_name: '' }]
  assert.deepEqual(lookOf(0), { coat: 0, accessory: 0 })
  assert.deepEqual(lookOf(26), { coat: 2, accessory: 3 })
  assert.deepEqual(lookOf(63), { coat: 7, accessory: 7 })
  assert.equal(nameOf(players, 'a'), 'Ann')
  assert.equal(nameOf(players, 'b'), 'b')
  assert.equal(nameOf(players, 'gone'), 'gone')
  assert.equal(sharePath('/fun/cheese-thief', 'AB12'), '/fun/cheese-thief?room=AB12')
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

test('a scapegoat wins alone or not at all', () => {
  const players = ['thief', 'accomplice', 'sleepy', 'scapegoat'].map(role => ({ username: role, role }))
  const winners = winner => players.filter(x => iWon({ winner, players }, x.username)).map(x => x.role)
  assert.deepEqual(winners('scapegoat'), ['scapegoat'])
  assert.deepEqual(winners('sleepy'), ['sleepy'])
  assert.deepEqual(winners('thief'), ['thief', 'accomplice'])
})

test('tap key changes with the hour and the round', () => {
  const room = { code: 'K', round: 1, phase: { name: 'night', hour: 2 } }
  assert.notEqual(tapKey(room), tapKey({ ...room, phase: { name: 'night', hour: 3 } }))
  assert.notEqual(tapKey(room), tapKey({ ...room, round: 2 }))
})

test('the thief can change the choice until it is confirmed', () => {
  assert.deepEqual(toggleChoice([], 'a', 1), ['a'])
  assert.deepEqual(toggleChoice(['a'], 'a', 1), [])            // tapped again: let go
  assert.deepEqual(toggleChoice(['a'], 'b', 1), ['b'])         // one to pick: the new one takes its place
  assert.deepEqual(toggleChoice(['a'], 'b', 2), ['a', 'b'])
  assert.deepEqual(toggleChoice(['a', 'b'], 'c', 2), ['b', 'c'])
  assert.deepEqual(toggleChoice(['a', 'b'], 'a', 2), ['b'])
})
