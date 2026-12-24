import test from 'node:test'
import assert from 'node:assert/strict'
import { fitTeam } from '../christmas/fit.js'

test('a wide bar gets two reindeer at full height', () => {
  assert.deepEqual(fitTeam(1100, false), { deer: 2, height: 44 })
})

test('a narrow desktop bar scales two reindeer down, then drops to one', () => {
  const tight = fitTeam(150, false)
  assert.equal(tight.deer, 2)
  assert.ok(tight.height >= 30 && tight.height < 44)
  assert.equal(fitTeam(110, false).deer, 1)
})

test('a phone always gets one reindeer, scaled to the gap', () => {
  assert.deepEqual(fitTeam(300, true), { deer: 1, height: 30 })
  const small = fitTeam(62, true)
  assert.equal(small.deer, 1)
  assert.ok(small.height >= 18 && small.height <= 22)
})

test('the team never is wider than the track', () => {
  for (let width = 0; width <= 1400; width += 7) {
    for (const phone of [true, false]) {
      const { deer, height } = fitTeam(width, phone)
      const drawn = deer === 2 ? (height * 244) / 62 : deer === 1 ? (height * 164) / 62 : 0
      assert.ok(drawn <= width, `${drawn} > ${width}`)
    }
  }
})

test('no room means nothing is drawn', () => {
  assert.deepEqual(fitTeam(40, true), { deer: 0, height: 0 })
  assert.deepEqual(fitTeam(0, false), { deer: 0, height: 0 })
})
