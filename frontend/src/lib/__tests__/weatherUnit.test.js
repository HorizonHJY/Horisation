import test from 'node:test'
import assert from 'node:assert/strict'
import * as m from '../weatherUnit.js'
test('weatherUnit', () => {
  assert.equal(m.TEMP_UNIT_KEY, 'archbay.weather.tempUnit')
  assert.equal(m.readUnit(), 'c')
  globalThis.localStorage = { getItem: () => 'bad' }
  assert.equal(m.readUnit(), 'c')
  delete globalThis.localStorage
  assert.equal(m.cToF(13), 55)
  assert.equal(m.fToC(56), 13)
  assert.equal(m.fToC(-40), -40)
  assert.equal(m.temperature({ temp_c: 13, temp_f: 56 }, 'temp', 'f'), 56)
})
