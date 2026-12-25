import assert from 'node:assert/strict'
import test from 'node:test'
import { countryName, countryOptions } from '../countries.js'

test('countries are named and sorted in the reader\'s language', () => {
  assert.equal(countryName('JP', 'zh'), '\u65e5\u672c')
  assert.equal(countryName('JP', 'en'), 'Japan')
  assert.equal(countryName('not a code', 'en'), 'not a code')
  assert.deepEqual(countryOptions(['US', 'JP', 'FR'], 'en').map(c => c.code), ['FR', 'JP', 'US'])
  assert.deepEqual(countryOptions(['US', 'JP', 'FR'], 'zh').map(c => c.name), ['\u6cd5\u56fd', '\u7f8e\u56fd', '\u65e5\u672c'])
})
