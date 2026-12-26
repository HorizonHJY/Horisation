import assert from 'node:assert/strict'
import test from 'node:test'
import en from '../../i18n/en.js'
import zh from '../../i18n/zh.js'
import { US_STATES, countryName, countryOptions, placeLabel, placeName, placeOptions } from '../countries.js'

test('countries are named and sorted in the reader\'s language', () => {
  assert.equal(countryName('JP', 'zh'), '\u65e5\u672c')
  assert.equal(countryName('JP', 'en'), 'Japan')
  assert.equal(countryName('not a code', 'en'), 'not a code')
  assert.deepEqual(countryOptions(['US', 'JP', 'FR'], 'en').map(c => c.code), ['FR', 'JP', 'US'])
  assert.deepEqual(countryOptions(['US', 'JP', 'FR'], 'zh').map(c => c.name), ['\u6cd5\u56fd', '\u7f8e\u56fd', '\u65e5\u672c'])
})

test('US states are named in both languages; other places stay as typed', () => {
  assert.deepEqual(Object.keys(en.travel.states), US_STATES)
  assert.deepEqual(Object.keys(zh.travel.states), US_STATES)
  const t = key => zh.travel.states[key.split('.').pop()]
  assert.equal(placeName('US', 'Arkansas', t), '\u963f\u80af\u8272\u5dde')
  assert.equal(placeName('US', 'Chicago', t), 'Chicago')
  const say = (key, vars) => vars ? zh.travel.place.replace(/{(\w+)}/g, (_, k) => vars[k]) : t(key)
  assert.equal(placeLabel('JP', 'Kyoto', 'zh', say), '\u65e5\u672c Kyoto')
  assert.equal(placeLabel('JP', '', 'zh', say), '\u65e5\u672c')
  assert.equal(placeName('JP', 'Washington', t), 'Washington')
  assert.deepEqual(placeOptions('JP', ['Osaka', 'Kyoto'], 'en', t).map(p => p.value), ['Kyoto', 'Osaka'])
})
