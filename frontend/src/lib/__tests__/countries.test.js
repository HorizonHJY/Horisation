import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import en from '../../i18n/en.js'
import zh from '../../i18n/zh.js'
import { US_STATES, countryName, countryOptions, placeChoices, placeGroups, placeLabel, placeName, placeOptions, regionFor, regionList } from '../countries.js'
import { REGIONS } from '../../i18n/regions.js'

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
  assert.equal(placeName('US', 'Arkansas', 'zh', t), '\u963f\u80af\u8272\u5dde')
  assert.equal(placeName('US', 'Chicago', 'zh', t), 'Chicago')
  const say = (key, vars) => vars ? zh.travel.place.replace(/{(\w+)}/g, (_, k) => vars[k]) : t(key)
  assert.equal(placeLabel('JP', 'Uji', 'zh', say), '\u65e5\u672c Uji')
  assert.equal(placeLabel('JP', '', 'zh', say), '\u65e5\u672c')
  assert.equal(placeName('JP', 'Washington', 'zh', t), 'Washington')
  assert.deepEqual(placeOptions('JP', ['Osaka', 'Kyoto'], 'en', t).map(p => p.value), ['Kyoto', 'Osaka'])
})

test('every country of the list has its regions, but for the ones too small for it', () => {
  const py = readFileSync(new URL('../../../../Backend/Controller/travel_guide_db.py', import.meta.url), 'utf8')
  const countries = py.match(/COUNTRIES = [^A-Z]*([A-Z\s'"()]+)/)[1].match(/\b[A-Z]{2}\b/g)
  assert.ok(countries.length > 40)
  assert.deepEqual(countries.filter(c => !regionList(c).length).sort(), ['HK', 'MC', 'MO', 'MT', 'SG', 'VA'])
  for (const c of Object.keys(REGIONS)) {
    assert.ok(countries.includes(c), c)
    for (const row of REGIONS[c].split('|')) assert.match(row, /^[^=]{2,60}=[^=]{1,60}$/)
    assert.equal(new Set(regionList(c)).size, REGIONS[c].split('|').length, c)
    for (const row of REGIONS[c].split('|')) for (const name of row.split('=')) assert.equal(regionFor(c, name), row.split('=')[0])
  }
  assert.equal(regionList('CN').length, 31)
  assert.equal(regionList('JP').length, 47)
  assert.equal(regionList('FR').length, 18)
  assert.equal(regionList('US'), US_STATES)
  for (const c of ['constructor', '__proto__', '']) assert.deepEqual(regionList(c), [])
})

test('a region is stored in English and named in the reader\'s language', () => {
  const t = () => ''
  assert.equal(placeName('CN', 'Fujian', 'zh', t), '\u798f\u5efa\u7701')
  assert.equal(placeName('CN', 'Fujian', 'en', t), 'Fujian')
  assert.equal(placeName('CN', '\u798f\u5efa', 'en', t), '\u798f\u5efa')
  assert.equal(placeName('SG', 'Sentosa', 'zh', t), 'Sentosa')
})

test('what somebody typed is matched to its region', () => {
  for (const typed of ['\u798f\u5efa', '\u798f\u5efa\u7701', 'fujian', 'Fujian']) assert.equal(regionFor('CN', typed), 'Fujian')
  assert.equal(regionFor('CN', '\u5e7f\u897f'), 'Guangxi')
  assert.equal(regionFor('CN', '\u65b0\u7586'), 'Xinjiang')
  assert.equal(regionFor('JP', '\u4eac\u90fd'), 'Kyoto')
  assert.equal(regionFor('JP', '\u5317\u6d77\u9053'), 'Hokkaido')
  assert.equal(regionFor('FR', 'ile de france'), 'Île-de-France')
  for (const typed of ['\u53a6\u95e8', '', '\u7701']) assert.equal(regionFor('CN', typed), '')
  assert.equal(regionFor('TW', '\u5609\u4e49'), '')      // the city or the county
  assert.equal(regionFor('US', 'Chicago'), '')
  assert.equal(regionFor('SG', 'Sentosa'), '')
  assert.equal(regionFor('constructor', 'name'), '')
  // The city, not the district around it; and the capital of the Philippines.
  assert.equal(regionFor('BG', '\u7d22\u83f2\u4e9a'), 'Sofia')
  assert.equal(regionFor('PH', 'metro manila'), 'Metro Manila')
  // Letters that carry no accent to drop, and points.
  for (const [c, typed, region] of [['VN', '\u0110\u00e0 N\u1eb5ng', 'Da Nang'], ['TR', 'Diyarbakir', 'Diyarbak\u0131r'],
    ['PL', 'Lodz', '\u0141\u00f3d\u017a'], ['CH', 'St Gallen', 'St. Gallen'], ['LT', 'vilnius', 'Vilnius']]) assert.equal(regionFor(c, typed), region)
  // "City" and the like too many, but only where the listed name has no such word.
  for (const [c, typed, region] of [['KR', '\u9996\u5c14\u7279\u522b\u5e02', 'Seoul'], ['KR', '\u5927\u90b1\u5e02', 'Daegu'],
    ['DE', '\u5df4\u4f10\u5229\u4e9a\u5dde', 'Bavaria'], ['TH', '\u66fc\u8c37\u5e02', 'Bangkok'], ['CN', '\u6d77\u5357\u5dde', ''],
    ['BG', '\u7d22\u83f2\u4e9a\u5e02', 'Sofia'], ['BG', '\u7d22\u83f2\u4e9a\u5927\u533a', ''], ['HR', '\u8428\u683c\u52d2\u5e03\u90e1', ''],
    ['MV', '\u9a6c\u7d2f\u73af\u7901', ''], ['MV', '\u9a6c\u7d2f', 'Mal\u00e9']]) assert.equal(regionFor(c, typed), region)
  // Traditional Chinese, and Japanese.
  for (const typed of ['\u6c96\u7e04', '\u6c96\u7e04\u770c', '\u6c96\u7e69\u7e23']) assert.equal(regionFor('JP', typed), 'Okinawa')
  assert.equal(regionFor('JP', '\u6771\u4eac'), 'Tokyo')
  for (const typed of ['\u81fa\u5317', '\u53f0\u5317\u5e02']) assert.equal(regionFor('TW', typed), 'Taipei')
})

test('places outside the list are offered, and nothing twice', () => {
  const cn = placeChoices('CN', ['\u798f\u5efa', '\u53a6\u95e8'], '\u5927\u7406')
  assert.deepEqual(cn.slice(31), ['\u53a6\u95e8', '\u5927\u7406'])
  assert.equal(placeChoices('CN', ['\u53a6\u95e8'], '\u53a6\u95e8').length, 32)
  assert.equal(placeChoices('CN', [], 'Fujian').length, 31)
  assert.deepEqual(placeChoices('SG', ['Sentosa'], ''), ['Sentosa'])
  assert.deepEqual(placeChoices('US', ['Chicago'], 'Boston').slice(51), ['Boston'])
})

test('the guides page searches every spelling of a place at once', () => {
  assert.deepEqual(placeGroups('CN', ['Fujian', '\u53a6\u95e8', '\u798f\u5efa']),
    [{ value: 'Fujian', cities: ['Fujian', '\u798f\u5efa'] }, { value: '\u53a6\u95e8', cities: ['\u53a6\u95e8'] }])
})
