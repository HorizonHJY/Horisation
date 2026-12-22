import test from 'node:test'
import assert from 'node:assert/strict'
import * as m from '../weatherScene.js'
test('weatherScene', () => {
  const codes = {
    clear: [0, 1],
    'partly-cloudy': [2],
    overcast: [3],
    fog: [45, 48],
    haze: [],
    windy: [],
    'rain-light': [51, 53, 61, 80],
    'rain-moderate': [55, 63, 81],
    'rain-heavy': [65, 82],
    thunderstorm: [95],
    sleet: [56, 57, 66, 67],
    hail: [96, 99],
    'snow-light': [71, 77, 85],
    'snow-moderate': [73],
    'snow-heavy': [75, 86],
  }
  assert.equal(new Set(m.SCENES).size, 17)
  for (const code of [...Array(100).keys(), null, undefined, 'abc', NaN]) {
    const expected = Object.keys(codes).find((c) => codes[c].includes(code)) ?? 'overcast'
    assert.equal(m.conditionFromWmo(code), expected)
  }
  for (const c of ['clear', 'partly-cloudy', 'overcast']) {
    for (const [w, g] of [
      [39.9, 0],
      [null, null],
      [0, 59.9],
    ])
      assert.equal(m.applyWind(c, w, g), c)
    for (const [w, g] of [
      [40, 0],
      [0, 60],
    ])
      assert.equal(m.applyWind(c, w, g), 'windy')
  }
  assert.equal(m.applyWind('rain-light', 80, 80), 'rain-light')
  for (const [wmo, wind, expected] of [
    [0, 0, 'clear-night'],
    [2, 0, 'partly-cloudy-night'],
    [3, 0, 'overcast'],
    [0, 40, 'windy'],
    [99, 80, 'hail'],
  ])
    assert.equal(m.sceneFor({ wmo, wind, night: true }), expected)
  const at = (time) => new Date('2026-12-22T' + time + ':00-06:00')
  for (const t of ['06:00', '12:00', '17:00'])
    assert.equal(m.isNight(at(t), '2026-12-22T07:12', '2026-12-22T16:46'), t !== '12:00')
  for (const t of ['05:59', '06:00', '17:59', '18:00'])
    assert.equal(m.isNight(at(t)), t === '05:59' || t === '18:00')
})
