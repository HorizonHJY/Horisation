import test from 'node:test'
import assert from 'node:assert/strict'
import * as m from '../weatherTrend.js'
test('weatherTrend', () => {
  const points = [
    { hi_c: 0, lo_c: -2 },
    { hi_c: 99, is_today: true },
    { hi_c: 10, is_forecast: true },
  ]
  assert.deepEqual(m.trendInsight(points, 'c'), { kind: 'warmer', delta: 10 })
  assert.deepEqual(m.trendInsight(points, 'f'), { kind: 'warmer', delta: 18 })
  points[2].hi_c = -2
  assert.equal(m.trendInsight(points, 'c').kind, 'colder')
  points[2].hi_c = 0
  assert.equal(m.trendInsight(points, 'c').kind, 'flat')
  assert.deepEqual(m.rangeOf(points, 'c'), { hi: 99, lo: -2 })
})
