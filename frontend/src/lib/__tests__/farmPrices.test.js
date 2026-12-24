import { test } from 'node:test'
import assert from 'node:assert/strict'
import { chartGeometry, createHistoryStore, priceStats, priceTicks } from '../farmPrices.js'

const series = prices => prices.map((price, i) => ({ day: `2026-12-${String(i + 1).padStart(2, '0')}`, price }))

test('stats read the first and last day, not the extremes, for the change', () => {
  assert.deepEqual(priceStats(series([10, 14, 8, 12])), { first: 10, last: 12, min: 8, max: 14, change: 20 })
  assert.equal(priceStats(series([1, 1, 1])).change, 0)
})
test('no points and one point are both safe', () => {
  assert.equal(priceStats([]), null)
  const chart = chartGeometry(series([12]), { width: 330, height: 190 })
  assert.equal(chart.dots.length, 1)
  assert.ok(Number.isFinite(chart.dots[0].x) && Number.isFinite(chart.dots[0].y))
  assert.deepEqual(chart.xTicks.map(tick => tick.index), [0])
  assert.equal(chart.indexAt(200), 0)
  assert.equal(priceStats(series([12])).change, 0)
})
test('the axis is whole coins, covers the data and leaves room around a flat line', () => {
  assert.deepEqual(priceTicks(1, 1), [0, 1, 2])
  for (const [min, max] of [[1, 2], [4, 5], [17, 23], [36, 48], [54, 72], [540, 720]]) {
    const ticks = priceTicks(min, max)
    assert.ok(ticks.every(Number.isInteger) && ticks[0] <= min && ticks.at(-1) >= max, `${min}-${max}: ${ticks}`)
    assert.ok(ticks.length >= 2 && ticks.length <= 5, `${min}-${max}: ${ticks}`)
  }
})
test('points stay inside the frame and day labels never crowd at any width', () => {
  for (const width of [260, 330, 390, 760]) for (const n of [7, 30]) {
    const points = series(Array.from({ length: n }, (_, i) => 50 + (i * 7) % 20))
    const chart = chartGeometry(points, { width, height: 190 })
    assert.equal(chart.dots.length, n)
    assert.ok(chart.dots.every(d => d.x >= chart.left && d.x <= chart.right && d.y >= chart.top && d.y <= chart.bottom))
    assert.equal(chart.xTicks.at(-1).index, n - 1, 'today is always labelled')
    chart.xTicks.slice(1).forEach((tick, i) => assert.ok(tick.x - chart.xTicks[i].x >= 61, `${width}/${n}: ${tick.x - chart.xTicks[i].x}`))
    assert.equal(chart.indexAt(-50), 0)
    assert.equal(chart.indexAt(width + 50), n - 1)
    assert.equal(chart.indexAt(chart.dots[3].x + 1), 3)
  }
})
test('an answer is asked for once per crop, range and day; failures are not kept', async () => {
  const calls = []
  let ok = false
  const store = createHistoryStore(async path => { calls.push(path); return { ok, today: '2026-12-24', points: [] } })
  assert.equal((await store.load('corn', 7, '2026-12-24')).ok, false)
  assert.equal(store.peek('corn', 7, '2026-12-24'), null)
  ok = true
  await Promise.all([store.load('corn', 7, '2026-12-24'), store.load('corn', 7, '2026-12-24')])
  await store.load('corn', 7, '2026-12-24')
  assert.equal(calls.length, 2)
  assert.equal(calls[1], '/api/farm/prices/history?crop=corn&days=7')
  assert.ok(store.peek('corn', 7, '2026-12-24'))
  await store.load('corn', 30, '2026-12-24')
  await store.load('corn', 7, '2026-12-25')
  assert.equal(calls.length, 4)
  assert.equal(store.peek('corn', 7, '2026-12-25'), null, 'yesterday’s answer is not kept for a new day')
})
