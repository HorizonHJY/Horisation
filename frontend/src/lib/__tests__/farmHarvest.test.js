import { test } from 'node:test'
import assert from 'node:assert/strict'
import { harvestSummary, ripePlots } from '../farmHarvest.js'

const now = Date.UTC(2026, 11, 24, 12)
const at = ms => new Date(now + ms).toISOString()

test('only plots the server calls ripe are counted, never one whose local countdown ended', () => {
  const plots = [
    { slot: 0, crop: 'carrot', state: 'ripe', ready_at: at(-1000) },
    { slot: 1, crop: 'wheat', state: 'growing', ready_at: at(-1000) },
    { slot: 2, crop: 'corn', state: 'growing', ready_at: at(1000) },
    { slot: 3, crop: null, state: 'empty' },
    { slot: 4, crop: null, state: 'withered_cleared' },
    { slot: 5, crop: 'durian', state: 'ripe', durian: { next_fruit_at: at(-1000) } },
  ]
  assert.deepEqual(ripePlots(plots, now).map(p => p.slot), [0, 5])
  assert.deepEqual(ripePlots(undefined, now), [])
})
test('a batch is summed per crop in harvest order and skipped plots per reason', () => {
  const summary = harvestSummary({
    harvested: [{ slot: 0, crop: 'wheat', gained: 8 }, { slot: 1, crop: 'carrot', gained: 10 }, { slot: 3, crop: 'wheat', gained: 10 }],
    skipped: [{ slot: 4, code: 'WAREHOUSE_FULL' }, { slot: 5, code: 'WAREHOUSE_FULL' }],
  })
  assert.deepEqual(summary, { plots: 3, crops: [{ crop: 'wheat', n: 18 }, { crop: 'carrot', n: 10 }], skipped: [{ code: 'WAREHOUSE_FULL', count: 2 }] })
  assert.deepEqual(harvestSummary(), { plots: 0, crops: [], skipped: [] })
})
