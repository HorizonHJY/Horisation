import { test } from 'node:test'
import assert from 'node:assert/strict'
import { starAt, verdictTier, weightedScore } from '../rating.js'

// Same cases as tests/test_places.py, so the preview matches the saved total.
const weights = { rating_value: 25, rating_taste: 50, rating_portion: 25 }
const score = (rating_value, rating_taste, rating_portion) => weightedScore({ rating_value, rating_taste, rating_portion }, weights)

test('weighted total re-weights missing parts; 0 counts, null does not', () => {
  assert.equal(score(4, 5, 3), 4.25)
  assert.equal(score(0, 0, 0), 0)
  assert.equal(score(null, 4, 1), 3)
  assert.equal(score(4, 5, null), 14 / 3)
  assert.equal(score(2, null, 3), 2.5)
  assert.equal(score(null, null, 1.5), 1.5)
  assert.equal(score(null, null, null), null)
  assert.equal(weightedScore({ rating_taste: 4 }, null), null)
})

test('a click picks the half star under it', () => {
  assert.equal(starAt(1, 100), 0.5)
  assert.equal(starAt(10, 100), 0.5)
  assert.equal(starAt(11, 100), 1)
  assert.equal(starAt(65, 100), 3.5)
  assert.equal(starAt(100, 100), 5)
  assert.equal(starAt(-3, 100), 0.5)
  assert.equal(starAt(120, 100), 5)
})

test('the verdict follows the number shown, to one decimal', () => {
  const tiers = { top: [5, 4.8, 4.76], great: [4.74, 4.4, 4.35], good: [4.34, 3.8, 3.76], fair: [3.74, 3, 2.96], poor: [2.94, 0] }
  for (const [tier, scores] of Object.entries(tiers)) for (const n of scores) assert.equal(verdictTier(n), tier, String(n))
})
