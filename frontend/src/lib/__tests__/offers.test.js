import { test } from 'node:test'
import assert from 'node:assert/strict'
import { offerBounds, validateOfferAmount, offerDelta, isOfferExpired, groupOffers } from '../offers.js'

const now = Date.parse('2026-12-17T12:00:00Z')
const future = '2026-12-20T12:00:00Z'

test('amount bounds mirror server: positive, finite, two decimals, not list, at most double', () => {
  assert.deepEqual(offerBounds(120), { min: 0.01, max: 240, step: 0.01 })
  for (const value of ['', ' ', null, undefined, true, [], {}, 0, -1, NaN, Infinity, '1e400', 'no']) {
    assert.equal(validateOfferAmount(value, 120), 'OFFER_AMOUNT_INVALID', String(value))
  }
  assert.equal(validateOfferAmount('0.001', 120), 'OFFER_AMOUNT_PRECISION')
  assert.equal(validateOfferAmount(12.345, 120), 'OFFER_AMOUNT_PRECISION')
  assert.equal(validateOfferAmount('120.00', 120), 'OFFER_EQUALS_PRICE')
  assert.equal(validateOfferAmount(240.01, 120), 'OFFER_TOO_HIGH')
  for (const value of [0.01, 19.99, '100.10', 130, 240, 0.29]) assert.equal(validateOfferAmount(value, 120), null)
  assert.equal(validateOfferAmount(0.58, 0.29), null, 'float precision must not reject a valid cent amount')
  assert.equal(validateOfferAmount(0.67, 0.333), 'OFFER_TOO_HIGH', 'do not round the server cap upward')
  assert.equal(validateOfferAmount(0.66, 0.333), null)
})

test('delta is a signed rounded percentage and avoids zero-price division', () => {
  assert.equal(offerDelta(85, 100), -15)
  assert.equal(offerDelta(125, 100), 25)
  assert.equal(offerDelta(100, 100), 0)
  assert.equal(offerDelta(1, 0), null)
  assert.equal(offerDelta(NaN, 100), null)
})

test('expiry handles explicit status, naive UTC, and the exact server boundary', () => {
  assert.equal(isOfferExpired({ status: 'expired' }, now), true)
  assert.equal(isOfferExpired({ status: 'pending', expires_at: '2026-12-17T11:59:59' }, now), true)
  assert.equal(isOfferExpired({ status: 'pending', expires_at: '2026-12-17T12:00:00Z' }, now), false)
  assert.equal(isOfferExpired({ status: 'pending', expires_at: future }, now), false)
  assert.equal(isOfferExpired({ status: 'accepted', expires_at: '2026-01-01T00:00:00Z' }, now), false)
})

test('grouping excludes stale pending rows and sorts each group newest first without mutating', () => {
  const rows = [
    { id: 'old', status: 'pending', expires_at: future, created_at: '2026-12-16T10:00:00Z' },
    { id: 'expired', status: 'pending', expires_at: '2026-12-16T10:00:00Z', created_at: '2026-12-14T10:00:00Z' },
    { id: 'new', status: 'pending', expires_at: future, created_at: '2026-12-17T10:00:00Z' },
    { id: 'accepted', status: 'accepted', expires_at: future, created_at: '2026-12-15T10:00:00Z' },
  ]
  const grouped = groupOffers(rows, now)
  assert.deepEqual(grouped.pending.map(r => r.id), ['new', 'old'])
  assert.deepEqual(grouped.history.map(r => r.id), ['accepted', 'expired'])
  assert.deepEqual(rows.map(r => r.id), ['old', 'expired', 'new', 'accepted'])
  assert.deepEqual(groupOffers(undefined, now), { pending: [], history: [] })
})
