// Run with: npm test (from frontend/) — plain ES modules, no bundler needed.
//
// My Listings order: status groups are fixed, the sort control only flips the
// dates inside a group. The date stamp is a calendar day, never a clock time.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  MINE_SORT_CODES, MINE_SORT_DEFAULT, MINE_STATUS_RANK,
  statusRank, filterMyListings, sortMyListings, listingDateOnly,
} from '../myListings.js'

const row = (id, status, created_at) => ({ id, status, created_at })

// active ×2, reserved, paused, sold, removed — deliberately shuffled, and the
// active pair is out of date order so the within-group sort has to do work.
const ROWS = [
  row('sold-old',    'sold',     '2026-10-01T09:00:00'),
  row('active-new',  'active',   '2026-12-08T10:00:00'),
  row('removed',     'removed',  '2026-12-07T10:00:00'),
  row('paused',      'paused',   '2026-11-20T10:00:00'),
  row('active-old',  'active',   '2026-09-15T10:00:00'),
  row('reserved',    'reserved', '2026-12-01T10:00:00'),
  row('sold-new',    'sold',     '2026-12-05T09:00:00'),
]

test('sort codes: Newest is the default and Oldest is the only other option', () => {
  assert.deepEqual(MINE_SORT_CODES, ['newest', 'oldest'])
  assert.equal(MINE_SORT_DEFAULT, 'newest')
})

test('status rank: active before reserved before paused before sold before removed', () => {
  assert.deepEqual(
    ['active', 'reserved', 'paused', 'sold', 'removed'].map(statusRank),
    [0, 1, 2, 3, 4],
  )
  assert.ok(statusRank('something_new_from_the_server') > MINE_STATUS_RANK.removed,
    'An unknown status sorts after every known one, not first')
  assert.ok(statusRank(undefined) > MINE_STATUS_RANK.removed)
})

test('Newest: status groups first, then newest created_at inside each group', () => {
  assert.deepEqual(sortMyListings(ROWS, 'newest').map(l => l.id), [
    'active-new', 'active-old',   // active
    'reserved',
    'paused',
    'sold-new', 'sold-old',       // sold
    'removed',
  ])
})

test('Oldest flips the dates inside each group but never the group order', () => {
  const ids = sortMyListings(ROWS, 'oldest').map(l => l.id)
  assert.deepEqual(ids, [
    'active-old', 'active-new',
    'reserved',
    'paused',
    'sold-old', 'sold-new',
    'removed',
  ])
  // The guarantee that matters: a sold row can never climb above an active one.
  assert.ok(ids.indexOf('sold-old') > ids.indexOf('active-new'))
  assert.ok(ids.indexOf('removed') === ids.length - 1)
})

test('Oldest is the exact reverse of Newest within one status group', () => {
  const sold = ROWS.filter(l => l.status === 'sold')
  const newest = sortMyListings(sold, 'newest').map(l => l.id)
  const oldest = sortMyListings(sold, 'oldest').map(l => l.id)
  assert.deepEqual(oldest, [...newest].reverse())
})

test('an unknown or missing sort value behaves as Newest', () => {
  const newest = sortMyListings(ROWS, 'newest').map(l => l.id)
  assert.deepEqual(sortMyListings(ROWS).map(l => l.id), newest)
  assert.deepEqual(sortMyListings(ROWS, 'whatever').map(l => l.id), newest)
})

test('sort does not mutate the caller array and survives bad input', () => {
  const input = [...ROWS]
  sortMyListings(input, 'oldest')
  assert.deepEqual(input.map(l => l.id), ROWS.map(l => l.id))
  assert.deepEqual(sortMyListings(null), [])
  assert.deepEqual(sortMyListings(undefined, 'oldest'), [])
})

test('rows with no created_at sort last in their group, in a stable id order', () => {
  const rows = [row('b', 'active', null), row('a', 'active', null), row('dated', 'active', '2026-01-01T00:00:00')]
  assert.deepEqual(sortMyListings(rows, 'newest').map(l => l.id), ['dated', 'a', 'b'])
  // Oldest puts the undated pair first, still in the same stable id order.
  assert.deepEqual(sortMyListings(rows, 'oldest').map(l => l.id), ['a', 'b', 'dated'])
})

test('the status chip narrows the set; all keeps every row', () => {
  assert.equal(filterMyListings(ROWS, 'all').length, ROWS.length)
  assert.equal(filterMyListings(ROWS).length, ROWS.length)
  assert.deepEqual(filterMyListings(ROWS, 'sold').map(l => l.id), ['sold-old', 'sold-new'])
  assert.deepEqual(filterMyListings(ROWS, 'nothing-has-this'), [])
  assert.deepEqual(filterMyListings(null, 'sold'), [])
})

test('filter then sort: the chip picks the rows, the sort orders them', () => {
  const sold = sortMyListings(filterMyListings(ROWS, 'sold'), 'newest')
  assert.deepEqual(sold.map(l => l.id), ['sold-new', 'sold-old'])
})

test('listing date is the calendar day only, with no clock time', () => {
  assert.equal(listingDateOnly('2026-12-08T22:41:07'), '2026-12-08')
  assert.equal(listingDateOnly('2026-12-08T22:41:07.123456'), '2026-12-08')
  assert.equal(listingDateOnly('2026-12-08 22:41:07'), '2026-12-08')
  assert.equal(listingDateOnly('2026-12-08'), '2026-12-08')
  for (const iso of ['2026-12-08T22:41:07', '2026-01-01T00:00:00', '2026-12-31T23:59:59']) {
    assert.match(listingDateOnly(iso), /^\d{4}-\d{2}-\d{2}$/, `${iso} must render as a bare date`)
    assert.ok(!/[:]/.test(listingDateOnly(iso)), `${iso} must not render a time`)
  }
})

test('an unzoned timestamp is UTC and renders the Chicago calendar day', () => {
  // 00:30 UTC is still the previous evening in America/Chicago; 23:30 UTC is
  // that afternoon. Both use the shared UTC parser, not the written date.
  assert.equal(listingDateOnly('2026-12-08T00:30:00'), '2026-12-07')
  assert.equal(listingDateOnly('2026-12-08T23:30:00'), '2026-12-08')
  assert.equal(listingDateOnly('2026-12-08'), '2026-12-08')
})

test('a zoned timestamp is converted to the app timezone', () => {
  // 03:00 UTC is still the previous evening in America/Chicago.
  assert.equal(listingDateOnly('2026-12-09T03:00:00Z'), '2026-12-08')
  assert.equal(listingDateOnly('2026-12-09T12:00:00Z'), '2026-12-09')
})

test('a missing or unparseable date renders as nothing rather than Invalid Date', () => {
  assert.equal(listingDateOnly(null), '')
  assert.equal(listingDateOnly(undefined), '')
  assert.equal(listingDateOnly(''), '')
  assert.equal(listingDateOnly('not a date'), 'not a date')
})
