import { test } from 'node:test'
import assert from 'node:assert/strict'
import { groupPlaces } from '../placeGroups.js'

const categories = ['restaurant', 'trail', 'guide'].map(slug => ({ slug }))
const cuisines = ['chinese', 'japanese', 'other'].map(slug => ({ slug }))
const place = (id, category, cuisine, score = null, created_at = '2026-12-10T00:00:00Z') => ({ id, category, cuisine, score, created_at })

test('fixed category / cuisine order, empty sections omitted, rows not mutated', () => {
  const rows = [place('trail', 'trail', null), place('japan', 'restaurant', 'japanese', 5), place('china', 'restaurant', 'chinese', 1)]
  const copy = structuredClone(rows)
  const groups = groupPlaces(rows, categories, cuisines)
  assert.deepEqual(groups.map(g => g.slug), ['restaurant', 'trail'])
  assert.deepEqual(groups[0].cuisines.map(c => c.slug), ['chinese', 'japanese'])
  assert.deepEqual(groups[1].cuisines, [])
  assert.deepEqual(rows, copy)
})

test('best unrounded total first, newer first on a tie, unrated last, 0 is a rating', () => {
  const rows = [
    place('none-old', 'restaurant', 'chinese', null, '2026-12-01T00:00:00Z'),
    place('zero', 'restaurant', 'chinese', 0, '2026-12-02T00:00:00Z'),
    place('4.625', 'restaurant', 'chinese', 4.625, '2026-12-30T00:00:00Z'),
    place('tie-old', 'restaurant', 'chinese', 3, '2026-12-04T00:00:00Z'),
    place('none-new', 'restaurant', 'chinese', null, '2026-12-05T00:00:00Z'),
    place('tie-new', 'restaurant', 'chinese', 3, '2026-12-06T00:00:00Z'),
    place('4.667', 'restaurant', 'chinese', 14 / 3, '2026-12-03T00:00:00Z'),
  ].map((row, n) => ({ ...row, sort_order: -n }))   // an old manual position no longer counts
  const order = ['4.667', '4.625', 'tie-new', 'tie-old', 'zero', 'none-new', 'none-old']
  assert.deepEqual(groupPlaces(rows, categories, cuisines)[0].cuisines[0].places.map(p => p.id), order)
  assert.deepEqual(groupPlaces(rows.map(p => ({ ...p, category: 'trail' })), categories, cuisines)[0].places.map(p => p.id), order)
})

test('all empty yields one page-level empty state; guides stay flat', () => {
  assert.deepEqual(groupPlaces([], categories, cuisines), [])
  const groups = groupPlaces([place('guide', 'guide', null)], categories, cuisines)
  assert.equal(groups.length, 1)
  assert.equal(groups[0].places[0].id, 'guide')
  assert.deepEqual(groups[0].cuisines, [])
})
