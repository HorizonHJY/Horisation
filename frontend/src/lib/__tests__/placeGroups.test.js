import { test } from 'node:test'
import assert from 'node:assert/strict'
import { groupPlaces } from '../placeGroups.js'

const categories = ['restaurant', 'trail', 'guide'].map(slug => ({ slug }))
const cuisines = ['chinese', 'japanese', 'other'].map(slug => ({ slug }))
const place = (id, category, cuisine, sort_order = 0, created_at = '2026-12-10') => ({ id, category, cuisine, sort_order, created_at })

test('fixed category / cuisine order, empty sections omitted, row sort preserved', () => {
  const rows = [place('trail', 'trail', null), place('old', 'restaurant', 'chinese'),
    place('japan', 'restaurant', 'japanese', -1), place('new', 'restaurant', 'chinese', 0, '2026-12-11'),
    place('first', 'restaurant', 'chinese', -2)]
  const copy = structuredClone(rows)
  const groups = groupPlaces(rows, categories, cuisines)
  assert.deepEqual(groups.map(g => g.slug), ['restaurant', 'trail'])
  assert.deepEqual(groups[0].cuisines.map(c => c.slug), ['chinese', 'japanese'])
  assert.deepEqual(groups[0].cuisines[0].places.map(p => p.id), ['first', 'new', 'old'])
  assert.deepEqual(groups[1].cuisines, [])
  assert.deepEqual(rows, copy)
})

test('all empty yields one page-level empty state; guides stay flat', () => {
  assert.deepEqual(groupPlaces([], categories, cuisines), [])
  const groups = groupPlaces([place('guide', 'guide', null)], categories, cuisines)
  assert.equal(groups.length, 1)
  assert.equal(groups[0].places[0].id, 'guide')
  assert.deepEqual(groups[0].cuisines, [])
})
