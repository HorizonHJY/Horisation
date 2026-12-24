import { test } from 'node:test'
import assert from 'node:assert/strict'
import { NO_DATE, expenseDay, groupExpenses, groupKey, inRange, rangeStart } from '../billGroups.js'

const TODAY = '2026-12-24'
const e = (id, spentAt, amount = 10) => ({ id, spentAt, amount })
const ids = rows => rows.map(r => r.id)

test('expenseDay rejects missing, malformed and impossible dates', () => {
  assert.equal(expenseDay(e(1, '2026-12-01')), '2026-12-01')
  for (const bad of [null, undefined, '', 'soon', '2026-13-01', '2026-02-30']) {
    assert.equal(expenseDay(e(1, bad)), null, String(bad))
  }
})

test('rangeStart counts calendar months back and clamps to the month end', () => {
  assert.equal(rangeStart('1m', TODAY), '2026-11-24')
  assert.equal(rangeStart('3m', TODAY), '2026-09-24')
  assert.equal(rangeStart('1y', TODAY), '2025-12-24')
  assert.equal(rangeStart('all', TODAY), null)
  assert.equal(rangeStart('1m', '2026-03-31'), '2026-02-28')
  assert.equal(rangeStart('1m', '2026-01-15'), '2025-12-15')
  assert.equal(rangeStart('3m', '2026-05-31'), '2026-02-28')
  assert.equal(rangeStart('1y', '2028-02-29'), '2027-02-28')
})

test('inRange includes the cutoff day and future days; undated only under all', () => {
  assert.equal(inRange(e(1, '2026-11-24'), '1m', TODAY), true)
  assert.equal(inRange(e(1, '2026-11-23'), '1m', TODAY), false)
  assert.equal(inRange(e(1, '2027-01-05'), '1m', TODAY), true)
  assert.equal(inRange(e(1, null), '1y', TODAY), false)
  assert.equal(inRange(e(1, 'soon'), '1y', TODAY), false)
  assert.equal(inRange(e(1, null), 'all', TODAY), true)
})

test('groupKey names the group a saved expense lands in', () => {
  assert.equal(groupKey(e(1, '2026-01-20'), 'month'), '2026-01')
  assert.equal(groupKey(e(1, '2026-01-20')), '2026-01-20')
  assert.equal(groupKey(e(1, ''), 'month'), NO_DATE)
})

test('month groups are newest first with undated last, a count and a cent-exact subtotal', () => {
  const input = [e(1, '2026-11-02', 0.1), e(2, null, 5), e(3, '2026-12-01', 7), e(4, '2025-12-30', 1),
    e(5, '2026-11-20', '0.2'), e(6, 'soon', 'x')]
  const groups = groupExpenses(input, 'month')
  assert.deepEqual(groups.map(g => g.key), ['2026-12', '2026-11', '2025-12', NO_DATE])
  assert.deepEqual(groups.map(g => ids(g.items)), [[3], [5, 1], [4], [2, 6]])
  assert.deepEqual(groups.map(g => g.total), [7, 0.3, 1, 5])
  assert.deepEqual(ids(input), [1, 2, 3, 4, 5, 6], 'input order untouched')
})

test('day groups keep the given order inside a day', () => {
  const groups = groupExpenses([e(1, '2026-12-01'), e(2, '2026-12-02'), e(3, '2026-12-01')])
  assert.deepEqual(groups.map(g => [g.key, ids(g.items)]), [['2026-12-02', [2]], ['2026-12-01', [1, 3]]])
  assert.deepEqual(groupExpenses(null), [])
})
