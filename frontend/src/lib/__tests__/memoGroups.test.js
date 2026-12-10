import { test } from 'node:test'
import assert from 'node:assert/strict'
import { groupByDue, dueGroup, addDays, isSectionedView } from '../memoGroups.js'

const TODAY = '2026-12-10'
const m = (id, due_date) => ({ id, due_date })

test('addDays crosses month and year ends on the calendar', () => {
  assert.equal(addDays('2026-01-30', 3), '2026-02-02')
  assert.equal(addDays('2026-12-31', 1), '2027-01-01')
  assert.equal(addDays('2028-02-28', 1), '2028-02-29')
  assert.equal(addDays('2026-03-07', 1), '2026-03-08')   // Chicago DST day, no drift
})

test('dueGroup buckets relative to today', () => {
  assert.equal(dueGroup(null, TODAY), 'nodate')
  assert.equal(dueGroup('2026-12-09', TODAY), 'overdue')
  assert.equal(dueGroup('2026-12-10', TODAY), 'today')
  assert.equal(dueGroup('2026-12-11', TODAY), 'tomorrow')
  assert.equal(dueGroup('2026-12-12', TODAY), 'week')
  assert.equal(dueGroup('2026-12-17', TODAY), 'week')      // today + 7 is still "within 7 days"
  assert.equal(dueGroup('2026-12-18', TODAY), 'later')
  assert.equal(dueGroup('2026-12-10T15:30', TODAY), 'today')  // tolerant of a time part
})

test('groupByDue keeps order, drops empty sections, preserves row order inside', () => {
  const groups = groupByDue([
    m('a', '2026-12-20'), m('b', null), m('c', '2026-12-01'), m('d', '2026-12-10'), m('e', '2026-12-02'),
  ], TODAY)
  assert.deepEqual(groups.map(g => g.key), ['overdue', 'today', 'later', 'nodate'])
  assert.deepEqual(groups[0].items.map(x => x.id), ['c', 'e'])
  assert.deepEqual(groupByDue([], TODAY), [])
  assert.deepEqual(groupByDue(undefined, TODAY), [])
})

test('only inbox / planned / week / project views are sectioned', () => {
  for (const v of ['inbox', 'planned', 'week', 'list']) assert.equal(isSectionedView(v), true, v)
  for (const v of ['today', 'tomorrow', 'completed', null, undefined]) assert.equal(isSectionedView(v), false, String(v))
})
