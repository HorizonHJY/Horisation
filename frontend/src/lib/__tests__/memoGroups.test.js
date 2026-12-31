import { test } from 'node:test'
import assert from 'node:assert/strict'
import { applyRepeat, groupByDue, dueGroup, addDays, viewRows, tagsOf, tagFields, quickDates, dateLabel } from '../memoGroups.js'
import { makeFmt } from '../../i18n/fmt.js'
import { translate } from '../../i18n/dict.js'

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

test('a view keeps its own memos; everything open is under one of them', () => {
  const rows = [
    m('late', '2026-12-09'), m('now', '2026-12-10'), m('next', '2026-12-11'), m('soon', '2026-12-17'), m('far', '2026-12-18'), m('none', null),
    { ...m('milk', null), type: 'grocery' }, { ...m('cake', '2026-12-10'), type: 'grocery', list_id: 'p' }, { ...m('trip', null), list_id: 'p' },
  ]
  const open = (v) => viewRows(v, rows, TODAY).open.map(x => x.id)
  assert.deepEqual(open('today'), ['late', 'now', 'cake'])
  assert.deepEqual(open('tomorrow'), ['next'])
  assert.deepEqual(open('week'), ['late', 'now', 'next', 'soon', 'cake'])
  assert.deepEqual(open('all'), ['late', 'now', 'next', 'soon', 'far', 'none', 'trip'])
  assert.deepEqual(open('shopping'), ['milk', 'cake'])
  assert.deepEqual(open('p'), ['cake', 'trip'])
  assert.equal(new Set([...open('all'), ...open('shopping')]).size, rows.length)
})

test('finished memos: newest first; a dated view leaves the old ones to All', () => {
  const done = (id, due_date, completed_at) => ({ ...m(id, due_date), status: 'completed', completed_at })
  const rows = [done('old', '2026-11-01', '2026-11-01T18:00:00'), done('caught up', '2026-12-08', '2026-12-10T18:00:00'), done('today', '2026-12-10', '2026-12-10T15:00:00')]
  assert.deepEqual(viewRows('today', rows, TODAY).done.map(x => x.id), ['caught up', 'today'])
  assert.deepEqual(viewRows('all', rows, TODAY).done.map(x => x.id), ['caught up', 'today', 'old'])
})

test('an old type shows as a tag, and is stored as the type it was', () => {
  const t = (k, p) => translate('en', k, p)
  const bill = { type: 'bill', tags: ['home'] }
  assert.deepEqual(tagsOf(t, bill), ['Bill', 'home'])
  assert.deepEqual(tagFields(t, bill, ['Bill', 'home', 'new']), { type: 'bill', tags: ['home', 'new'] })
  assert.deepEqual(tagFields(t, bill, ['home']), { type: 'general', tags: ['home'] })      // the tag was taken off
  assert.deepEqual(tagsOf(t, { type: 'general', tags: [] }), [])
  assert.deepEqual(tagsOf(t, { type: 'grocery' }), [])
  assert.deepEqual(tagFields(t, { type: 'grocery' }, ['cat']), { type: 'grocery', tags: ['cat'] })
})

test('quick dates never repeat a day', () => {
  assert.deepEqual(quickDates('2026-12-10'), [['today', '2026-12-10'], ['tomorrow', '2026-12-11'], ['saturday', '2026-12-12'], ['nextMonday', '2026-12-14']])
  assert.deepEqual(quickDates('2026-12-11').map(x => x[0]), ['today', 'tomorrow', 'nextMonday'])            // Friday: tomorrow is Saturday
  assert.deepEqual(quickDates('2026-12-12')[2], ['nextSaturday', '2026-12-19'])
  assert.deepEqual(quickDates('2026-12-13').map(x => x[0]), ['today', 'tomorrow', 'saturday'])              // Sunday: tomorrow is Monday
})

test('dateLabel: words near today, a year far from it', () => {
  const at = (iso) => dateLabel((k, p) => translate('en', k, p), makeFmt('en'), iso, TODAY)
  assert.deepEqual(['2026-12-09', '2026-12-10', '2026-12-11', '2026-12-14', '2026-12-17'].map(at), ['Yesterday', 'Today', 'Tomorrow', 'Mon', 'Dec 17'])
  assert.match(at('2027-12-10'), /2027/)
})

test('a rule just chosen keeps its weekdays: the date moves on to the first of them', () => {
  const rule = (days) => ({ repeat_kind: 'weekdays', repeat_interval: 1, repeat_days: days })
  const due = (date, r) => applyRepeat({ due_date: date }, r, '2026-12-31').due_date
  assert.deepEqual(applyRepeat({ due_date: '2026-12-31' }, rule([7]), '2026-12-31'), { ...rule([7]), due_date: '2027-01-03' })   // Thu → Sun
  assert.equal(due('2026-12-31', rule([1, 4])), '2026-12-31')
  assert.equal(due('', rule([5])), '2027-01-01')
  assert.equal(due('', { repeat_kind: 'days', repeat_interval: 2, repeat_days: [] }), '2026-12-31')
  assert.equal(due('', { repeat_kind: 'none', repeat_interval: 1, repeat_days: [] }), '')
})
