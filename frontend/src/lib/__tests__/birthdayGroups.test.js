import { test } from 'node:test'
import assert from 'node:assert/strict'
import { birthdayGroup, groupBirthdays } from '../birthdayGroups.js'

const row = (id, days_until, extra = {}) => ({ id, days_until, convertible: true, ...extra })
test('birthday sections include the exact 7 and 30 day boundaries', () => {
  for (const [days, group] of [[0, 'today'], [1, 'week'], [7, 'week'], [8, 'month'], [30, 'month'], [31, 'later']]) {
    assert.equal(birthdayGroup(row('a', days)), group)
  }
})
test('birthday groups sort actual next-occurrence countdown without mutating input', () => {
  const input = [row('lunar', 31, { lunar_month: 1 }), row('solar', 8, { solar_month: 12 }), row('today', 0), row('week', 7), row('soon', 1), row('month', 30)]
  const original = structuredClone(input)
  const groups = groupBirthdays(input)
  assert.deepEqual(groups.map(g => g.key), ['today', 'week', 'month', 'later'])
  assert.deepEqual(groups.flatMap(g => g.items.map(r => r.id)), ['today', 'soon', 'week', 'solar', 'month', 'lunar'])
  assert.deepEqual(input, original)
})
test('unconvertible birthdays sort last, missing countdown never becomes today', () => {
  const groups = groupBirthdays([row('missing', null), row('invalid', -1), row('failed', 0, { convertible: false }), row('valid', 120)])
  assert.deepEqual(groups.map(g => g.key), ['later'])
  assert.deepEqual(groups[0].items.map(r => r.id), ['valid', 'missing', 'invalid', 'failed'])
  assert.deepEqual(groupBirthdays(), [])
  assert.deepEqual(groupBirthdays([]), [])
})
