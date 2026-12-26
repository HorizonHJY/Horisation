import test from 'node:test'
import assert from 'node:assert/strict'
import { addDays, codeStatus, endDateState, extendBase, utcToday } from '../inviteDates.js'
import { translate } from '../../i18n/dict.js'

const TODAY = '2026-12-25'

test('today is the UTC day', () => {
  assert.equal(utcToday(new Date('2026-12-25T23:30:00-06:00')), '2026-12-26')
})

test('addDays crosses months, years, leap days and clock changes', () => {
  assert.equal(addDays('2026-12-25', 30), '2027-01-24')
  assert.equal(addDays('2028-02-28', 1), '2028-02-29')
  assert.equal(addDays('2027-03-01', 30), '2027-03-31')
})

test('+30 counts from the current end, or from today once expired', () => {
  assert.equal(extendBase('2027-01-10', TODAY), '2027-01-10')
  assert.equal(extendBase(TODAY, TODAY), TODAY)
  assert.equal(extendBase('2026-03-01', TODAY), TODAY)
})

test('status includes both end days', () => {
  const code = { valid_from: '2026-12-01', valid_to: '2026-12-25' }
  assert.equal(codeStatus(code, '2026-11-30'), 'upcoming')
  assert.equal(codeStatus(code, '2026-12-01'), 'active')
  assert.equal(codeStatus(code, '2026-12-25'), 'active')
  assert.equal(codeStatus(code, '2026-12-26'), 'expired')
})

test('what a picked end date means', () => {
  const code = { valid_from: '2026-12-01', valid_to: '2027-01-10' }
  const state = (d) => endDateState(code, d, TODAY)
  assert.equal(state(''), 'invalid')
  assert.equal(state('2026-11-30'), 'beforeStart')
  assert.equal(state('2027-01-10'), 'same')
  assert.equal(state('2026-12-24'), 'expired')
  assert.equal(state(TODAY), 'shorter')
  assert.equal(state('2027-01-11'), 'ok')
})

test('every extend error code has English and Chinese text', () => {
  for (const code of ['INVITE_CODE_NOT_FOUND', 'INVITE_DATE_INVALID', 'INVITE_DATE_ORDER', 'FORBIDDEN']) {
    const en = translate('en', `errors.${code}`)
    const zh = translate('zh', `errors.${code}`)
    assert.ok(en && !en.startsWith('errors.'), code)
    assert.match(zh, /\p{Script=Han}/u, code)
  }
})
