import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readRepeat, repeatPayload, repeatSummary, syncRepeatWithDate, isoWeekday } from '../memoRepeat.js'
import { makeFmt } from '../../i18n/fmt.js'
import { translate } from '../../i18n/dict.js'

const tEn = (k, p) => translate('en', k, p)
const tZh = (k, p) => translate('zh', k, p)

test('isoWeekday: Monday is 1, Sunday is 7', () => {
  assert.equal(isoWeekday('2026-12-07'), 1)
  assert.equal(isoWeekday('2026-12-10'), 4)
  assert.equal(isoWeekday('2026-12-13'), 7)
  assert.equal(isoWeekday(''), null)
  assert.equal(isoWeekday(null), null)
})

test('readRepeat normalises server strings and junk', () => {
  assert.deepEqual(readRepeat({ repeat_kind: 'weekdays', repeat_days: '5,1,3' }),
    { repeat_kind: 'weekdays', repeat_interval: 1, repeat_days: [1, 3, 5] })
  assert.deepEqual(readRepeat({ repeat_kind: 'days', repeat_interval: '3' }),
    { repeat_kind: 'days', repeat_interval: 3, repeat_days: [] })
  assert.deepEqual(readRepeat({ repeat_kind: 'monthly', repeat_interval: 0, repeat_days: [9] }),
    { repeat_kind: 'none', repeat_interval: 1, repeat_days: [] })
  assert.deepEqual(readRepeat(null), { repeat_kind: 'none', repeat_interval: 1, repeat_days: [] })
})

test('repeatPayload sends only what the kind needs', () => {
  assert.deepEqual(repeatPayload({ repeat_kind: 'none', repeat_interval: 4, repeat_days: [1] }), { repeat_kind: 'none' })
  assert.deepEqual(repeatPayload({ repeat_kind: 'days', repeat_interval: 2 }), { repeat_kind: 'days', repeat_interval: 2 })
  assert.deepEqual(repeatPayload({ repeat_kind: 'weekdays', repeat_days: [3, 1] }),
    { repeat_kind: 'weekdays', repeat_interval: 1, repeat_days: [1, 3] })
})

test('syncRepeatWithDate adds the new due weekday to a weekday rule only', () => {
  const f = { repeat_kind: 'weekdays', repeat_days: [1, 3] }
  assert.deepEqual(syncRepeatWithDate(f, '2026-12-11').repeat_days, [1, 3, 5])   // Friday
  assert.equal(syncRepeatWithDate(f, '2026-12-07'), f)                            // Monday already in
  const d = { repeat_kind: 'days', repeat_interval: 2 }
  assert.equal(syncRepeatWithDate(d, '2026-12-11'), d)
})

test('repeatSummary en / zh', () => {
  const en = makeFmt('en'), zh = makeFmt('zh')
  assert.equal(repeatSummary(tEn, en, { repeat_kind: 'none' }), 'Does not repeat')
  assert.equal(repeatSummary(tEn, en, { repeat_kind: 'days', repeat_interval: 1 }), 'Every day')
  assert.equal(repeatSummary(tEn, en, { repeat_kind: 'days', repeat_interval: 2 }), 'Every 2 days')
  assert.equal(repeatSummary(tEn, en, { repeat_kind: 'weekdays', repeat_days: [1, 3, 5] }), 'Weekly: Mon, Wed, Fri')
  assert.equal(repeatSummary(tZh, zh, { repeat_kind: 'none' }), '\u4e0d\u91cd\u590d')
  assert.equal(repeatSummary(tZh, zh, { repeat_kind: 'days', repeat_interval: 1 }), '\u6bcf\u5929')
  assert.equal(repeatSummary(tZh, zh, { repeat_kind: 'days', repeat_interval: 2 }), '\u6bcf 2 \u5929')
  assert.equal(repeatSummary(tZh, zh, { repeat_kind: 'weekdays', repeat_days: '1,3,5' }), '\u6bcf\u5468\u4e00\u3001\u5468\u4e09\u3001\u5468\u4e94')
})

test('fmt.weekdayShort covers 1..7 in both languages', () => {
  const en = makeFmt('en'), zh = makeFmt('zh')
  assert.deepEqual([1, 2, 3, 4, 5, 6, 7].map(d => en.weekdayShort(d)), ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
  assert.deepEqual([1, 7].map(d => zh.weekdayShort(d)), ['\u5468\u4e00', '\u5468\u65e5'])
  assert.equal(en.weekdayShort(0), '')
})
