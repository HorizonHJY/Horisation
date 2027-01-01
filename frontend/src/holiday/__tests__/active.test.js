import test from 'node:test'
import assert from 'node:assert/strict'
import { chicagoDay, holidayOn, previewOverride, activeHoliday, PREVIEW_KEY } from '../active.js'
import { HOLIDAYS } from '../config.js'
import en from '../../i18n/en.js'
import zh from '../../i18n/zh.js'

const TABLE = [
  { id: 'christmas', yearly: ['12-21', '12-27'] },
  { id: 'moving', dates: { 2027: ['2027-02-05', '2027-02-11'] } },
  { id: 'newyear', yearly: ['12-31', '01-01'] },
]

function memoryStorage(initial = {}) {
  const data = { ...initial }
  return {
    getItem: (k) => (k in data ? data[k] : null),
    setItem: (k, v) => { data[k] = String(v) },
    removeItem: (k) => { delete data[k] },
    data,
  }
}

test('chicagoDay uses the Chicago calendar, not UTC', () => {
  // 05:30 UTC on the 21st is still 23:30 on the 20th in Chicago (CST, UTC-6).
  assert.equal(chicagoDay(new Date('2026-12-21T05:30:00Z')), '2026-12-20')
  assert.equal(chicagoDay(new Date('2026-12-21T06:00:00Z')), '2026-12-21')
  // Summer time, UTC-5.
  assert.equal(chicagoDay(new Date('2026-07-01T04:59:00Z')), '2026-06-30')
})

test('a yearly range includes both ends and nothing outside', () => {
  assert.equal(holidayOn('2026-12-20', TABLE), null)
  assert.equal(holidayOn('2026-12-21', TABLE), 'christmas')
  assert.equal(holidayOn('2026-12-27', TABLE), 'christmas')
  assert.equal(holidayOn('2026-12-28', TABLE), null)
  assert.equal(holidayOn('2031-12-25', TABLE), 'christmas')
})

test('a yearly range may run over New Year', () => {
  assert.equal(holidayOn('2026-12-31', TABLE), 'newyear')
  assert.equal(holidayOn('2027-01-01', TABLE), 'newyear')
  assert.equal(holidayOn('2027-01-02', TABLE), null)
})

test('a dated holiday is on only in the years that are listed', () => {
  assert.equal(holidayOn('2027-02-04', TABLE), null)
  assert.equal(holidayOn('2027-02-05', TABLE), 'moving')
  assert.equal(holidayOn('2027-02-11', TABLE), 'moving')
  assert.equal(holidayOn('2027-02-12', TABLE), null)
  assert.equal(holidayOn('2028-02-05', TABLE), null)
})

test('the Christmas window ends with 27 December in Chicago', () => {
  const at = (iso) => activeHoliday({ now: new Date(iso), holidays: HOLIDAYS })
  assert.equal(at('2026-12-21T05:59:59Z'), null)          // 20th, 23:59 Chicago
  assert.equal(at('2026-12-21T06:00:00Z'), 'christmas')
  assert.equal(at('2026-12-28T05:59:59Z'), 'christmas')   // 27th, 23:59 Chicago
  assert.equal(at('2026-12-28T06:00:00Z'), null)
})

test('the preview parameter forces a holiday and is kept for the tab', () => {
  const storage = memoryStorage()
  const june = new Date('2026-06-15T18:00:00Z')
  assert.equal(activeHoliday({ now: june, search: '?holiday=christmas', storage, holidays: TABLE }), 'christmas')
  assert.equal(storage.data[PREVIEW_KEY], 'christmas')
  // The query string is gone after a redirect; the tab still previews.
  assert.equal(activeHoliday({ now: june, search: '', storage, holidays: TABLE }), 'christmas')
})

test('?holiday=none shows the ordinary site during a holiday', () => {
  const storage = memoryStorage()
  const xmas = new Date('2026-12-25T18:00:00Z')
  assert.equal(activeHoliday({ now: xmas, search: '?holiday=none', storage, holidays: TABLE }), null)
  assert.equal(activeHoliday({ now: xmas, search: '', storage, holidays: TABLE }), null)
})

test('an unknown preview value clears the override', () => {
  const storage = memoryStorage({ [PREVIEW_KEY]: 'christmas' })
  assert.equal(previewOverride('?holiday=auto', storage, TABLE), undefined)
  assert.equal(PREVIEW_KEY in storage.data, false)
  assert.equal(activeHoliday({ now: new Date('2026-06-15T18:00:00Z'), search: '', storage, holidays: TABLE }), null)
})

test('a stored value that is not a holiday is ignored', () => {
  const storage = memoryStorage({ [PREVIEW_KEY]: '<script>' })
  assert.equal(previewOverride('', storage, TABLE), undefined)
})

test('no storage and no query means the calendar decides', () => {
  assert.equal(activeHoliday({ now: new Date('2026-12-24T18:00:00Z'), holidays: TABLE }), 'christmas')
  assert.equal(activeHoliday({ now: new Date('2026-11-24T18:00:00Z'), holidays: TABLE }), null)
})

test('the site setting beats the calendar and loses to the preview', () => {
  const june = new Date('2026-06-15T18:00:00Z'), xmas = new Date('2026-12-25T18:00:00Z')
  const on = (now, site, search = '') => activeHoliday({ now, site, search, storage: memoryStorage(), holidays: TABLE })
  assert.equal(on(june, 'moving'), 'moving')
  assert.equal(on(xmas, 'moving'), 'moving')
  assert.equal(on(xmas, 'none'), null)
  assert.equal(on(xmas, 'moving', '?holiday=none'), null)
  assert.equal(on(june, 'none', '?holiday=christmas'), 'christmas')
  // Auto, a holiday since removed from the table, a setting that could not be read.
  for (const site of ['auto', 'gone', undefined]) {
    assert.equal(on(june, site), null)
    assert.equal(on(xmas, site), 'christmas')
  }
})

test('every holiday in the table is well formed', () => {
  const ids = new Set()
  for (const h of HOLIDAYS) {
    assert.match(h.id, /^[a-zA-Z]+$/)
    assert.equal(ids.has(h.id), false, `duplicate id ${h.id}`)
    ids.add(h.id)
    assert.equal(typeof h.load, 'function')
    assert.ok(en.system.theme[h.id] && zh.system.theme[h.id], `${h.id} has no name for System → Configuration`)
    assert.ok(h.yearly || h.dates, `${h.id} has no dates`)
    if (h.yearly) for (const d of h.yearly) assert.match(d, /^\d{2}-\d{2}$/)
    for (const [year, range] of Object.entries(h.dates || {})) {
      assert.equal(range.length, 2)
      for (const d of range) assert.match(d, new RegExp(`^${year}-\\d{2}-\\d{2}$`))
      assert.ok(range[0] <= range[1])
    }
  }
})
