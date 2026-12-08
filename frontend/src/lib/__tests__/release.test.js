// Run via `npm test`. Pure-helper tests for the System → Version section.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { summaryOf, dateOf, sortReleasesDesc, isNewRelease } from '../release.js'

test('summaryOf prefers the active language, falls back to the other', () => {
  // Chinese sample kept as code points so this file stays out of the CJK budget.
  const ZH = String.fromCharCode(0x4e2d, 0x6587)
  const ZH_ONLY = String.fromCharCode(0x4ec5) + ZH
  const r = { summary_zh: ZH, summary_en: 'English' }
  assert.equal(summaryOf(r, 'zh'), ZH)
  assert.equal(summaryOf(r, 'en'), 'English')
  assert.equal(summaryOf({ summary_zh: '', summary_en: 'only EN' }, 'zh'), 'only EN')
  assert.equal(summaryOf({ summary_zh: ZH_ONLY, summary_en: '' }, 'en'), ZH_ONLY)
  assert.equal(summaryOf(null, 'en'), '')
  assert.equal(summaryOf(undefined, 'zh'), '')
})

test('dateOf formats ISO timestamps in UTC as YYYY-MM-DD; invalid returns em dash', () => {
  assert.equal(dateOf('2026-12-08T22:15:26Z'), '2026-12-08')
  assert.equal(dateOf('2026-01-02T00:00:00Z'), '2026-01-02')
  assert.equal(dateOf(''), '—')
  assert.equal(dateOf(null), '—')
  assert.equal(dateOf('not a date'), '—')
})

test('sortReleasesDesc orders newest first; version desc tie-break; non-mutating', () => {
  const rows = [
    { version: '1.0.01', released_at: '2026-01-01T00:00:00Z' },
    { version: '1.0.10', released_at: '2026-12-08T00:00:00Z' },
    { version: '1.0.05', released_at: '2026-06-01T00:00:00Z' },
    { version: '1.0.06', released_at: '2026-06-01T00:00:00Z' },  // same date as 05
  ]
  const snapshot = JSON.stringify(rows)
  const out = sortReleasesDesc(rows)
  assert.equal(JSON.stringify(rows), snapshot, 'input not mutated')
  assert.deepEqual(
    out.map(r => r.version),
    ['1.0.10', '1.0.06', '1.0.05', '1.0.01'],
  )
})

test('sortReleasesDesc tolerates null / empty inputs', () => {
  assert.deepEqual(sortReleasesDesc(null), [])
  assert.deepEqual(sortReleasesDesc(undefined), [])
  assert.deepEqual(sortReleasesDesc([]), [])
})

test('isNewRelease flags a first visit, a newer version, and ignores the empty case', () => {
  // First visit: nothing stored yet.
  assert.equal(isNewRelease('1.0.11', null), true)
  assert.equal(isNewRelease('1.0.11', undefined), true)
  assert.equal(isNewRelease('1.0.11', ''), true)
  // Same version the user already saw: nothing new.
  assert.equal(isNewRelease('1.0.11', '1.0.11'), false)
  // A newer version shipped since the last dismiss.
  assert.equal(isNewRelease('1.0.12', '1.0.11'), true)
  // An empty / missing current version never claims to be new.
  assert.equal(isNewRelease('', '1.0.11'), false)
  assert.equal(isNewRelease(null, '1.0.11'), false)
  assert.equal(isNewRelease(undefined, null), false)
})
