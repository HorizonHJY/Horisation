// Run with:  node --test frontend/src/lib/__tests__/mbti.test.js
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mbtiGroup, mbtiBadgeClass, mbtiChipClass, mbtiDims, mbtiLabel } from '../mbti.js'

const CASES = {
  analyst:  ['INTJ', 'INTP', 'ENTJ', 'ENTP'],
  diplomat: ['INFJ', 'INFP', 'ENFJ', 'ENFP'],
  sentinel: ['ISTJ', 'ISFJ', 'ESTJ', 'ESFJ'],
  explorer: ['ISTP', 'ISFP', 'ESTP', 'ESFP'],
}

test('every one of the 16 types maps to its group', () => {
  const seen = new Set()
  for (const [group, types] of Object.entries(CASES)) {
    for (const type of types) {
      assert.equal(mbtiGroup(type), group, `${type} should be ${group}`)
      assert.equal(mbtiBadgeClass(type), `mbti-badge--${group}`)
      assert.equal(mbtiChipClass(type), `mbti-chip--${group}`)
      seen.add(type)
    }
  }
  assert.equal(seen.size, 16, 'all 16 types covered')
})

test('lowercase / mixed case is accepted', () => {
  assert.equal(mbtiGroup('infp'), 'diplomat')
  assert.equal(mbtiGroup('eStP'), 'explorer')
  assert.equal(mbtiBadgeClass('infp'), 'mbti-badge--diplomat')
})

test('unknown or missing type returns null / empty string (no base override)', () => {
  assert.equal(mbtiGroup(''), null)
  assert.equal(mbtiGroup(null), null)
  assert.equal(mbtiGroup(undefined), null)
  assert.equal(mbtiGroup('XXXX'), null)
  assert.equal(mbtiGroup(1234), null)
  assert.equal(mbtiBadgeClass('XXXX'), '')
  assert.equal(mbtiChipClass(null), '')
})

test('badge class uses a custom base when provided', () => {
  assert.equal(mbtiBadgeClass('INTJ', 'foo'), 'foo--analyst')
  assert.equal(mbtiBadgeClass('XXXX', 'foo'), '')
})

test('the A/T suffix does not change the colour group', () => {
  assert.equal(mbtiGroup('INFP-T'), 'diplomat')
  assert.equal(mbtiGroup('estj-a'), 'sentinel')
  assert.equal(mbtiGroup('INFP-X'), null)
})

const LEGACY = { type: 'INFP', label: 'INFP', identity: null, scoring: null, identity_counts: null,
  counts: { E: 2, I: 3, S: 1, N: 4, T: 2, F: 3, J: 1, P: 4 } }
const SCORED = { type: 'INFP', label: 'INFP-T', identity: 'T', scoring: 'likert-v1', identity_counts: { A: 30, T: 70 },
  counts: { E: 45, I: 55, S: 20, N: 80, T: 25, F: 75, J: 40, P: 60 } }

test('mbtiLabel shows the suffix only when the server sent one', () => {
  assert.equal(mbtiLabel(SCORED), 'INFP-T')
  assert.equal(mbtiLabel(LEGACY), 'INFP')
  assert.equal(mbtiLabel({ type: 'INFP' }), 'INFP')
  assert.equal(mbtiLabel(null), '')
})

test('a legacy result has four vote bars, a new one five percentage bars', () => {
  const old = mbtiDims(LEGACY), now = mbtiDims(SCORED)
  assert.deepEqual(old.map(d => d.key), ['EI', 'SN', 'TF', 'JP'])
  assert.ok(old.every(d => !d.percent))
  assert.deepEqual([old[0].leftN, old[0].rightN, old[0].pct], [2, 3, 40])
  assert.deepEqual(now.map(d => d.key), ['EI', 'SN', 'TF', 'JP', 'AT'])
  assert.ok(now.every(d => d.percent))
  // T is Thinking in one pair and Turbulent in the other; they must not mix.
  assert.deepEqual([now[2].leftN, now[4].rightN], [25, 70])
})
