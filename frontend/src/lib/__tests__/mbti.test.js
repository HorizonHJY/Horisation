// Run with:  node --test frontend/src/lib/__tests__/mbti.test.js
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mbtiGroup, mbtiBadgeClass, mbtiChipClass } from '../mbti.js'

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
