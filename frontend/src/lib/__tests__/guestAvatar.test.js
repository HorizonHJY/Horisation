// Run with:  node --test frontend/src/lib/__tests__/guestAvatar.test.js
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { guestAvatar, GUEST_AVATARS } from '../guestAvatar.js'

test('the same name always gets the same face', () => {
  for (const name of ['Ann', 'Taxi Driver', '\u5c0f\u660e', '']) {
    assert.equal(guestAvatar(name), guestAvatar(name))
  }
})

test('the face is one of the shipped avatars', () => {
  for (const name of ['Ann', 'Bea', 'Cal', '', 'ضيف', '🙂']) {
    assert.ok(GUEST_AVATARS.includes(guestAvatar(name).replace('/avatars/', '')),
      `${name} picked something that is not an avatar`)
  }
})

test('different names generally get different faces', () => {
  const names = ['Ann', 'Bea', 'Cal', 'Dee', 'Eve', 'Fay', 'Gus', 'Hal']
  assert.ok(new Set(names.map(guestAvatar)).size >= 5, 'the spread is too narrow to read as people')
})

/* The server sends `avatar_url`, but a row rendered before the server answers
   must not change face when it arrives. These are the values
   `bill_db.guest_avatar` returns; if this test fails, the two
   implementations have drifted and a guest's picture flickers on add. */
test('matches the server for the same names', () => {
  assert.deepEqual(
    ['Ann', 'Bea', 'Cal', 'Taxi Driver', '\u5c0f\u660e', '', 'Zoe Guest', 'Ann Guest', 'a', 'Mia Chen']
      .map(guestAvatar),
    ['/avatars/bunny.svg', '/avatars/bloom.svg', '/avatars/star.svg', '/avatars/leaf.svg',
     '/avatars/bear.svg', '/avatars/moon.svg', '/avatars/cat.svg', '/avatars/moon.svg',
     '/avatars/fish.svg', '/avatars/bear.svg'])
})

test('a missing name still resolves rather than throwing', () => {
  assert.equal(guestAvatar(undefined), guestAvatar(''))
  assert.equal(guestAvatar(null), guestAvatar(''))
})
