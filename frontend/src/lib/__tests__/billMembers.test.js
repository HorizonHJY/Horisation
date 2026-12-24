// Run with:  node --test frontend/src/lib/__tests__/billMembers.test.js
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { memberRows, isInUse } from '../billMembers.js'

const OWNER = { username: 'me', display_name: 'Horizon', avatar_url: null, is_owner: true }
const BOB = { username: 'acct-b', display_name: 'Bob Smith', avatar_url: '/avatars/owl.svg', is_owner: false }

test('the server view is the authority and is passed through untouched', () => {
  const view = [{ kind: 'account', display_name: 'Anything', participant_name: null }]
  assert.equal(memberRows({ members_view: view, members: [OWNER], participants: ['Zoe'] }), view)
})

test('without a server view the rows are rebuilt from members and participants', () => {
  const rows = memberRows({
    members: [OWNER, BOB],
    participants: ['Zoe Guest', 'Bob Smith', 'Ann Guest'],
  })
  assert.deepEqual(rows.map(r => [r.kind, r.display_name]), [
    ['account', 'Horizon'],
    ['account', 'Bob Smith'],
    ['guest', 'Ann Guest'],
    ['guest', 'Zoe Guest'],
  ])
  assert.equal(rows[1].participant_name, 'Bob Smith')
  assert.equal(rows[1].avatar_url, '/avatars/owl.svg')
})

test('the owner is first and cannot be deleted', () => {
  const rows = memberRows({ members: [BOB, OWNER], participants: [] })
  assert.equal(rows[0].display_name, 'Horizon')
  assert.equal(rows[0].can_delete, false)
  assert.equal(rows[1].can_delete, true)
})

test('an account name is never editable here and a guest name always is', () => {
  const rows = memberRows({ members: [OWNER], participants: ['Guest'] })
  assert.deepEqual(rows.map(r => r.can_rename), [false, true])
})

test('an account with a blank name reads as the neutral label, never a login', () => {
  const rows = memberRows({
    members: [{ username: 'acct-x', display_name: '  ', avatar_url: null, is_owner: false }],
    participants: [],
  })
  assert.equal(rows[0].display_name, 'Member')
  assert.ok(!JSON.stringify(rows.map(r => r.display_name)).includes('acct-x'))
})

test('a guest gets a picture derived from the name', () => {
  const [guest] = memberRows({ members: [], participants: ['Taxi Driver'] })
  assert.equal(guest.avatar_url, '/avatars/leaf.svg')
  assert.equal(guest.username, null)
})

test('an account that only joined has no split key', () => {
  const [row] = memberRows({ members: [BOB], participants: [] })
  assert.equal(row.participant_name, null)
})

test('two accounts cannot claim the same participant row', () => {
  const rows = memberRows({
    members: [{ username: 'a', display_name: 'Sam', is_owner: false },
              { username: 'b', display_name: 'Sam', is_owner: false }],
    participants: ['Sam'],
  })
  assert.deepEqual(rows.map(r => r.participant_name), ['Sam', null])
  assert.equal(rows.filter(r => r.kind === 'guest').length, 0)
})

test('a bill with nothing in it has no rows', () => {
  assert.deepEqual(memberRows(null), [])
  assert.deepEqual(memberRows({}), [])
})

test('a name an expense points at is in use', () => {
  const bill = { expenses: [{ paidBy: 'Ann', splitAmong: ['Ann', 'Bea'] }] }
  assert.equal(isInUse(bill, 'Ann'), true)
  assert.equal(isInUse(bill, 'Bea'), true)
  assert.equal(isInUse(bill, 'Cal'), false)
  assert.equal(isInUse(bill, null), false)
  assert.equal(isInUse({}, 'Ann'), false)
})
