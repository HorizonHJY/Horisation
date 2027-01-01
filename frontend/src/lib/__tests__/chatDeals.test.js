import test from 'node:test'
import assert from 'node:assert/strict'
import { dealRows } from '../chatDeals.js'

const mine = (id, more) => ({ id, title: id, price: 10, status: 'active', seller_username: 'me', images: [], ...more })
const rows = (listings, deals = []) => dealRows({ ids: listings.map(l => l?.id), listings, deals, me: 'me', partner: 'leo' })
const ids = (...args) => rows(...args).map(r => r.id)

test('my listing shows while it can still go to this person', () => {
  assert.deepEqual(ids([mine('a'), mine('b', { status: 'reserved', reserved_for: 'leo' }), mine('c', { status: 'reserved' })]), ['a', 'b', 'c'])
  assert.deepEqual(ids([mine('a', { status: 'reserved', reserved_for: 'mia' }), mine('b', { status: 'sold' }), mine('c', { status: 'paused' }), mine('d', { seller_username: 'leo' }), null]), [])
})

test('held for them at an accepted offer: that price', () => {
  const [row] = rows([mine('a', { status: 'reserved', reserved_for: 'leo', agreed_price: 8 })])
  assert.equal(row.price, 8)
  assert.equal(row.held, true)
})

test('a deal to review comes first, once, and only in the chat with that person', () => {
  const deal = (listing_id, other) => ({ id: 'd', listing_id, other, listing_title: listing_id, my_role: 'seller' })
  assert.deepEqual(ids([mine('a'), mine('b', { status: 'sold' })], [deal('b', 'leo')]), ['b', 'a'])
  assert.deepEqual(ids([mine('a')], [deal('b', 'mia')]), ['a'])
})
