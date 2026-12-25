import test from 'node:test'
import assert from 'node:assert/strict'
import { purchaseDone, purchaseToken } from '../farmPurchase.js'

test('a purchase keeps its number until it is done, then the next one gets a new number', () => {
  const plot = { item_type: 'plot' }
  const first = purchaseToken(plot)
  assert.match(first, /^[0-9a-f]{32}$/)
  assert.equal(purchaseToken({ item_type: 'plot' }), first, 'a second press repeats the same purchase')
  purchaseDone(plot)
  assert.notEqual(purchaseToken(plot), first)
})

test('different items never share a number', () => {
  const items = [{ item_type: 'fertilizer' }, { item_type: 'fertilizer', quantity: 2 }, { item_type: 'unlock', crop: 'wheat' }, { item_type: 'unlock', crop: 'corn' }]
  assert.equal(new Set(items.map(purchaseToken)).size, items.length)
  purchaseDone(items[0])
  assert.equal(purchaseToken(items[2]), purchaseToken({ item_type: 'unlock', crop: 'wheat' }))
})
