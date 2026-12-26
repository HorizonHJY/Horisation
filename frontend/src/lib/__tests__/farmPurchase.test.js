import test from 'node:test'
import assert from 'node:assert/strict'
import { purchaseDone, purchaseToken } from '../farmPurchase.js'

test('a purchase keeps its number until it is done, then the next one gets a new number', () => {
  const plot = { item_type: 'plot' }
  const first = purchaseToken(plot)
  assert.match(first, /^[0-9a-f]{32}$/)
  assert.equal(purchaseToken({ item_type: 'plot' }), first, 'a second press repeats the same purchase')
  purchaseDone(plot, 'f'.repeat(32))
  assert.equal(purchaseToken(plot), first, 'a late answer to an older purchase drops nothing')
  purchaseDone(plot, first)
  assert.notEqual(purchaseToken(plot), first)
})

test('different items never share a number', () => {
  const items = [{ item_type: 'fertilizer' }, { item_type: 'fertilizer', quantity: 2 }, { item_type: 'unlock', crop: 'wheat' }, { item_type: 'unlock', crop: 'corn' }]
  assert.equal(new Set(items.map(purchaseToken)).size, items.length)
  purchaseDone(items[0], purchaseToken(items[0]))
  assert.equal(purchaseToken(items[2]), purchaseToken({ item_type: 'unlock', crop: 'wheat' }))
})

test('the number survives a page reload', async () => {
  const kept = new Map()
  globalThis.sessionStorage = { getItem: k => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v) }
  try {
    const before = purchaseToken({ item_type: 'plot' })
    const reloaded = await import('../farmPurchase.js?reload')
    assert.equal(reloaded.purchaseToken({ item_type: 'plot' }), before)
    reloaded.purchaseDone({ item_type: 'plot' }, before)
    assert.notEqual(purchaseToken({ item_type: 'plot' }), before)
  } finally { delete globalThis.sessionStorage }
})
