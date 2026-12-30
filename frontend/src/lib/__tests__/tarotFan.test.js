import test from 'node:test'
import assert from 'node:assert/strict'
import { createRaise, cardAt } from '../tarotFan.js'

/** A row of stand-in cards: just what raise() touches. */
function row(n) {
  const cards = []
  for (let i = 0; i < n; i++) {
    const cls = new Set()
    const style = new Map()
    cards.push({
      name: i,
      classList: { add: c => cls.add(c), remove: c => cls.delete(c), contains: c => cls.has(c) },
      style: { setProperty: (k, v) => style.set(k, v), removeProperty: k => style.delete(k), get: k => style.get(k) },
      get previousElementSibling() { return cards[cards.indexOf(this) - 1] || null },
      get nextElementSibling() { const at = cards.indexOf(this); return at < 0 ? null : cards[at + 1] || null },
    })
  }
  return cards
}
const pushes = all => all.map(c => c.style.get('--push-x') || '')
const raised = all => all.filter(c => c.classList.contains('is-raised')).map(c => c.name)

test('the raised card lights up and three cards each side lean away', () => {
  const cards = row(9)
  const raise = createRaise()
  raise(cards[4])
  assert.deepEqual(raised(cards), [4])
  assert.deepEqual(pushes(cards), ['', '-7px', '-14px', '-21px', '', '21px', '14px', '7px', ''])
})

test('moving to another card leaves nothing of the first', () => {
  const cards = row(12)
  const raise = createRaise()
  raise(cards[2])
  raise(cards[9])
  assert.deepEqual(raised(cards), [9])
  assert.deepEqual(pushes(cards), ['', '', '', '', '', '', '-7px', '-14px', '-21px', '', '21px', '14px'])
})

test('a raised card that is taken out of the row leaves nothing behind', () => {
  const all = row(10)
  const cards = all
  const raise = createRaise()
  raise(cards[4])
  cards.splice(4, 1)            // unmounted: no leave event, seats renumber
  raise(null)
  assert.deepEqual(raised(all), [])
  assert.deepEqual(pushes(all), Array(9).fill(''))

  raise(all[4])
  all.splice(4, 1)
  raise(all[1])                 // straight on to another card
  assert.deepEqual(raised(all), [1])
  assert.deepEqual(pushes(all), ['-21px', '', '21px', '14px', '7px', '', '', ''])
})

test('at the ends of a row only the cards that exist move', () => {
  const cards = row(5)
  const raise = createRaise()
  raise(cards[0])
  assert.deepEqual(pushes(cards), ['', '21px', '14px', '7px', ''])
  raise(cards[4])
  assert.deepEqual(pushes(cards), ['', '-7px', '-14px', '-21px', ''])
  raise(null)
  assert.deepEqual(pushes(cards), ['', '', '', '', ''])
})

test('without parting the card still lights up and nothing else moves', () => {
  const cards = row(5)
  const raise = createRaise()
  raise(cards[2], false)
  assert.deepEqual(raised(cards), [2])
  assert.deepEqual(pushes(cards), ['', '', '', '', ''])
})

test('x resolves to the card showing there', () => {
  // 26 cards of 52px across 318px from x=36: one every 10.64px
  const at = x => cardAt(x, 36, 318, 52, 26)
  assert.equal(at(36), 0)
  assert.equal(at(46), 0)
  assert.equal(at(47), 1)
  assert.equal(at(36 + 10.64 * 12 + 1), 12)
  assert.equal(at(36 + 266 + 1), 25)      // the last card's own left edge
  assert.equal(at(353), 25)               // anywhere on the last card, which shows whole
})

test('x outside the row resolves to the end card', () => {
  assert.equal(cardAt(0, 36, 318, 52, 26), 0)
  assert.equal(cardAt(999, 36, 318, 52, 26), 25)
})

test('a row of one, or a row not measured yet, is its first card', () => {
  assert.equal(cardAt(200, 36, 318, 52, 1), 0)
  assert.equal(cardAt(200, 0, 0, 52, 26), 0)
})
