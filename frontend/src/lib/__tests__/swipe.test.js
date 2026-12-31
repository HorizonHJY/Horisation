import { test } from 'node:test'
import assert from 'node:assert/strict'
import { throwDecision, chicagoDay, readRound, writeRound, remaining, dealt, deal, returning, replay, seen, THROW_RATIO, FLICK } from '../swipe.js'

test('a card leaves past 28% of its width, on the side it was dragged to', () => {
  const w = 400, edge = w * THROW_RATIO
  assert.equal(throwDecision(edge, 0, w), 'right')
  assert.equal(throwDecision(-edge, 0, w), 'left')
  assert.equal(throwDecision(edge - 1, 0, w), null)
  assert.equal(throwDecision(-(edge - 1), 0, w), null)
  assert.equal(throwDecision(0, 0, w), null)
})

test('a flick throws a card that has barely moved; a flick back keeps it', () => {
  assert.equal(throwDecision(20, FLICK, 400), 'right')
  assert.equal(throwDecision(-20, -FLICK, 400), 'left')
  assert.equal(throwDecision(20, FLICK - 0.01, 400), null)
  assert.equal(throwDecision(300, -FLICK, 400), null)
  assert.equal(throwDecision(-300, FLICK, 400), null)
})

test('the day is the Chicago calendar day', () => {
  assert.equal(chicagoDay(new Date('2026-12-31T05:59:00Z')), '2026-12-30')
  assert.equal(chicagoDay(new Date('2026-12-31T06:00:00Z')), '2026-12-31')
})

function memory(initial) {
  const data = { ...initial }
  return () => ({ getItem: k => data[k] ?? null, setItem: (k, v) => { data[k] = v } })
}

test('a round is read back the same day and forgotten the next', () => {
  const storage = memory()
  const round = { day: '2026-12-30', skipped: ['a', 'b'], saved: [{ id: 'c', url: 'c.jpg' }] }
  writeRound(round, 'ann', storage)
  assert.deepEqual(readRound('2026-12-30', 'ann', storage), round)
  assert.deepEqual(readRound('2026-12-31', 'ann', storage), { day: '2026-12-31', skipped: [], saved: [] })
})

test('each account has its own round, and so does a guest', () => {
  const storage = memory()
  const empty = { day: 'd', skipped: [], saved: [] }
  const ann = { day: 'd', skipped: ['a'], saved: [{ id: 'c', url: 'c.jpg' }] }
  const guest = { day: 'd', skipped: ['b'], saved: [] }
  writeRound(ann, 'ann', storage)
  assert.deepEqual(readRound('d', 'bob', storage), empty)
  assert.deepEqual(readRound('d', undefined, storage), empty)
  writeRound(guest, undefined, storage)
  assert.deepEqual(readRound('d', undefined, storage), guest)
  assert.deepEqual(readRound('d', 'ann', storage), ann)
})

test('storage that throws or holds rubbish reads as an empty round', () => {
  const empty = { day: 'd', skipped: [], saved: [] }
  const broken = () => { throw new Error('denied') }
  assert.deepEqual(readRound('d', 'ann', broken), empty)
  assert.doesNotThrow(() => writeRound(empty, 'ann', broken))
  assert.deepEqual(readRound('d', 'ann', memory({ 'archbay.swipe.round:ann': '{not json' })), empty)
  assert.deepEqual(readRound('d', 'ann', memory({ 'archbay.swipe.round:ann': '{"day":"d","skipped":7}' })), empty)
  assert.deepEqual(readRound('d', 'ann', memory()), empty)
})

test('what remains is neither skipped nor saved, in deck order, the asked one first', () => {
  const items = ['a', 'b', 'c', 'd'].map(id => ({ id }))
  const round = { day: 'd', skipped: ['b'], saved: [{ id: 'a' }] }
  assert.deepEqual(remaining(items, round).map(i => i.id), ['c', 'd'])
  assert.deepEqual(remaining(items, { ...round, skipped: [] }).map(i => i.id), ['b', 'c', 'd'])
  assert.deepEqual(remaining(items, round, 'd').map(i => i.id), ['d', 'c'])
  assert.deepEqual(remaining(items, round, 'a').map(i => i.id), ['c', 'd'])
})

const deck = Array.from({ length: 12 }, (_, i) => ({ id: `l${i}`, images: i === 1 ? [] : [{ url: `${i}.jpg` }] }))
const ids = (list) => list.map(i => i.id)
const skip = (round, ...n) => ({ ...round, skipped: [...round.skipped, ...n.map(i => `l${i}`)] })
const save = (round, ...n) => ({ ...round, saved: [...round.saved, ...n.map(i => ({ id: `l${i}`, url: `${i}.jpg` }))] })

test('five cards are dealt; a record from before the limit reads as five', () => {
  let round = { day: 'd', skipped: [], saved: [] }
  assert.deepEqual(ids(dealt(deck, round)), ['l0', 'l1', 'l2', 'l3', 'l4'])
  assert.deepEqual(ids(dealt(deck, round, 'l7')), ['l7', 'l0', 'l1', 'l2', 'l3'])
  round = save(skip(round, 0, 1), 2)
  assert.deepEqual(ids(dealt(deck, round)), ['l3', 'l4'])
  round = skip(round, 3, 4)
  assert.deepEqual(dealt(deck, round), [])
  assert.deepEqual(dealt(deck, skip(round, 5, 6, 7)), [], 'more swiped than dealt, as an old record can be')
})

test('undo at the end gives the last card back and no other', () => {
  const round = skip({ day: 'd', skipped: [], saved: [] }, 0, 1, 2, 3)
  assert.deepEqual(dealt(deck, skip(round, 4)), [])
  assert.deepEqual(ids(dealt(deck, round)), ['l4'])
  const second = deal(skip(round, 4))                       // undo of the first five's last card after five more
  assert.deepEqual(ids(dealt(deck, { ...second, skipped: second.skipped.slice(0, 4) })), ['l4', 'l5', 'l6', 'l7', 'l8', 'l9'])
})

test('five more, then what is left, then the day again from its first five, the saved ones too', () => {
  let round = deal(save(skip({ day: 'd', skipped: [], saved: [] }, 0, 1, 2, 3), 4))
  assert.equal(round.limit, 10)
  assert.deepEqual(ids(dealt(deck, round)), ['l5', 'l6', 'l7', 'l8', 'l9'])
  round = deal(save(skip(round, 5, 6, 7, 8), 9))
  assert.deepEqual(ids(dealt(deck, round)), ['l10', 'l11'])
  round = skip(round, 10, 11)
  assert.deepEqual(dealt(deck, round), [])
  assert.deepEqual(remaining(deck, round), [])
  assert.deepEqual(returning(deck, round), ['l10', 'l11'])
  round = replay(deck, round, true)
  assert.deepEqual([round.skipped, round.saved, round.kept, round.limit, round.back], [[], [], undefined, 5, undefined])
  assert.deepEqual(ids(dealt(deck, round)), ['l0', 'l1', 'l2', 'l3', 'l4'])
  // after a reload the server's deck is without the favourites: they stay saved
  round = replay(deck.filter(i => i.id !== 'l4'), save(skip({ day: 'd', skipped: [], saved: [] }, 0, 1, 2, 3), 4), true)
  assert.deepEqual([round.skipped, ids(round.saved), round.limit, round.from], [[], ['l4'], 6, 1])
  assert.deepEqual(returning(deck, { day: 'd', skipped: [], saved: [] }, true), [])
})

test('look again: the five just seen come back, the saved ones too, and nothing new', () => {
  const first = save(skip({ day: 'd', skipped: [], saved: [] }, 0, 1, 2), 3, 4)
  let round = replay(deck, first)
  assert.deepEqual([round.skipped, round.saved, round.kept, round.back], [[], [], undefined, ['l0', 'l1', 'l2', 'l3', 'l4']])
  assert.deepEqual(ids(dealt(deck, round)), ['l0', 'l1', 'l2', 'l3', 'l4'])
  assert.deepEqual(ids(dealt(deck, round, 'l3')), ['l3', 'l0', 'l1', 'l2', 'l4'])
  assert.deepEqual(ids(dealt(deck, round, 'l8')), ['l0', 'l1', 'l2', 'l3', 'l4'], 'a card that is not back does not join')
  round = save(skip(round, 0, 3), 1)
  assert.deepEqual(ids(dealt(deck, round)), ['l2', 'l4'])
  assert.deepEqual(seen(deck, round), ['0.jpg', '3.jpg', '1.jpg'], 'skipped first, saved on top')
  // reload: the server's deck no longer has the favourites l1 and l4, and no new card takes their place
  const reloaded = deck.filter(i => !['l1', 'l4'].includes(i.id))
  assert.deepEqual(ids(dealt(reloaded, round)), ['l2'])
  round = skip(round, 2)
  assert.deepEqual(dealt(reloaded, round), [])
  assert.deepEqual(ids(dealt(reloaded, { ...round, skipped: round.skipped.slice(0, -1) })), ['l2'], 'undo')
  assert.deepEqual(returning(reloaded, round), ['l0', 'l2', 'l3'])
  assert.deepEqual(ids(dealt(reloaded, replay(reloaded, round))), ['l0', 'l2', 'l3'])
  // more after a replay: new cards, and the replay is over
  round = deal(round)
  assert.equal(round.back, undefined)
  assert.deepEqual(ids(dealt(reloaded, round)), ['l5', 'l6', 'l7', 'l8', 'l9'])
  assert.deepEqual(ids(dealt(deck, replay(deck, save(skip(round, 5, 6, 7, 8), 9)))), ['l5', 'l6', 'l7', 'l8', 'l9'])
})

test('nothing comes back when the deck has none of the five', () => {
  const round = save({ day: 'd', skipped: [], saved: [] }, 0, 1, 2, 3, 4)
  assert.deepEqual(returning(deck.slice(5), round), [])
  assert.deepEqual(returning(deck.slice(5), round, true), [])
  // an end screen left open past midnight: the new day's round has nothing to bring back, so its first five
  const fresh = replay(deck, { day: 'e', skipped: [], saved: [] })
  assert.deepEqual([fresh.back, fresh.limit, ids(dealt(deck, fresh))], [undefined, 5, ['l0', 'l1', 'l2', 'l3', 'l4']])
  assert.deepEqual(returning(deck, { day: 'd', skipped: ['l0', 'l1', 'l2', 'l3', 'l4', 'l5', 'l6'], saved: [] }), ['l2', 'l3', 'l4', 'l5', 'l6'], 'a record from before the limit')
})

test('the photos of the five just seen: skipped first, saved on top, none without a photo', () => {
  let round = save(skip({ day: 'd', skipped: [], saved: [] }, 0, 1, 2), 3, 4)
  assert.deepEqual(seen(deck, round), ['0.jpg', '2.jpg', '3.jpg', '4.jpg'])
  round = save(skip(deal(round), 5, 6, 7, 8), 9)
  assert.deepEqual(seen(deck, round), ['5.jpg', '6.jpg', '7.jpg', '8.jpg', '9.jpg'])
  round = skip(deal(round), 10, 11)
  assert.deepEqual(seen(deck, round), ['10.jpg', '11.jpg'])
  assert.deepEqual(seen(deck, { day: 'd', skipped: ['l0', 'l2', 'l3', 'l5', 'l6', 'l7'], saved: [] }), ['2.jpg', '3.jpg', '5.jpg', '6.jpg', '7.jpg'])
  assert.deepEqual(seen(deck, { day: 'd', skipped: [], saved: [] }), [])
})
