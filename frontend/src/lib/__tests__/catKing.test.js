import test from 'node:test'
import assert from 'node:assert/strict'
import { breedOf, heads, headsIn, pollMs, ranking, tableAt } from '../catKing.js'
import { LOOKS } from '../cat3d.js'

test('cat heads: the whole deck has 171', () => {
  assert.deepEqual([1, 5, 10, 11, 55, 100, 104].map(heads), [1, 2, 3, 5, 7, 3, 1])
  assert.equal(headsIn(Array.from({ length: 104 }, (_, i) => i + 1)), 171)
})

test('ten seats, six coats the cat renderer knows, the site cat first', () => {
  assert.equal(breedOf(1), 'tuxedo')
  for (let s = 1; s <= 10; s++) assert.ok(LOOKS[breedOf(s)], `seat ${s}`)
  assert.equal(new Set([1, 2, 3, 4, 5, 6].map(breedOf)).size, 6)
})

const match = {
  rows: [[3, 8, 12, 15, 20], [40], [60], [90]],
  steps: [
    { user: 'a', card: 22, row: 0, took: [3, 8, 12, 15, 20], at: 100 },
    { user: 'b', card: 41, row: 1, took: [], at: 102 },
    { user: 'c', card: 2, row: 2, took: [60], at: 110 },
  ],
}

test('cards reach their rows one by one, on the server clock', () => {
  const before = tableAt(match, 99)
  assert.deepEqual(before.rows, match.rows)
  assert.deepEqual([before.placed, before.taking], [[], []])
  assert.deepEqual(before.pending, { a: 8, c: 3 })

  const sixth = tableAt(match, 100.1)                 // the sixth card lies beside the five it takes
  assert.deepEqual(sixth.rows[0], [3, 8, 12, 15, 20, 22])
  assert.deepEqual(sixth.taking, [0])

  const taken = tableAt(match, 101)
  assert.deepEqual(taken.rows[0], [22])
  assert.deepEqual([taken.taking, taken.pending], [[], { c: 3 }])

  const low = tableAt(match, 110.1)                   // below every row: nothing lies beside the cards it takes
  assert.deepEqual([low.rows[2], low.taking, low.placed], [[60], [2], [22, 41, 2]])

  const end = tableAt(match, 999)
  assert.deepEqual(end.rows, [[22], [40, 41], [2], [90]])
  assert.deepEqual(end.placed, [22, 41, 2])
  assert.deepEqual(match.rows[0].length, 5)           // the state itself is not touched
})

test('ranking: fewest first, and not before the table has shown it', () => {
  const players = [{ username: 'a', seat: 1 }, { username: 'b', seat: 2 }, { username: 'c', seat: 3 }]
  const seats = { a: { total: 8 }, b: { total: 3 }, c: { total: 3 } }
  assert.deepEqual(ranking(players, seats).map(p => p.username), ['b', 'c', 'a'])
  assert.deepEqual(ranking(players, seats, { a: 8 }).map(p => [p.username, p.total]), [['a', 0], ['b', 3], ['c', 3]])
})

test('the table is asked every second, the waiting room every three', () => {
  assert.deepEqual(['lobby', 'choose', 'reveal', 'take', 'round', 'over'].map(pollMs), [3000, 1000, 1000, 1000, 1000, 3000])
})
