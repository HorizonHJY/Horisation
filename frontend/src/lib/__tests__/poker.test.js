// node --test src/lib/__tests__/poker.test.js
import test from 'node:test'
import assert from 'node:assert/strict'
import { settleBalances } from '../settle.js'
import {
  MAX_PLAYERS, addFriends, addPlayer, blindSeats, newGame, nextHand, parseStored, prevHand, borrow, borrowed, removeLoan, totalIn, rematch,
  removePlayer, results, setBlinds, setBuyIn, setFinal, setStack, startGame, toChips, toggleOut,
} from '../poker.js'

const table = (...names) => names.reduce((g, n) => addPlayer(g, n).game, newGame())
const id = (g, name) => g.players.find(p => p.name === name).id
const names = (g, seats) => seats && Object.fromEntries(
  Object.entries(seats).map(([k, v]) => [k, g.players.find(p => p.id === v).name]))
const count = (g, finals) => Object.entries(finals).reduce((acc, [n, v]) => setFinal(acc, id(acc, n), v), g)

test('friends are seated as ordinary players, once each', () => {
  const g = table('Amy')
  const out = addFriends(g, [
    { username: 'bo_login', name: 'Bo' },
    { username: 'amy2', name: 'amy' },                      // name already at the table
    { username: 'cy_login', name: 'A very long display name' },
  ])
  assert.deepEqual(out.game.players.map(p => p.name), ['Amy', 'Bo', 'A very long '])
  assert.deepEqual(out.added.map(p => p.username), ['bo_login', 'cy_login'])
  assert.deepEqual(out.skipped, [{ name: 'amy', error: 'DUPLICATE' }])
  assert.equal(out.game.players[1].buyIn, g.stack)
  // The same friend under a new display name is still the same friend.
  assert.equal(addPlayer(out.game, 'Bobby', 'bo_login').error, 'DUPLICATE')
  // A typed name carries no username; a reload keeps a friend's.
  assert.equal('username' in out.game.players[0], false)
  assert.equal(parseStored(JSON.stringify(out.game)).players[1].username, 'bo_login')
  assert.equal(rematch(out.game).players[1].username, 'bo_login')
  // A full table seats nobody else.
  const full = Array.from({ length: MAX_PLAYERS }, (_, i) => `P${i}`).reduce((acc, n) => addPlayer(acc, n).game, newGame())
  assert.deepEqual(addFriends(full, [{ username: 'x', name: 'X' }]).skipped, [{ name: 'X', error: 'FULL' }])
})

test('settleBalances pairs the largest debtor with the largest creditor', () => {
  assert.deepEqual(settleBalances({ a: 500, b: -300, c: -200 }), [
    { from: 'b', to: 'a', amount: 300 },
    { from: 'c', to: 'a', amount: 200 },
  ])
  assert.deepEqual(settleBalances({ a: 0, b: 0 }), [])
  assert.ok(settleBalances({ a: 700, b: 300, c: -400, d: -350, e: -250 }).length <= 4)
})

test('settleBalances matches the bill pages on a cents case', () => {
  const cents = (n) => Math.round(n * 100) / 100
  // 100 split three ways, paid by a: the bill pages give b and c 33.33 each.
  const txns = settleBalances({ a: 100 - 100 / 3, b: -100 / 3, c: -100 / 3 }, { round: cents })
  assert.deepEqual(txns, [
    { from: 'b', to: 'a', amount: 33.33 },
    { from: 'c', to: 'a', amount: 33.33 },
  ])
})

test('settleBalances leaves an unbalanced remainder unpaired', () => {
  assert.deepEqual(settleBalances({ a: 500, b: -300 }), [{ from: 'b', to: 'a', amount: 300 }])
})

test('toChips is a whole number from 0 up', () => {
  assert.equal(toChips('1,500'), 1500)
  assert.equal(toChips('12.9'), 12)
  assert.equal(toChips('-5'), 0)
  assert.equal(toChips('abc'), 0)
  assert.equal(toChips(''), 0)
})

test('players: trimmed, unique whatever the case, capped', () => {
  let g = table('Amy')
  assert.equal(g.players[0].buyIn, 1000)
  assert.equal(addPlayer(g, '  ').error, 'EMPTY')
  assert.equal(addPlayer(g, 'amy').error, 'DUPLICATE')
  for (let i = 0; i < MAX_PLAYERS - 1; i++) g = addPlayer(g, `p${i}`).game
  assert.equal(g.players.length, MAX_PLAYERS)
  assert.equal(addPlayer(g, 'late').error, 'FULL')
  assert.equal(removePlayer(g, id(g, 'Amy')).players.length, MAX_PLAYERS - 1)
})

test('the starting stack: followed before the first hand unless set by hand, never after', () => {
  let g = table('Amy', 'Bo')
  g = setBuyIn(g, id(g, 'Bo'), 500)
  // Typed digit by digit: 5, 50, 500, 5000. Bo's own 500 is not mistaken for the default.
  for (const typed of ['5', '50', '500', '5000']) g = setStack(g, typed)
  assert.deepEqual(g.players.map(p => p.buyIn), [5000, 500])
  // Mid-game, from either tab: chips already bought stay as they are.
  g = nextHand(startGame(g))
  g = setStack({ ...g, phase: 'setup' }, 2000)
  assert.deepEqual(g.players.map(p => p.buyIn), [5000, 500])
  assert.equal(g.stack, 2000)
  assert.equal(totalIn(borrow(g, id(g, 'Amy'), g.stack), id(g, 'Amy')), 7000)
})

test('a loan from the bank is recorded line by line and kept apart from the starting chips', () => {
  let g = nextHand(startGame(table('Amy', 'Bo', 'Cy')))
  g = toggleOut(g, id(g, 'Bo'))
  g = borrow(g, id(g, 'Bo'), 1000)
  g = borrow(nextHand(g), id(g, 'Bo'), '500')
  assert.deepEqual(g.loans, [
    { id: 1, player: id(g, 'Bo'), amount: 1000, hand: 2 },
    { id: 2, player: id(g, 'Bo'), amount: 500, hand: 3 },
  ])
  assert.equal(g.players[1].buyIn, 1000, 'the starting chips themselves do not move')
  assert.equal(borrowed(g, id(g, 'Bo')), 1500)
  assert.equal(totalIn(g, id(g, 'Bo')), 2500)
  assert.equal(g.players[1].out, false, 'borrowing seats the player again')
  assert.equal(borrow(g, id(g, 'Bo'), 0), g, 'a loan of nothing is not recorded')
  assert.equal(borrow(g, 999, 100), g)
  g = removeLoan(g, 1)
  assert.equal(totalIn(g, id(g, 'Bo')), 1500)
  assert.equal(borrow(g, id(g, 'Amy'), 200).loans.at(-1).id, 3)
})

test('blinds: three or more players, the two seats after the button', () => {
  let g = startGame(table('Amy', 'Bo', 'Cy', 'Di'))
  assert.equal(g.hand, 1)
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Amy', sb: 'Bo', bb: 'Cy' })
  g = nextHand(g)
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Bo', sb: 'Cy', bb: 'Di' })
  g = nextHand(nextHand(g))
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Di', sb: 'Amy', bb: 'Bo' })
  assert.equal(g.hand, 4)
  g = prevHand(g)
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Cy', sb: 'Di', bb: 'Amy' })
  assert.equal(prevHand(startGame(table('Amy', 'Bo'))).hand, 1)
})

test('blinds: heads-up, the button posts the small blind', () => {
  let g = startGame(table('Amy', 'Bo'))
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Amy', sb: 'Amy', bb: 'Bo' })
  g = nextHand(g)
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Bo', sb: 'Bo', bb: 'Amy' })
})

test('leaving the table changes the next hand, not this one', () => {
  let g = startGame(table('Amy', 'Bo', 'Cy', 'Di'))
  g = toggleOut(g, id(g, 'Bo'))
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Amy', sb: 'Bo', bb: 'Cy' })
  g = nextHand(g)
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Cy', sb: 'Di', bb: 'Amy' })
  // The dealer busts and leaves before "next hand": the button goes to the
  // next seat once, not twice.
  g = toggleOut(g, id(g, 'Cy'))
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Cy', sb: 'Di', bb: 'Amy' })
  g = nextHand(g)
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Di', sb: 'Di', bb: 'Amy' })
  g = nextHand(g)
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Amy', sb: 'Amy', bb: 'Di' })
})

test('the dealer leaving, four at the table: nobody is skipped', () => {
  let g = nextHand(nextHand(startGame(table('A', 'B', 'C', 'D'))))
  assert.deepEqual(names(g, blindSeats(g)), { button: 'C', sb: 'D', bb: 'A' })
  g = nextHand(toggleOut(g, id(g, 'C')))
  assert.deepEqual(names(g, blindSeats(g)), { button: 'D', sb: 'A', bb: 'B' })
})

test('fewer than two seated: no blinds until someone is back', () => {
  let g = startGame(table('Amy', 'Bo', 'Cy'))
  g = toggleOut(toggleOut(g, id(g, 'Bo')), id(g, 'Cy'))
  g = nextHand(g)
  assert.equal(g.hand, 2)
  assert.equal(blindSeats(g), null)
  g = toggleOut(g, id(g, 'Cy'))
  assert.deepEqual(names(g, blindSeats(g)), { button: 'Amy', sb: 'Amy', bb: 'Cy' })
})

test('previous hand is a true undo, whoever sat down or left since', () => {
  let g = nextHand(startGame(table('Amy', 'Bo', 'Cy', 'Di')))
  const before = blindSeats(g)
  g = nextHand(g)
  g = toggleOut(g, id(g, 'Amy'))
  g = prevHand(g)
  assert.equal(g.hand, 2)
  assert.deepEqual(blindSeats(g), before)
  assert.deepEqual(names(g, blindSeats(prevHand(g))), { button: 'Amy', sb: 'Bo', bb: 'Cy' })
})

test('blind sizes are whole chips', () => {
  const g = setBlinds(newGame(), { sb: '25', bb: '50.7' })
  assert.deepEqual([g.sb, g.bb], [25, 50])
})

test('results: nets, totals and who gives whom, in chips', () => {
  let g = startGame(table('Amy', 'Bo', 'Cy', 'Di'))
  g = borrow(g, id(g, 'Di'), 1000)               // Di: 1000 to start, 1000 borrowed
  assert.equal(results(g).complete, false)
  assert.deepEqual(results(g).transfers, [])
  g = count(g, { Amy: 2600, Bo: 1400, Cy: 0, Di: 1000 })
  const r = results(g)
  assert.equal(r.complete, true)
  assert.equal(r.totalBuyIn, 5000)
  assert.deepEqual(r.rows.find(x => x.name === 'Di'), { id: id(g, 'Di'), name: 'Di', start: 1000, loans: 1000, buyIn: 2000, final: 1000, net: -1000 })
  assert.equal(r.totalFinal, 5000)
  assert.equal(r.diff, 0)
  assert.deepEqual(r.ranked.map(x => [x.name, x.net]), [['Amy', 1600], ['Bo', 400], ['Cy', -1000], ['Di', -1000]])
  assert.deepEqual(r.transfers, [
    { from: 'Cy', to: 'Amy', amount: 1000 },
    { from: 'Di', to: 'Amy', amount: 600 },
    { from: 'Di', to: 'Bo', amount: 400 },
  ])
  // What is given equals what is received, player by player.
  const flow = {}
  for (const tx of r.transfers) { flow[tx.from] = (flow[tx.from] || 0) - tx.amount; flow[tx.to] = (flow[tx.to] || 0) + tx.amount }
  for (const row of r.rows) assert.equal(flow[row.name] || 0, row.net, row.name)
})

test('results: a miscount is reported, not hidden', () => {
  let g = count(startGame(table('Amy', 'Bo')), { Amy: 1500, Bo: 400 })
  assert.equal(results(g).diff, -100)
  g = setFinal(g, id(g, 'Bo'), '')
  assert.equal(g.players[1].final, null)
  assert.equal(results(g).complete, false)
  assert.equal(results(g).diff, 0)
})

test('rematch keeps the people and clears the night', () => {
  let g = count(nextHand(startGame(table('Amy', 'Bo'))), { Amy: 2000, Bo: 0 })
  g = rematch(borrow(g, id(g, 'Bo'), 1000))
  assert.deepEqual(g.loans, [])
  assert.equal(g.phase, 'setup')
  assert.equal(g.hand, 0)
  assert.deepEqual(g.players.map(p => [p.name, p.buyIn, p.final]), [['Amy', 1000, null], ['Bo', 1000, null]])
  assert.equal(startGame(g).hand, 1)
})

test('a stored game survives a reload; anything unreadable starts fresh', () => {
  const g = borrow(count(nextHand(startGame(table('Amy', 'Bo', 'Cy'))), { Amy: 1200 }), 2, 750)
  assert.deepEqual(parseStored(JSON.stringify(g)), g)
  assert.deepEqual(parseStored('not json'), newGame())
  assert.deepEqual(parseStored(JSON.stringify({ v: 2, players: [] })), newGame())
  assert.deepEqual(parseStored(null), newGame())
})
