/* Texas Hold'em chip scorer: the table's state and its arithmetic.
   No React, no DOM, no network. Unit-tested in __tests__/poker.test.js.

   The page keeps score for a game played with real cards at a real table:
   who bought how many chips, whose turn the blinds are, and at the end who
   gives whom how many chips. Chips only, whole numbers; nothing here is an
   amount of money.

   Every helper takes a game and returns a new one (or the same object when
   nothing changed), so the page can hand the result straight to setState. */
import { settleBalances } from './settle.js'

export const STORAGE_KEY = 'archbay.poker.v1'
export const MAX_PLAYERS = 12
export const MAX_NAME = 12
export const MAX_CHIPS = 99_999_999

export function newGame() {
  return { v: 1, phase: 'setup', stack: 1000, sb: 5, bb: 10, players: [], hand: 0, button: null, seats: null, history: [], loans: [], nextId: 1 }
}

/** What a chip field holds: a whole number from 0 up, whatever was typed. */
export function toChips(value) {
  const n = Math.floor(Number(String(value ?? '').replace(/[,\s]/g, '')))
  if (!Number.isFinite(n) || n < 0) return 0
  return Math.min(n, MAX_CHIPS)
}

const patchPlayer = (game, id, patch) => ({
  ...game,
  players: game.players.map(p => (p.id === id ? { ...p, ...patch(p) } : p)),
})

/** The starting stack. Before the first hand, a player whose chips were not
 *  set by hand follows it. Once a hand has been played the buy-ins are chips
 *  already bought: the new stack is only the default for later loans and new players. */
export function setStack(game, value) {
  const stack = toChips(value)
  if (game.hand > 0) return { ...game, stack }
  return { ...game, stack, players: game.players.map(p => (p.custom ? p : { ...p, buyIn: stack })) }
}

export function setBlinds(game, { sb = game.sb, bb = game.bb }) {
  return { ...game, sb: toChips(sb), bb: toChips(bb) }
}

/** `error` is a code the page translates: EMPTY, DUPLICATE, FULL.
 *  `username` is set when the player was picked from the host's friends: it
 *  only stops the same friend being seated twice. The name is what is shown
 *  and what the settlement is keyed on, for a friend and a typed name alike. */
export function addPlayer(game, rawName, username = null) {
  const name = String(rawName ?? '').trim().slice(0, MAX_NAME)
  if (!name) return { game, error: 'EMPTY' }
  if (game.players.length >= MAX_PLAYERS) return { game, error: 'FULL' }
  if (game.players.some(p => p.name.toLowerCase() === name.toLowerCase()
    || (username && p.username === username))) return { game, error: 'DUPLICATE' }
  const player = { id: game.nextId, name, buyIn: game.stack, custom: false, final: null, out: false,
    ...(username ? { username: String(username) } : {}) }
  return { game: { ...game, players: [...game.players, player], nextId: game.nextId + 1 }, error: null }
}

/** Seat several friends at once, in the order picked. One who cannot be
 *  seated (name already at the table, table full) does not hold up the rest.
 *  `friends` is [{ username, name }]. */
export function addFriends(game, friends) {
  const added = []
  const skipped = []
  let next = game
  for (const f of friends || []) {
    const out = addPlayer(next, f?.name, f?.username || null)
    if (out.error) skipped.push({ name: String(f?.name ?? ''), error: out.error })
    else { next = out.game; added.push(next.players[next.players.length - 1]) }
  }
  return { game: next, added, skipped }
}

export function removePlayer(game, id) {
  return { ...game, players: game.players.filter(p => p.id !== id), button: game.button === id ? null : game.button, seats: null,
    loans: (game.loans || []).filter(l => l.player !== id) }
}

export const setBuyIn = (game, id, value) => patchPlayer(game, id, () => ({ buyIn: toChips(value), custom: true }))

/** A player out of chips borrows from the bank. Every loan is kept as its own
 *  line (who, how many, in which hand) and counts toward that player's
 *  starting chips; the chips actually in front of them are counted apart, at
 *  the end. Borrowing seats the player again. A loan of 0 is not a loan. */
export function borrow(game, id, value) {
  const amount = toChips(value)
  if (!amount || !game.players.some(p => p.id === id)) return game
  const loans = game.loans || []
  const loan = { id: loans.reduce((m, l) => Math.max(m, l.id), 0) + 1, player: id, amount, hand: game.hand }
  return { ...patchPlayer(game, id, () => ({ out: false })), loans: [...loans, loan] }
}

/** Take back a loan entered by mistake. */
export const removeLoan = (game, loanId) => ({ ...game, loans: (game.loans || []).filter(l => l.id !== loanId) })

/** What a player has borrowed so far. */
export const borrowed = (game, id) => (game.loans || []).reduce((sum, l) => sum + (l.player === id ? l.amount : 0), 0)

/** Starting chips including loans: everything the player was handed. */
export const totalIn = (game, id) => (game.players.find(p => p.id === id)?.buyIn ?? 0) + borrowed(game, id)

/** The chips a player holds at the end; an emptied field is "not counted yet". */
export const setFinal = (game, id, value) =>
  patchPlayer(game, id, () => ({ final: String(value ?? '').trim() === '' ? null : toChips(value) }))

/** Away from the table: skipped by the blinds, still part of the settlement. */
export const toggleOut = (game, id) => patchPlayer(game, id, p => ({ out: !p.out }))

const seated = (game) => game.players.filter(p => !p.out)

/* Who posts what with the button on `buttonId`, among the players seated
   right now: player ids, or null when fewer than two are seated. Heads-up,
   the button is the small blind. */
function seatsFor(game, buttonId) {
  const seats = seated(game)
  const b = seats.findIndex(p => p.id === buttonId)
  if (seats.length < 2 || b < 0) return null
  const at = (k) => seats[(b + k) % seats.length].id
  if (seats.length === 2) return { button: at(0), sb: at(0), bb: at(1) }
  return { button: at(0), sb: at(1), bb: at(2) }
}

/* The first seated player after `fromId`'s place at the table, going round
   in seat order. `fromId` itself may have left the table. */
function nextSeated(game, fromId) {
  const n = game.players.length
  const from = game.players.findIndex(p => p.id === fromId)
  for (let step = 1; step <= n; step++) {
    const p = game.players[(from + step + n) % n]
    if (!p.out) return p.id
  }
  return null
}

/** Who has the button and who posts the blinds this hand. Fixed when the
 *  hand starts: a player who leaves or comes back during a hand changes the
 *  next hand, not this one. Null when fewer than two were seated; then it is
 *  worked out as soon as two are. */
export function blindSeats(game) {
  if (game.hand < 1) return null
  return game.seats ?? seatsFor(game, seated(game).some(p => p.id === game.button) ? game.button : nextSeated(game, game.button))
}

export function startGame(game) {
  if (game.players.length < 2) return game
  if (game.hand > 0) return { ...game, phase: 'play' }
  const button = (seated(game)[0] ?? game.players[0]).id
  return { ...game, phase: 'play', hand: 1, button, seats: seatsFor(game, button), history: [] }
}

/** The button moves to the next seated player after its owner's place, so a
 *  dealer who has just left the table does not make it skip anyone. */
export function nextHand(game) {
  if (game.hand < 1) return game
  const now = blindSeats(game)
  // From the stored dealer; a hand that never had two seated has none, and
  // then from the button's owner, so a fallback shown meanwhile is not counted twice.
  const button = nextSeated(game, game.seats ? now.button : game.button) ?? game.button
  const history = [...(game.history || []), { button: game.button, seats: game.seats }].slice(-500)
  return { ...game, hand: game.hand + 1, button, seats: seatsFor(game, button), history }
}

/** Undo for a mis-tap on "next hand": the hand before, exactly as it was. */
export function prevHand(game) {
  if (game.hand <= 1) return game
  const history = [...(game.history || [])]
  const last = history.pop()
  if (!last) return { ...game, hand: game.hand - 1, history }
  return { ...game, hand: game.hand - 1, button: last.button, seats: last.seats, history }
}

export const goTo = (game, phase) => ({ ...game, phase })

/** Same people, a new night: buy-ins back to one stack, counts cleared. */
export function rematch(game) {
  return {
    ...game,
    phase: 'setup',
    hand: 0,
    button: null,
    seats: null,
    history: [],
    loans: [],
    players: game.players.map(p => ({ ...p, buyIn: game.stack, custom: false, final: null, out: false })),
  }
}

/** The end of the night. Per player: `start` (starting chips), `loans`
 *  (borrowed), `buyIn` (the two together), `final` (chips actually held)
 *  and `net` = final - buyIn. `diff` is counted chips minus chips handed
 *  out: zero when the table adds up. `transfers` is who gives whom, in
 *  chips, and is only worked out once every player's stack has been counted. */
export function results(game) {
  const rows = game.players.map(p => {
    const loans = borrowed(game, p.id)
    const buyIn = p.buyIn + loans
    return { id: p.id, name: p.name, start: p.buyIn, loans, buyIn, final: p.final, net: p.final === null ? null : p.final - buyIn }
  })
  const complete = rows.length > 0 && rows.every(r => r.final !== null)
  const totalBuyIn = rows.reduce((sum, r) => sum + r.buyIn, 0)
  const totalFinal = rows.reduce((sum, r) => sum + (r.final ?? 0), 0)
  const diff = complete ? totalFinal - totalBuyIn : 0
  const name = Object.fromEntries(rows.map(r => [r.id, r.name]))
  const transfers = complete
    ? settleBalances(Object.fromEntries(rows.map(r => [r.id, r.net])), { round: Math.round, eps: 0.5 })
        .map(tx => ({ from: name[tx.from], to: name[tx.to], amount: tx.amount }))
    : []
  const ranked = [...rows].sort((a, b) => (b.net ?? -Infinity) - (a.net ?? -Infinity))
  const totalLoans = rows.reduce((sum, r) => sum + r.loans, 0)
  return { rows, ranked, complete, totalBuyIn, totalLoans, totalFinal, diff, transfers }
}

/** A stored game, or a fresh one when there is none or it cannot be read. */
export function parseStored(text) {
  try {
    const g = JSON.parse(text)
    if (!g || g.v !== 1 || !Array.isArray(g.players)) return newGame()
    if (!['setup', 'play', 'settle'].includes(g.phase)) return newGame()
    const players = g.players.slice(0, MAX_PLAYERS).map((p, i) => ({
      id: Number.isInteger(p.id) ? p.id : i + 1,
      name: String(p.name ?? '').slice(0, MAX_NAME),
      buyIn: toChips(p.buyIn),
      custom: !!p.custom,
      final: p.final === null || p.final === undefined ? null : toChips(p.final),
      out: !!p.out,
      ...(typeof p.username === 'string' && p.username ? { username: p.username.slice(0, 64) } : {}),
    }))
    const ids = new Set(players.map(p => p.id))
    const okSeats = (x) => (x && ['button', 'sb', 'bb'].every(k => ids.has(x[k])) ? { button: x.button, sb: x.sb, bb: x.bb } : null)
    const history = (Array.isArray(g.history) ? g.history : []).slice(-500).map(h => ({ button: h?.button ?? null, seats: okSeats(h?.seats) }))
    const loans = (Array.isArray(g.loans) ? g.loans : [])
      .filter(l => l && ids.has(l.player) && toChips(l.amount) > 0)
      .map((l, i) => ({ id: i + 1, player: l.player, amount: toChips(l.amount), hand: Math.max(0, Math.floor(Number(l.hand) || 0)) }))
    const nextId = Math.max(Number(g.nextId) || 1, ...players.map(p => p.id + 1))
    return {
      v: 1, phase: g.phase, stack: toChips(g.stack), sb: toChips(g.sb), bb: toChips(g.bb),
      players, hand: Math.max(0, Math.floor(Number(g.hand) || 0)), button: g.button ?? null, seats: okSeats(g.seats), history, loans, nextId,
    }
  } catch { return newGame() }
}
