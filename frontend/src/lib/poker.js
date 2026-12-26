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
  return { v: 1, phase: 'setup', stack: 1000, sb: 5, bb: 10, players: [], hand: 0, button: null, nextId: 1 }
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

/** The starting stack. A player still on the old default follows it. */
export function setStack(game, value) {
  const stack = toChips(value)
  const inSetup = game.phase === 'setup'
  return {
    ...game,
    stack,
    players: game.players.map(p => (inSetup && p.buyIn === game.stack ? { ...p, buyIn: stack } : p)),
  }
}

export function setBlinds(game, { sb = game.sb, bb = game.bb }) {
  return { ...game, sb: toChips(sb), bb: toChips(bb) }
}

/** `error` is a code the page translates: EMPTY, DUPLICATE, FULL. */
export function addPlayer(game, rawName) {
  const name = String(rawName ?? '').trim().slice(0, MAX_NAME)
  if (!name) return { game, error: 'EMPTY' }
  if (game.players.length >= MAX_PLAYERS) return { game, error: 'FULL' }
  if (game.players.some(p => p.name.toLowerCase() === name.toLowerCase())) return { game, error: 'DUPLICATE' }
  const player = { id: game.nextId, name, buyIn: game.stack, final: null, out: false }
  return { game: { ...game, players: [...game.players, player], nextId: game.nextId + 1 }, error: null }
}

export function removePlayer(game, id) {
  return { ...game, players: game.players.filter(p => p.id !== id), button: game.button === id ? null : game.button }
}

export const setBuyIn = (game, id, value) => patchPlayer(game, id, () => ({ buyIn: toChips(value) }))

/** One more starting stack for a player who bought back in. */
export const rebuy = (game, id) => patchPlayer(game, id, p => ({ buyIn: Math.min(p.buyIn + game.stack, MAX_CHIPS), out: false }))

/** The chips a player holds at the end; an emptied field is "not counted yet". */
export const setFinal = (game, id, value) =>
  patchPlayer(game, id, () => ({ final: String(value ?? '').trim() === '' ? null : toChips(value) }))

/** Away from the table: skipped by the blinds, still part of the settlement. */
export const toggleOut = (game, id) => patchPlayer(game, id, p => ({ out: !p.out }))

const seated = (game) => game.players.filter(p => !p.out)

/* The seat the button is on, as an index into the seated players. When the
   button's owner has left the table (or the game), it sits with the next
   player still seated after their place. */
function buttonIndex(game, seats) {
  if (!seats.length) return -1
  const at = seats.findIndex(p => p.id === game.button)
  if (at >= 0) return at
  const from = game.players.findIndex(p => p.id === game.button)
  if (from < 0) return 0
  for (let step = 1; step <= game.players.length; step++) {
    const p = game.players[(from + step) % game.players.length]
    const i = seats.findIndex(s => s.id === p.id)
    if (i >= 0) return i
  }
  return 0
}

/** Who has the button and who posts the blinds this hand: player ids, or
 *  null when fewer than two are seated. Heads-up, the button is the small
 *  blind. */
export function blindSeats(game) {
  const seats = seated(game)
  if (seats.length < 2) return null
  const b = buttonIndex(game, seats)
  const at = (k) => seats[(b + k) % seats.length].id
  if (seats.length === 2) return { button: at(0), sb: at(0), bb: at(1) }
  return { button: at(0), sb: at(1), bb: at(2) }
}

export function startGame(game) {
  if (game.players.length < 2) return game
  if (game.hand > 0) return { ...game, phase: 'play' }
  return { ...game, phase: 'play', hand: 1, button: game.players[0].id }
}

function moveButton(game, step) {
  const seats = seated(game)
  if (seats.length < 2) return game.button
  // Always one seat on from the button the table is looking at.
  const b = buttonIndex(game, seats)
  return seats[(b + step + seats.length) % seats.length].id
}

export function nextHand(game) {
  if (game.hand < 1) return game
  return { ...game, hand: game.hand + 1, button: moveButton(game, 1) }
}

/** Undo for a mis-tap on "next hand". */
export function prevHand(game) {
  if (game.hand <= 1) return game
  return { ...game, hand: game.hand - 1, button: moveButton(game, -1) }
}

export const goTo = (game, phase) => ({ ...game, phase })

/** Same people, a new night: buy-ins back to one stack, counts cleared. */
export function rematch(game) {
  return {
    ...game,
    phase: 'setup',
    hand: 0,
    button: null,
    players: game.players.map(p => ({ ...p, buyIn: game.stack, final: null, out: false })),
  }
}

/** The end of the night. `diff` is counted chips minus bought chips: zero
 *  when the table adds up. `transfers` is who gives whom, in chips, and is
 *  only worked out once every player's stack has been counted. */
export function results(game) {
  const rows = game.players.map(p => ({
    id: p.id,
    name: p.name,
    buyIn: p.buyIn,
    final: p.final,
    net: p.final === null ? null : p.final - p.buyIn,
  }))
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
  return { rows, ranked, complete, totalBuyIn, totalFinal, diff, transfers }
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
      final: p.final === null || p.final === undefined ? null : toChips(p.final),
      out: !!p.out,
    }))
    const nextId = Math.max(Number(g.nextId) || 1, ...players.map(p => p.id + 1))
    return {
      v: 1, phase: g.phase, stack: toChips(g.stack), sb: toChips(g.sb), bb: toChips(g.bb),
      players, hand: Math.max(0, Math.floor(Number(g.hand) || 0)), button: g.button ?? null, nextId,
    }
  } catch { return newGame() }
}
