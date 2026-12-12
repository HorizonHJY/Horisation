// Which side of today's card is up, when the server and this device disagree.
//
// The server (tarot_daily.revealed_at) is the source of truth: it is what
// makes a card turned on the phone open face up on the laptop. localStorage
// holds one thing only — the key of a flip this device has not yet managed to
// tell the server about (the POST failed, or the browser was offline). On the
// next load the server wins, and a pending flip for the same person, day and
// card is re-sent once. The key carries the username so that on a shared
// browser one account's unsent flip can never open, or report, another's.
//
// Pure functions, so the decision is unit-tested without React or a browser;
// DailyCard.jsx owns the effects.

export const PENDING_KEY = 'archbay.dailyReveal.pending'

const safe = fn => { try { return fn() } catch { return undefined } }

/** Identity of one person's card for one day; null when any part is missing. */
export function pendingKey({ username, day, card }) {
  if (!username || !day || !card) return null
  return `${username}:${day}:${card}`
}

/** The key of an unsynced flip, or null. */
export function readPending(storage) {
  const v = safe(() => storage && storage.getItem(PENDING_KEY))
  return typeof v === 'string' && v ? v : null
}

export function writePending(storage, key) {
  if (!key) return
  safe(() => storage && storage.setItem(PENDING_KEY, key))
}

export function clearPending(storage) {
  safe(() => storage && storage.removeItem(PENDING_KEY))
}

/**
 * Decide the card's side from what the server said and what this device
 * remembers.
 *
 *   server   true / false from GET /api/tarot/daily; null when unknown
 *   local    key of a pending (unsynced) flip, or null
 *   key      pendingKey() for the signed-in person and today's card
 *
 * Returns { revealed, resync, keepLocal }:
 *   revealed   show the card face up
 *   resync     the server does not know about a flip that happened here;
 *              send POST /daily/reveal again
 *   keepLocal  the pending marker is still meaningful; false means clear it
 */
export function resolveRevealed({ server, local, key }) {
  const mine = Boolean(key) && local === key
  if (server === true) return { revealed: true, resync: false, keepLocal: false }
  if (server === false) {
    if (mine) return { revealed: true, resync: true, keepLocal: true }
    return { revealed: false, resync: false, keepLocal: false }
  }
  // Server state unknown (offline fallback): trust only this person's own
  // flip of this very card.
  return { revealed: mine, resync: false, keepLocal: mine }
}
