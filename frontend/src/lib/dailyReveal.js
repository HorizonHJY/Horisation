// Which side of today's card is up, when the server and this device disagree.
//
// The server (tarot_daily.revealed_at) is the source of truth: it is what
// makes a card turned on the phone open face up on the laptop. localStorage
// holds one thing only — the day of a flip this device has not yet managed to
// tell the server about (the POST failed, or the browser was offline). On the
// next load the server wins, and a pending flip for today is re-sent once.
//
// Pure functions, so the decision is unit-tested without React or a browser;
// DailyCard.jsx owns the effects.

export const PENDING_KEY = 'archbay.dailyReveal.pending'

const safe = fn => { try { return fn() } catch { return undefined } }

/** The day (YYYY-MM-DD) of an unsynced flip, or null. */
export function readPending(storage) {
  const v = safe(() => storage && storage.getItem(PENDING_KEY))
  return typeof v === 'string' && v ? v : null
}

export function writePending(storage, day) {
  if (!day) return
  safe(() => storage && storage.setItem(PENDING_KEY, day))
}

export function clearPending(storage) {
  safe(() => storage && storage.removeItem(PENDING_KEY))
}

/**
 * Decide the card's side from what the server said and what this device
 * remembers.
 *
 *   server   true / false from GET /api/tarot/daily; null when unknown
 *   local    day of a pending (unsynced) flip, or null
 *   day      today's business day from the same response
 *
 * Returns { revealed, resync, keepLocal }:
 *   revealed   show the card face up
 *   resync     the server does not know about a flip that happened here;
 *              send POST /daily/reveal again
 *   keepLocal  the pending marker is still meaningful; false means clear it
 */
export function resolveRevealed({ server, local, day }) {
  const localToday = Boolean(day) && local === day
  if (server === true) return { revealed: true, resync: false, keepLocal: false }
  if (server === false) {
    if (localToday) return { revealed: true, resync: true, keepLocal: true }
    return { revealed: false, resync: false, keepLocal: false }
  }
  // Server state unknown (offline fallback): trust only today's own flip.
  return { revealed: localToday, resync: false, keepLocal: localToday }
}
