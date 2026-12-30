// Pure pieces of the swipe deck (components/SwipeDeck.jsx, pages/MarketSwipe.jsx).
// No React, no DOM, so `node --test` can import it.

export const THROW_RATIO = 0.28   // of the card's width
export const FLICK = 0.5          // px per ms

/** Where a released card goes: 'left', 'right', or null to spring back.
 *  `dx` is its offset in px, `vx` the release velocity in px/ms. A flick wins
 *  over distance, also when it heads back toward the middle. */
export function throwDecision(dx, vx, width) {
  if (Math.abs(vx) >= FLICK) return Math.sign(vx) === Math.sign(dx) ? side(dx) : null
  return Math.abs(dx) >= width * THROW_RATIO ? side(dx) : null
}
const side = (dx) => (dx > 0 ? 'right' : 'left')

/** Today in the site's zone, YYYY-MM-DD: the shelf changes with that day. */
export function chicagoDay(now = new Date()) {
  return new Intl.DateTimeFormat('en-CA', {
    year: 'numeric', month: '2-digit', day: '2-digit', timeZone: 'America/Chicago',
  }).format(now)
}

/* Today's round, kept in this browser only, one per account (or guest): the
   ids skipped and a thumbnail of each one saved, so coming back from a listing
   or a chat continues the deck. Another day's record is ignored. Storage that
   throws reads as empty. */
const KEY = 'archbay.swipe.round'
const store = () => globalThis.localStorage
const keyOf = (username) => `${KEY}:${username || ''}`

export function readRound(day, username, storage = store) {
  try {
    const r = JSON.parse(storage().getItem(keyOf(username)))
    if (r?.day === day && Array.isArray(r.skipped) && Array.isArray(r.saved)) return r
  } catch { /* private mode, bad JSON */ }
  return { day, skipped: [], saved: [] }
}

export function writeRound(round, username, storage = store) {
  try { storage().setItem(keyOf(username), JSON.stringify(round)) } catch { /* private mode, full */ }
}

/** The cards still to show: neither skipped nor saved in this round. `first`
 *  is the id to open on, when it is still among them. */
export function remaining(items, round, first) {
  const gone = new Set([...round.skipped, ...round.saved.map(s => s.id)])
  const left = items.filter(i => !gone.has(i.id))
  const top = left.find(i => i.id === first)
  return top ? [top, ...left.filter(i => i !== top)] : left
}
