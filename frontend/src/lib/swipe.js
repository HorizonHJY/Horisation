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
   or a chat continues the deck. Cards are dealt five at a time: `limit` is how
   many swipes the round allows so far (missing = the first five), `from` how
   many were saved before the latest five. In a replay `back` holds the ids
   that came back, and they are the whole hand. Another day's record is ignored.
   Storage that throws reads as empty. */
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

export const DEAL = 5
const swiped = (round) => round.skipped.length + round.saved.length

/** The cards on show: what remains, cut to what is left of the dealt five; in
 *  a replay, the cards that came back. Undo and a save that failed give a
 *  swipe back, so the card returns. */
export function dealt(items, round, first) {
  const left = remaining(items, round, first)
  return round.back ? left.filter(i => round.back.includes(i.id))
    : left.slice(0, Math.max(0, (round.limit ?? DEAL) - swiped(round)))
}

/** The round with five more dealt; a replay ends. */
export function deal({ back, ...round }) {
  return { ...round, limit: swiped(round) + DEAL, from: round.saved.length }
}

// Ids of the latest five as swiped: the skipped ones, then the saved ones.
function latest(round) {
  if (round.back) return round.back
  const saved = round.saved.slice(round.from || 0).map(s => s.id)
  const n = Math.max(0, swiped(round) - (round.limit ?? DEAL) + DEAL - saved.length)
  return [...round.skipped.slice(round.skipped.length - n), ...saved].slice(-DEAL)
}

/** The swiped ids a replay brings back: the latest five, with `all` every one.
 *  Only what the loaded deck still has (the server leaves favourites out). */
export function returning(items, round, all) {
  const ids = all ? [...round.skipped, ...round.saved.map(s => s.id)] : latest(round)
  return items.map(i => i.id).filter(id => ids.includes(id))
}

/** The round with those cards back, the saved ones too: the latest five as
 *  they are, nothing new beside them, or with `all` the day from its first five. */
export function replay(items, round, all) {
  const back = returning(items, round, all)
  const out = (list, id = x => x) => list.filter(x => !back.includes(id(x)))
  const next = { ...round, skipped: all ? [] : out(round.skipped), saved: out(round.saved, s => s.id) }
  return all || !back.length ? deal(next) : { ...next, back }   // none back: a new day began, its first five
}

/** Photos of the latest five as swiped: the skipped ones, then the saved ones.
 *  No photo, no entry. */
export function seen(items, round) {
  const url = Object.fromEntries([...items.map(i => [i.id, i.images?.[0]?.url]), ...round.saved.map(s => [s.id, s.url])])
  const ids = latest(round)
  return [...ids.filter(id => round.skipped.includes(id)), ...ids.filter(id => round.saved.some(s => s.id === id))]
    .map(id => url[id]).filter(Boolean)
}
