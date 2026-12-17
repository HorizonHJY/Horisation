import { parseTs } from '../i18n/fmt.js'

// Market → My Listings: status grouping, date-order choice, and the
// date-only stamp the owner's own cards use.
//
// Plain ES module (no React, no JSX) so `node --test` can import it and
// prove the order without a DOM.

/** What the owner needs to act on first, last to last: still for sale,
 *  then held for someone, then parked, then done, then gone. A status the
 *  client does not know about sorts after all of them rather than first. */
export const MINE_STATUS_RANK = { active: 0, reserved: 1, paused: 2, sold: 3, removed: 4 }
const UNKNOWN_RANK = 9

export const statusRank = status =>
  (Object.prototype.hasOwnProperty.call(MINE_STATUS_RANK, status) ? MINE_STATUS_RANK[status] : UNKNOWN_RANK)

/** The two date orders the toolbar offers. `newest` is the default. */
export const MINE_SORT_CODES = ['newest', 'oldest']
export const MINE_SORT_DEFAULT = 'newest'

const timeOf = (listing) => {
  if (!listing?.created_at) return 0
  const ms = parseTs(listing.created_at).getTime()
  return Number.isNaN(ms) ? 0 : ms
}

/** One status chip, or every row when the chip is `all` / missing. */
export function filterMyListings(rows, status = 'all') {
  if (!Array.isArray(rows)) return []
  if (!status || status === 'all') return rows
  return rows.filter(l => l.status === status)
}

/**
 * Status groups first, date order inside each group. The sort control only
 * flips the dates: `oldest` must not pull sold rows above active ones, which
 * is the whole reason the rank is compared before the timestamp.
 * Returns a new array; the input is left alone.
 */
export function sortMyListings(rows, sort = MINE_SORT_DEFAULT) {
  if (!Array.isArray(rows)) return []
  const dir = sort === 'oldest' ? -1 : 1
  return [...rows].sort((a, b) => {
    const ra = statusRank(a?.status)
    const rb = statusRank(b?.status)
    if (ra !== rb) return ra - rb
    const byDate = timeOf(b) - timeOf(a)
    if (byDate) return dir * byDate
    // Same group, same timestamp: a stable key, so the grid never reshuffles
    // between renders.
    return String(a?.id ?? '').localeCompare(String(b?.id ?? ''))
  })
}

// App display timezone. Keep this the single source until a shared locale
// constant exists elsewhere; all date-only formatting for listings uses it.
const APP_TZ = 'America/Chicago'

/**
 * The owner's own listing date, as a calendar day and never a clock time:
 * `2026-12-08`. The API sends unzoned ISO timestamps, so the written date is
 * taken as-is rather than re-zoned, which would drift a day either side of
 * midnight. A value that does carry a zone is converted to the app's zone.
 * Same text in both languages, like the money formatter.
 */
export function listingDateOnly(value) {
  if (!value) return ''
  const s = String(value).trim()
  // Unzoned timestamps are UTC (same rule as fmt.js): the old PLAIN_DATE
  // short-circuit returned the written date and put 03:00 UTC on the wrong
  // Chicago day. Date-only values already resolve to noon UTC in parseTs.
  const d = parseTs(s)
  if (Number.isNaN(d.getTime())) return s
  try {
    return new Intl.DateTimeFormat('en-CA', {
      year: 'numeric', month: '2-digit', day: '2-digit', timeZone: APP_TZ,
    }).format(d)
  } catch { return s }
}
