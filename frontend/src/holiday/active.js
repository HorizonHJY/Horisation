/**
 * Which holiday is on. Pure: no React, no imports, so `node --test` runs it.
 * This is the only place that decides; see `config.js` for the table.
 */

export const PREVIEW_PARAM = 'holiday'
export const PREVIEW_KEY = 'archbay.holiday.preview'
/** ?holiday=none shows the ordinary site on a holiday; so does the site setting 'none'. */
export const PREVIEW_NONE = 'none'

const isChoice = (v, holidays) => v === PREVIEW_NONE || holidays.some(h => h.id === v)

/** Today's calendar day in Chicago, 'YYYY-MM-DD'. */
export function chicagoDay(now = new Date()) {
  const parts = new Intl.DateTimeFormat('en-US', {
    timeZone: 'America/Chicago', year: 'numeric', month: '2-digit', day: '2-digit',
  }).formatToParts(now)
  const get = (type) => parts.find(p => p.type === type)?.value
  return `${get('year')}-${get('month')}-${get('day')}`
}

/** The id of the holiday that covers `day` ('YYYY-MM-DD'), or null. */
export function holidayOn(day, holidays) {
  const year = day.slice(0, 4)
  const monthDay = day.slice(5)
  for (const h of holidays) {
    if (h.yearly) {
      const [from, to] = h.yearly
      // A range may run over New Year (12-30 … 01-02).
      const inside = from <= to
        ? monthDay >= from && monthDay <= to
        : monthDay >= from || monthDay <= to
      if (inside) return h.id
    }
    const range = h.dates?.[year]
    if (range && day >= range[0] && day <= range[1]) return h.id
  }
  return null
}

/**
 * The preview override. `?holiday=<id>` forces a holiday, `?holiday=none`
 * forces the ordinary site, any other value clears the override. The choice
 * is kept for the tab (sessionStorage), because the app drops the query
 * string on its first redirect.
 *
 * Returns an id, PREVIEW_NONE, or undefined when there is no override.
 */
export function previewOverride(search, storage, holidays) {
  const known = (v) => isChoice(v, holidays)
  let asked = null
  try { asked = new URLSearchParams(search || '').get(PREVIEW_PARAM) } catch { /* bad query */ }
  if (asked !== null) {
    try {
      if (known(asked)) storage?.setItem(PREVIEW_KEY, asked)
      else storage?.removeItem(PREVIEW_KEY)
    } catch { /* private mode */ }
    return known(asked) ? asked : undefined
  }
  try {
    const kept = storage?.getItem(PREVIEW_KEY)
    if (kept && known(kept)) return kept
  } catch { /* private mode */ }
  return undefined
}

/** The holiday to show now: the preview override if there is one, else what
 *  Horizon set for the site, else ('auto', unknown or not read) the calendar. */
export function activeHoliday({ now = new Date(), search = '', storage = null, site, holidays }) {
  const forced = previewOverride(search, storage, holidays) ?? (isChoice(site, holidays) ? site : null)
  if (forced === PREVIEW_NONE) return null
  if (forced) return forced
  return holidayOn(chicagoDay(now), holidays)
}
