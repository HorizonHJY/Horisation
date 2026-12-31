export const STARS = 5

/** What a restaurant is rated on, in the order shown. */
export const PARTS = ['rating_value', 'rating_taste', 'rating_portion']

/** Preview of the weighted total while a form is open. The weights come from
 *  the API (places_db.RATING_WEIGHTS) and the saved total is the server's:
 *  parts left empty (null) drop out and the rest are re-weighted. */
export function weightedScore(parts, weights) {
  const filled = Object.keys(weights || {}).filter(key => parts[key] != null)
  if (!filled.length) return null
  return filled.reduce((sum, key) => sum + weights[key] * parts[key], 0)
    / filled.reduce((sum, key) => sum + weights[key], 0)
}

/** Half-star value for a click `x` px into a row of stars `width` px wide. */
export function starAt(x, width) {
  return Math.min(STARS, Math.max(0.5, Math.ceil((x / width) * STARS * 2) / 2))
}

const TIERS = [[4.8, 'top'], [4.4, 'great'], [3.8, 'good'], [3, 'fair']]

/** Which verdict a total gets, by the one-decimal number people see. */
export function verdictTier(score) {
  const shown = Math.round(score * 10) / 10
  return TIERS.find(([from]) => shown >= from)?.[1] ?? 'poor'
}
