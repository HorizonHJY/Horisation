// Pure helpers for the System → Version section. No React, no network;
// unit-tested directly.

/** Pick the summary for the current UI language, falling back to the other
 *  one if the chosen side is empty. `release` may be null or undefined. */
export function summaryOf(release, lang) {
  if (!release) return ''
  const zh = release.summary_zh || ''
  const en = release.summary_en || ''
  if (lang === 'zh') return zh || en
  return en || zh
}

/** The version Settings shows: the newest row of the version history, as
 *  `GET /api/version` returns it, so it always equals System → Version. Until
 *  that answers, or when it fails or the table is empty, the version stamped
 *  into this bundle at build time (release.json) stands in. Never blank. */
export function shownVersion(apiResult, buildVersion) {
  const live = apiResult?.ok ? apiResult.release?.version : null
  if (typeof live === 'string' && live.trim()) return live.trim()
  return typeof buildVersion === 'string' && buildVersion ? buildVersion : 'dev'
}

/** Format an ISO-8601 datetime as a YYYY-MM-DD string in UTC. Invalid or
 *  missing input returns an em dash so the UI never shows "NaN-NaN-NaN". */
export function dateOf(iso) {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return '—'
  const y = d.getUTCFullYear()
  const m = String(d.getUTCMonth() + 1).padStart(2, '0')
  const day = String(d.getUTCDate()).padStart(2, '0')
  return `${y}-${m}-${day}`
}

/** Sort releases newest first by released_at, with version desc as a
 *  deterministic tie-break — mirrors the backend ordering. Pure: does not
 *  mutate the input. */
export function sortReleasesDesc(rows) {
  return [...(rows || [])].sort((a, b) => {
    const da = a?.released_at || ''
    const db = b?.released_at || ''
    if (da !== db) return da < db ? 1 : -1
    const va = a?.version || ''
    const vb = b?.version || ''
    if (va !== vb) return va < vb ? 1 : -1
    return 0
  })
}
