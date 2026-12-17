import { parseTs } from './i18n/fmt.js'

/**
 * Returns a dictionary key (auth.password*) naming the failed requirement, or
 * null if valid. Callers show it with t(key) so the message follows the
 * language. Requirements: 8+ chars, uppercase, lowercase, digit.
 */
export function validatePassword(pw) {
  if (pw.length < 8)        return 'auth.passwordLength'
  if (!/[A-Z]/.test(pw))    return 'auth.passwordUpper'
  if (!/[a-z]/.test(pw))    return 'auth.passwordLower'
  if (!/\d/.test(pw))       return 'auth.passwordNumber'
  return null
}

// ── Shared date/time formatting ────────────────────────────────────────────
// The app is pinned to the circle's timezone and locale. Using explicit
// Intl.* calls (rather than bare toLocale*String) keeps format and timezone
// consistent across every page instead of drifting per call site.
const CT_TZ   = 'America/Chicago'
export const APP_TZ = CT_TZ

const DATE_MED = new Intl.DateTimeFormat('en-US', { timeZone: CT_TZ, month: 'short', day: 'numeric' })
const DATE_YMD = new Intl.DateTimeFormat('en-US', { timeZone: CT_TZ, year: 'numeric', month: '2-digit', day: '2-digit' })
const DATE_JOIN = new Intl.DateTimeFormat('en-US', { timeZone: CT_TZ, month: 'long', year: 'numeric' })
const DATE_LONG = new Intl.DateTimeFormat('en-US', { timeZone: CT_TZ, year: 'numeric', month: 'long', day: 'numeric' })
const TIME_HM   = new Intl.DateTimeFormat('en-GB', { timeZone: CT_TZ, hour: '2-digit', minute: '2-digit', hour12: false })

export const fmtDateMed  = (iso) => DATE_MED.format(parseTs(iso))
export const fmtDateYmd  = (iso) => DATE_YMD.format(parseTs(iso))
export const fmtDateJoin = (iso) => DATE_JOIN.format(parseTs(iso))
export const fmtDateLong = (iso) => DATE_LONG.format(parseTs(iso))
export const fmtTimeHM   = (iso) => TIME_HM.format(parseTs(iso))
