// Invite code dates. A code's dates are UTC days ('YYYY-MM-DD') and the last
// day counts through 23:59:59 UTC, the same clock the server checks against,
// so "today" here is the UTC day, not the device's.

export const EXTEND_DAYS = 30

export function utcToday(now = new Date()) {
  return now.toISOString().slice(0, 10)
}

export function addDays(day, n) {
  const d = new Date(`${day}T00:00:00Z`)
  d.setUTCDate(d.getUTCDate() + n)
  return d.toISOString().slice(0, 10)
}

export function codeStatus({ valid_from, valid_to }, today = utcToday()) {
  if (today > valid_to) return 'expired'
  return today < valid_from ? 'upcoming' : 'active'
}

/** The day "+30 days" counts from: the current end, or today once that has
 *  passed (otherwise a long-expired code could still be expired afterwards). */
export function extendBase(validTo, today = utcToday()) {
  return validTo < today ? today : validTo
}

/** What the picked end date means, for the line under the field and the Save
 *  button: 'invalid' | 'beforeStart' | 'same' | 'expired' | 'shorter' | 'ok'.
 *  Only the first three block saving. */
export function endDateState({ valid_from, valid_to }, picked, today = utcToday()) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(picked || '')) return 'invalid'
  if (picked < valid_from) return 'beforeStart'
  if (picked === valid_to) return 'same'
  if (picked < today) return 'expired'
  return picked < valid_to ? 'shorter' : 'ok'
}
