// Repeat rules for memos (Apple-Calendar style), shared by the add row, the
// edit row, the task row and RepeatModal. Pure functions only; the dictionary
// `t` and formatter `fmt` come from the caller so this file has no React.

export const REPEAT_KINDS = ['none', 'days', 'weekdays']
export const ISO_WEEKDAYS = [1, 2, 3, 4, 5, 6, 7]
export const MAX_DAYS = 365

export const EMPTY_REPEAT = { repeat_kind: 'none', repeat_interval: 1, repeat_days: [] }

/** ISO weekday (1 = Mon … 7 = Sun) of a YYYY-MM-DD string, or null. */
export function isoWeekday(dateISO) {
  if (!dateISO) return null
  const [y, m, d] = String(dateISO).slice(0, 10).split('-').map(Number)
  if (!y || !m || !d) return null
  const js = new Date(y, m - 1, d).getDay()   // 0 = Sun
  return js === 0 ? 7 : js
}

/** Normalise whatever the server or a form holds into the shape the UI edits. */
export function readRepeat(memo) {
  const kind = REPEAT_KINDS.includes(memo?.repeat_kind) ? memo.repeat_kind : 'none'
  const interval = Math.max(1, parseInt(memo?.repeat_interval, 10) || 1)
  let days = memo?.repeat_days
  if (typeof days === 'string') days = days.split(',').map(s => parseInt(s, 10))
  days = Array.isArray(days) ? [...new Set(days.filter(n => n >= 1 && n <= 7))].sort() : []
  return { repeat_kind: kind, repeat_interval: interval, repeat_days: days }
}

/** The fields to send with POST / PUT. `none` sends only the kind so the
 *  server normalises interval and days. */
export function repeatPayload(form) {
  const r = readRepeat(form)
  if (r.repeat_kind === 'none') return { repeat_kind: 'none' }
  if (r.repeat_kind === 'days') return { repeat_kind: 'days', repeat_interval: r.repeat_interval }
  return { repeat_kind: 'weekdays', repeat_interval: 1, repeat_days: r.repeat_days }
}

/** Keep a weekday rule valid when the due date moves: the new date's weekday
 *  is added to the set so the server never sees REPEAT_DATE_NOT_IN_DAYS. */
export function syncRepeatWithDate(form, dateISO) {
  const r = readRepeat(form)
  if (r.repeat_kind !== 'weekdays') return form
  const wd = isoWeekday(dateISO)
  if (!wd || r.repeat_days.includes(wd)) return form
  return { ...form, repeat_days: [...r.repeat_days, wd].sort() }
}

/** Chip / row summary: "Every day", "Every 3 days", "Weekly: Mon, Wed, Fri". */
export function repeatSummary(t, fmt, memo) {
  const r = readRepeat(memo)
  if (r.repeat_kind === 'none') return t('memo.repeat.none')
  if (r.repeat_kind === 'days') {
    return r.repeat_interval === 1 ? t('memo.repeat.daily') : t('memo.repeat.summaryDays', { n: r.repeat_interval })
  }
  const days = r.repeat_days.map(d => fmt.weekdayShort(d)).join(t('memo.repeat.daySeparator'))
  return t('memo.repeat.summaryWeekdays', { days })
}
