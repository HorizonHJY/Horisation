// Time filter and date grouping for a bill's expense list. Pure: takes the
// expenses and today's local date (YYYY-MM-DD). It only decides what the list
// shows; balances and settlement never read from here.
import { localISO } from './memoGroups.js'
import { roundCents } from './roundCents.js'

export const RANGES = ['1m', '3m', '1y', 'all']
const RANGE_MONTHS = { '1m': 1, '3m': 3, '1y': 12 }

/* Expenses with no usable date share one group; a code, not copy. */
export const NO_DATE = 'no-date'

/** The day an expense was spent as YYYY-MM-DD, or null when missing or not a real date. */
export function expenseDay(expense) {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(expense?.spentAt || '')
  if (!m) return null
  const day = m[0]
  return localISO(new Date(+m[1], +m[2] - 1, +m[3])) === day ? day : null
}

/** First day a range includes (null = no limit). Counts back whole calendar
 *  months; a day the target month lacks becomes its last day (Mar 31 → Feb 28). */
export function rangeStart(range, todayISO = localISO()) {
  const back = RANGE_MONTHS[range]
  if (!back) return null
  const [y, m, d] = todayISO.split('-').map(Number)
  const lastDay = new Date(y, m - back, 0).getDate()
  return localISO(new Date(y, m - 1 - back, Math.min(d, lastDay)))
}

/** Future-dated entries (a prepaid ticket) stay in every range; undated ones only in 'all'. */
export function inRange(expense, range, todayISO) {
  const start = rangeStart(range, todayISO)
  if (!start) return true
  const day = expenseDay(expense)
  return day !== null && day >= start
}

/** The group an expense falls into: YYYY-MM-DD, YYYY-MM or NO_DATE. */
export function groupKey(expense, by = 'day') {
  const day = expenseDay(expense)
  return day === null ? NO_DATE : by === 'month' ? day.slice(0, 7) : day
}

/** [{ key, items, total }], newest first, undated last. `by` is 'day' (key
 *  YYYY-MM-DD, the server's order inside) or 'month' (key YYYY-MM, newest day first inside). */
export function groupExpenses(expenses, by = 'day') {
  const map = new Map()
  for (const e of expenses || []) {
    const key = groupKey(e, by)
    if (!map.has(key)) map.set(key, [])
    map.get(key).push(e)
  }
  return [...map.entries()]
    .sort(([a], [b]) => (a === NO_DATE) - (b === NO_DATE) || b.localeCompare(a))
    .map(([key, items]) => ({
      key,
      items: by === 'month' && key !== NO_DATE
        ? items.sort((a, b) => expenseDay(b).localeCompare(expenseDay(a)))
        : items,
      total: roundCents(items.reduce((s, e) => s + (parseFloat(e.amount) || 0), 0)),
    }))
}
