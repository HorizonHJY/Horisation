// What the memo page shows where. Pure: the page loads every memo once and
// each view, count and section is worked out here from the user's own calendar
// date (YYYY-MM-DD).
import { parseTs } from '../i18n/fmt.js'
import { isoWeekday } from './memoRepeat.js'

export const GROUP_ORDER = ['overdue', 'today', 'tomorrow', 'week', 'later', 'nodate']
export const TYPES = ['general', 'study', 'fitness', 'work', 'errand', 'grocery', 'bill', 'health', 'social', 'idea', 'reminder']

export function localISO(d = new Date()) {
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

export function addDays(iso, n) {
  const [y, m, d] = iso.split('-').map(Number)
  const dt = new Date(y, m - 1, d + n)
  return localISO(dt)
}

/** Which section a due date (YYYY-MM-DD or null) belongs to, relative to today. */
export function dueGroup(dueDate, todayISO) {
  if (!dueDate) return 'nodate'
  const day = String(dueDate).slice(0, 10)
  if (day < todayISO) return 'overdue'
  if (day === todayISO) return 'today'
  if (day === addDays(todayISO, 1)) return 'tomorrow'
  if (day <= addDays(todayISO, 7)) return 'week'
  return 'later'
}

/** [{ key, items }] in GROUP_ORDER, keeping the server's order inside each section. */
export function groupByDue(memos, todayISO = localISO()) {
  const buckets = new Map(GROUP_ORDER.map(k => [k, []]))
  for (const m of memos || []) buckets.get(dueGroup(m.due_date, todayISO)).push(m)
  return GROUP_ORDER.filter(k => buckets.get(k).length > 0).map(k => ({ key: k, items: buckets.get(k) }))
}

const DATED = {
  today: ['overdue', 'today'],
  tomorrow: ['tomorrow'],
  week: ['overdue', 'today', 'tomorrow', 'week'],
}

/** Does a memo belong to a view: today | tomorrow | week | all | shopping, or
 *  a project id? `all` is every task, so it leaves out what is to be bought. */
export function inView(view, memo, todayISO) {
  if (DATED[view]) return DATED[view].includes(dueGroup(memo.due_date, todayISO))
  if (view === 'all') return memo.type !== 'grocery'
  if (view === 'shopping') return memo.type === 'grocery'
  return memo.list_id === view
}

/** A view's open rows (server order) and its finished ones, newest first. A
 *  dated view keeps to its own days and to what was finished today, not the
 *  whole history. */
export function viewRows(view, memos, todayISO) {
  const mine = (memos || []).filter(m => inView(view, m, todayISO))
  return {
    open: mine.filter(m => m.status !== 'completed'),
    done: mine.filter(m => m.status === 'completed' && (!DATED[view] || m.due_date >= todayISO || (m.completed_at && localISO(parseTs(m.completed_at)) === todayISO)))
      .sort((a, b) => String(b.completed_at).localeCompare(String(a.completed_at))),
  }
}

/** The label of a memo's type, or '' for the plain one and for shopping. Types
 *  are no longer picked; the ones older memos have are shown as a tag. */
export const typeTag = (t, memo) =>
  (TYPES.includes(memo.type) && !['general', 'grocery'].includes(memo.type) ? t(`memo.types.${memo.type}`) : '')

export const tagsOf = (t, memo) => [...new Set([typeTag(t, memo), ...(memo.tags || [])].filter(Boolean))]

/** What to store for the tags in the editor: the type stays as long as its tag
 *  does, and is not written a second time among the tags. */
export function tagFields(t, memo, tags) {
  const label = typeTag(t, memo)
  return { type: label && !tags.includes(label) ? 'general' : memo.type, tags: tags.filter(x => x !== label) }
}

/** The dates one tap away: today, tomorrow, Saturday, next Monday. */
export function quickDates(todayISO) {
  const wd = isoWeekday(todayISO)
  return [
    ['today', todayISO],
    ['tomorrow', addDays(todayISO, 1)],
    [wd === 6 ? 'nextSaturday' : 'saturday', addDays(todayISO, (6 - wd + 7) % 7 || 7)],
    ['nextMonday', addDays(todayISO, 8 - wd)],
  ].filter(([, date], i, all) => all.findIndex(x => x[1] === date) === i)
}

/** The form with a repeat rule just chosen. A repeat needs a date to count
 *  from: today, when there is none. Weekdays that leave the date out move it
 *  on to the first of them. */
export function applyRepeat(form, rule, todayISO) {
  let due = form.due_date || (rule.repeat_kind === 'none' ? '' : todayISO)
  if (rule.repeat_kind === 'weekdays') while (!rule.repeat_days.includes(isoWeekday(due))) due = addDays(due, 1)
  return { ...form, ...rule, due_date: due }
}

/** "Today", "Tomorrow", "Fri", "Jan 15"; with the year when it is far away. */
export function dateLabel(t, fmt, iso, todayISO) {
  const day = String(iso).slice(0, 10)
  for (const [n, key] of [[0, 'today'], [1, 'tomorrow'], [-1, 'yesterday']]) if (day === addDays(todayISO, n)) return t(`memo.date.${key}`)
  if (day > todayISO && day < addDays(todayISO, 7)) return fmt.weekdayShort(isoWeekday(day))
  return day > addDays(todayISO, 300) || day < addDays(todayISO, -300) ? fmt.date(day) : fmt.monthDay(day)
}
