// Date sectioning for the memo list. Pure: takes the memos the view returned
// and today's local calendar date (YYYY-MM-DD), returns ordered sections with
// empty ones dropped. The today / tomorrow / completed views are not
// sectioned (every row would land in one bucket), so the page only calls
// this for inbox / planned / week / project views.

export const GROUP_ORDER = ['overdue', 'today', 'tomorrow', 'week', 'later', 'nodate']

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

/** Views whose rows should be sectioned by date. A project (list) view is
 *  sectioned too; it is passed as the string 'list'. */
export function isSectionedView(view) {
  return view === 'inbox' || view === 'planned' || view === 'week' || view === 'list'
}
