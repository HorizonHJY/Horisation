import React, { useEffect, useMemo, useState } from 'react'
import { useI18n } from '../i18n'

/* Expenses grouped by the day they were spent. The newest day opens by
   default; older days stay folded so a long trip is not one endless list. */

/* A date-only string is noon UTC, not midnight, so the local calendar day is
   the same day everywhere. */
const dayISO = (s) => (/^\d{4}-\d{2}-\d{2}$/.test(s || '') ? `${s}T12:00:00Z` : s)

/* Expenses with no date land in one group; the sentinel is a code, not copy. */
const NO_DATE = '\u0000no-date'

function groupByDate(expenses) {
  const map = new Map()
  for (const e of expenses) {
    const key = e.spentAt || NO_DATE
    if (!map.has(key)) map.set(key, [])
    map.get(key).push(e)
  }
  return [...map.entries()].sort((a, b) => String(b[0]).localeCompare(String(a[0])))
}

export default function ExpenseDateGroups({ expenses, renderRow }) {
  const { t, fmt } = useI18n()
  const groups = useMemo(() => groupByDate(expenses || []), [expenses])
  const [open, setOpen] = useState(() => new Set())

  useEffect(() => {
    // Open the newest date once the list arrives (or changes).
    setOpen(prev => {
      if (!groups.length) return new Set()
      if (prev.size > 0) return prev
      return new Set([groups[0][0]])
    })
  }, [groups])

  function toggle(date) {
    setOpen(prev => {
      const next = new Set(prev)
      if (next.has(date)) next.delete(date)
      else next.add(date)
      return next
    })
  }

  return (
    <div className="exp-date-groups">
      {groups.map(([date, rows]) => {
        const total = rows.reduce((s, e) => s + (parseFloat(e.amount) || 0), 0)
        const isOpen = open.has(date)
        return (
          <div className="exp-date-group" key={date}>
            <button
              type="button"
              className="exp-date-group__head"
              aria-expanded={isOpen}
              onClick={() => toggle(date)}
            >
              <span className="exp-date-group__date">
                {date === NO_DATE ? t('bill.expenses.noDate') : fmt.date(dayISO(date))}
              </span>
              <span className="exp-date-group__meta">
                {t('bill.expenses.dayMeta', {
                  items: t('bill.items', { count: rows.length, n: rows.length }),
                  total: fmt.money(total),
                })}
              </span>
              <i className={`fas fa-chevron-${isOpen ? 'up' : 'down'}`} aria-hidden="true" />
            </button>
            {isOpen && (
              <div className="exp-date-group__body">
                {rows.map(renderRow)}
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}
