import React, { useMemo, useState } from 'react'
import { useI18n } from '../i18n'
import { NO_DATE, groupExpenses } from '../lib/billGroups'

/* Expenses grouped by when they were spent: by day (a trip) or by month (a
   bill that runs for a year). The newest group opens by default; older ones
   stay folded so a long ledger is not one endless list.

   `toggled` holds only what was opened or closed on purpose, { key: isOpen }.
   A page that must keep it across a tab switch, or open a group itself, passes
   `toggled` and `setToggled`; otherwise the component keeps its own. */
export default function ExpenseDateGroups({ expenses, renderRow, by = 'day', ...fold }) {
  const { t, fmt } = useI18n()
  const groups = useMemo(() => groupExpenses(expenses, by), [expenses, by])
  const own = useState({})
  const toggled = fold.toggled ?? own[0]
  const setToggled = fold.setToggled ?? own[1]

  const label = key => key === NO_DATE ? t('bill.expenses.noDate')
    : by === 'month' ? fmt.monthYear(`${key}-01`) : fmt.date(key)

  return (
    <div className="exp-date-groups">
      {groups.map(({ key, items, total }, i) => {
        const isOpen = toggled[key] ?? i === 0
        return (
          <div className="exp-date-group" key={key}>
            <button
              type="button"
              className="exp-date-group__head"
              aria-expanded={isOpen}
              onClick={() => setToggled(prev => ({ ...prev, [key]: !isOpen }))}
            >
              <span className="exp-date-group__date">{label(key)}</span>
              <span className="exp-date-group__meta">
                {t('bill.expenses.dayMeta', {
                  items: t('bill.items', { count: items.length, n: items.length }),
                  total: fmt.money(total),
                })}
              </span>
              <i className={`fas fa-chevron-${isOpen ? 'up' : 'down'}`} aria-hidden="true" />
            </button>
            {isOpen && (
              <div className="exp-date-group__body">
                {items.map(renderRow)}
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}
