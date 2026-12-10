import React, { useEffect, useMemo, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { api } from '../api'
import { TYPE_MAP } from './TravelPlanner'
import ExpensePie from '../components/ExpensePie'
import { categoryLabelKey } from '../lib/expenseCategories'
import { useI18n } from '../i18n/index.jsx'

/* A printable travel journal: a cover, then one continuous flow of days and
   the trip's expenses. Days no longer start a new page each — a short day
   should not cost a blank A4 sheet. Text only; the browser's "Save as PDF"
   produces the file. */

function entryOrder(a, b) {
  if (a.time_start && b.time_start) return a.time_start.localeCompare(b.time_start)
  if (a.time_start) return -1
  if (b.time_start) return 1
  return (a.display_order || 0) - (b.display_order || 0)
}

function timeLabel(e) {
  if (!e.time_start) return ''
  return e.time_end ? `${e.time_start}–${e.time_end}` : e.time_start
}

export default function TravelJournal() {
  const { t, fmt } = useI18n()
  const { planId } = useParams()
  const navigate = useNavigate()
  const [plan, setPlan] = useState(null)
  const [bill, setBill] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let alive = true
    api.get(`/api/travel/plans/${planId}`).then(d => {
      if (!alive) return
      if (d.ok) setPlan(d.plan)
      else setError(d.error || t('travel.journal.loadFailed'))
    })
    api.get(`/api/travel/plans/${planId}/bill`).then(d => {
      if (alive && d.ok) setBill(d.bill)
    })
    return () => { alive = false }
  }, [planId])

  const days = useMemo(() => {
    if (!plan) return []
    return Array.from({ length: plan.num_days }, (_, i) => {
      const day = i + 1
      return { day, entries: plan.entries.filter(e => e.day_number === day).sort(entryOrder) }
    })
  }, [plan])

  const expenseGroups = useMemo(() => {
    const rows = [...((bill && bill.expenses) || [])]
    rows.sort((a, b) => String(a.spentAt || '').localeCompare(String(b.spentAt || '')))
    const map = new Map()
    // Key on the raw date; the empty key renders as "no date" at display time
    // so the group label follows the language.
    for (const e of rows) {
      const key = e.spentAt || ''
      if (!map.has(key)) map.set(key, [])
      map.get(key).push(e)
    }
    return [...map.entries()]
  }, [bill])

  const spentTotal = useMemo(
    () => ((bill && bill.expenses) || []).reduce((s, e) => s + (parseFloat(e.amount) || 0), 0),
    [bill])

  if (error) return <div className="journal-error">{error}</div>
  if (!plan) return <div className="journal-error">{t('common.loading')}</div>

  const people = (plan.members || []).map(m => m.display_name).filter(Boolean)

  return (
    <div className="journal">
      <div className="journal-toolbar">
        <button type="button" className="btn btn-outline-secondary btn-sm" onClick={() => navigate(-1)}>
          <i className="fas fa-arrow-left me-1" />{t('travel.journal.back')}
        </button>
        <button type="button" className="btn btn-primary btn-sm" onClick={() => window.print()}>
          <i className="fas fa-file-pdf me-1" />{t('travel.journal.print')}
        </button>
      </div>

      {/* Cover */}
      <section className="journal-page journal-cover">
        <div className="journal-cover__kicker">{t('travel.journal.kicker')}</div>
        <h1 className="journal-cover__title">{plan.name}</h1>
        <div className="journal-cover__rule" />
        <div className="journal-cover__meta">
          {t('travel.days', { count: plan.num_days, n: plan.num_days })}{people.length ? ` · ${people.join(' · ')}` : ''}
        </div>
        <div className="journal-cover__foot">{t('travel.journal.foot')}</div>
      </section>

      {/* Days and expenses share one continuous sheet. A day block may break
          across pages; a single entry may not. */}
      <section className="journal-page journal-body">
        {days.map(({ day, entries }) => (
          <div className="journal-day-block" key={day}>
            <header className="journal-day">
              <span className="journal-day__num">{t('travel.dayN', { n: day })}</span>
              <span className="journal-day__count">{t('travel.journal.items', { count: entries.length, n: entries.length })}</span>
            </header>

            {entries.length === 0 ? (
              <div className="journal-empty">{t('travel.journal.dayEmpty')}</div>
            ) : (
              <div className="journal-timeline">
                {entries.map(e => {
                  const ty = TYPE_MAP[e.type] || TYPE_MAP.other
                  return (
                    <div className="journal-entry" key={e.id}>
                      <div className="journal-entry__time">{timeLabel(e)}</div>
                      <div className="journal-entry__rail"><span className="journal-entry__dot" /></div>
                      <div className="journal-entry__body">
                        <div className="journal-entry__name">
                          <i className={`fas ${ty.icon} journal-entry__icon`} aria-hidden="true" />
                          {e.name}
                        </div>
                        {e.address && <div className="journal-entry__addr">{e.address}</div>}
                        {e.notes && <div className="journal-entry__notes">{e.notes}</div>}
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        ))}

        {expenseGroups.length > 0 && (
          <section className="journal-expenses">
            <header className="journal-day">
              <span className="journal-day__num">{t('travel.tab.expenses')}</span>
              <span className="journal-day__count">{t('travel.journal.expMeta', { count: (bill.expenses || []).length, n: (bill.expenses || []).length, total: fmt.money(spentTotal) })}</span>
            </header>
            <div className="journal-expenses__pies exp-pies">
              <ExpensePie expenses={bill.expenses || []} by="category" title={t('travel.exp.byCategory')} />
              <ExpensePie expenses={bill.expenses || []} by="paidBy" title={t('travel.exp.byPayer')} />
            </div>
            {expenseGroups.map(([date, rows]) => {
              const subtotal = rows.reduce((s, e) => s + (parseFloat(e.amount) || 0), 0)
              return (
                <div className="journal-expense-group" key={date}>
                  <div className="journal-expense-date">
                    <span>{date ? fmt.date(date) : t('travel.journal.noDate')}</span>
                    <span>{fmt.money(subtotal)}</span>
                  </div>
                  {rows.map(e => (
                    <div className="journal-expense" key={e.id}>
                      <span className="journal-expense__desc">{e.desc}</span>
                      <span className="journal-expense__cat">{t(categoryLabelKey(e.category))}</span>
                      <span className="journal-expense__payer">{e.paidBy}</span>
                      <strong className="journal-expense__amt">{fmt.money(parseFloat(e.amount) || 0)}</strong>
                    </div>
                  ))}
                </div>
              )
            })}
          </section>
        )}

        <footer className="journal-note">{t('travel.journal.note')}</footer>
      </section>
    </div>
  )
}
