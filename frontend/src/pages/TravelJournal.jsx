import React, { useEffect, useMemo, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { api } from '../api'
import { TYPE_MAP } from './TravelPlanner'
import ExpensePie from '../components/ExpensePie'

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
      else setError(d.error || '行程加载失败')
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
    for (const e of rows) {
      const key = e.spentAt || '未填日期'
      if (!map.has(key)) map.set(key, [])
      map.get(key).push(e)
    }
    return [...map.entries()]
  }, [bill])

  const spentTotal = useMemo(
    () => ((bill && bill.expenses) || []).reduce((s, e) => s + (parseFloat(e.amount) || 0), 0),
    [bill])

  if (error) return <div className="journal-error">{error}</div>
  if (!plan) return <div className="journal-error">加载中…</div>

  const people = (plan.members || []).map(m => m.display_name).filter(Boolean)

  return (
    <div className="journal">
      <div className="journal-toolbar">
        <button type="button" className="btn btn-outline-secondary btn-sm" onClick={() => navigate(-1)}>
          <i className="fas fa-arrow-left me-1" />返回行程
        </button>
        <button type="button" className="btn btn-primary btn-sm" onClick={() => window.print()}>
          <i className="fas fa-file-pdf me-1" />打印 / 存为 PDF
        </button>
      </div>

      {/* Cover */}
      <section className="journal-page journal-cover">
        <div className="journal-cover__kicker">TRAVEL JOURNAL</div>
        <h1 className="journal-cover__title">{plan.name}</h1>
        <div className="journal-cover__rule" />
        <div className="journal-cover__meta">
          {plan.num_days} 天{people.length ? ` · ${people.join(' · ')}` : ''}
        </div>
        <div className="journal-cover__foot">Arch Bay · 圣路易斯</div>
      </section>

      {/* Days and expenses share one continuous sheet. A day block may break
          across pages; a single entry may not. */}
      <section className="journal-page journal-body">
        {days.map(({ day, entries }) => (
          <div className="journal-day-block" key={day}>
            <header className="journal-day">
              <span className="journal-day__num">Day {day}</span>
              <span className="journal-day__count">{entries.length} 项</span>
            </header>

            {entries.length === 0 ? (
              <div className="journal-empty">这天还没有安排。</div>
            ) : (
              <div className="journal-timeline">
                {entries.map(e => {
                  const t = TYPE_MAP[e.type] || TYPE_MAP.other
                  return (
                    <div className="journal-entry" key={e.id}>
                      <div className="journal-entry__time">{timeLabel(e)}</div>
                      <div className="journal-entry__rail"><span className="journal-entry__dot" /></div>
                      <div className="journal-entry__body">
                        <div className="journal-entry__name">
                          <i className={`fas ${t.icon} journal-entry__icon`} aria-hidden="true" />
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
              <span className="journal-day__num">费用</span>
              <span className="journal-day__count">{(bill.expenses || []).length} 笔 · ${spentTotal.toFixed(2)}</span>
            </header>
            <div className="journal-expenses__pies exp-pies">
              <ExpensePie expenses={bill.expenses || []} by="category" title="按类别" />
              <ExpensePie expenses={bill.expenses || []} by="paidBy" title="按付款人" />
            </div>
            {expenseGroups.map(([date, rows]) => {
              const subtotal = rows.reduce((s, e) => s + (parseFloat(e.amount) || 0), 0)
              return (
                <div className="journal-expense-group" key={date}>
                  <div className="journal-expense-date">
                    <span>{date}</span>
                    <span>${subtotal.toFixed(2)}</span>
                  </div>
                  {rows.map(e => (
                    <div className="journal-expense" key={e.id}>
                      <span className="journal-expense__desc">{e.desc}</span>
                      <span className="journal-expense__cat">{e.category || '其他'}</span>
                      <span className="journal-expense__payer">{e.paidBy}</span>
                      <strong className="journal-expense__amt">${(parseFloat(e.amount) || 0).toFixed(2)}</strong>
                    </div>
                  ))}
                </div>
              )
            })}
          </section>
        )}

        <footer className="journal-note">今日一句</footer>
      </section>
    </div>
  )
}
