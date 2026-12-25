import React, { useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate, useParams } from 'react-router-dom'
import { useAuth } from '../App'
import { api } from '../api'
import { errText, useI18n } from '../i18n'
import { pageIcon } from '../nav'
import { PageHead } from '../components/PageShell'
import Modal from '../components/Modal'
import { Toast, TypeBadge, mapsUrl } from './TravelPlanner'

/* /travel/shared/:code: somebody's public trip, read-only, open to anyone with
   the link. The server decides what is in it; nothing is hidden here. */

const MAX_DAYS = 30
const NEW_PLAN = 'new'

function Entry({ entry, onAdd }) {
  const { t } = useI18n()
  return (
    <li className="ts-entry">
      <div className="ts-entry__time">
        {entry.time_start || <span className="ts-entry__untimed">{t('travel.noTime')}</span>}
        {entry.time_end && <span className="ts-entry__end"> – {entry.time_end}</span>}
      </div>
      <div className="ts-entry__body">
        <div className="ts-entry__name">{entry.name} <TypeBadge type={entry.type} /></div>
        {entry.address && (
          <a className="tp-card__addr" href={mapsUrl(entry.address)} target="_blank" rel="noopener noreferrer" title={t('travel.openInMaps')}>
            <i className="fas fa-map-marker-alt" aria-hidden="true" /><span>{entry.address}</span>
          </a>
        )}
        {entry.notes && <div className="tp-card__notes">{entry.notes}</div>}
      </div>
      <button type="button" className="btn btn-sm btn-outline-primary tp-ibtn ts-entry__add" onClick={() => onAdd(entry)}
        aria-label={t('travel.shared.addAria', { name: entry.name })}>
        <i className="fas fa-plus me-1" aria-hidden="true" />{t('travel.shared.add')}
      </button>
    </li>
  )
}

/** Which of my trips, and which day. `last` is the previous choice, so adding
 *  several entries in a row does not ask for the trip again. */
function AddEntryDialog({ code, entry, last, onAdded, onClose }) {
  const { t } = useI18n()
  const [plans, setPlans] = useState(null)
  const [planId, setPlanId] = useState('')
  const [day, setDay] = useState(entry.day_number)
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let alive = true
    api.get('/api/travel/my').then(d => {
      if (!alive) return
      if (!d.ok) { setError(errText(d, t)); return }
      setPlans(d.plans)
      setPlanId((d.plans.find(p => p.id === last) || d.plans[0])?.id || NEW_PLAN)
    })
    return () => { alive = false }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const plan = plans?.find(p => p.id === planId)
  const lastDay = plan ? Math.max(plan.num_days, Math.min(plan.num_days + 1, MAX_DAYS)) : 1
  // Same day as in the shared trip when mine is long enough, else my last day.
  const chosen = plan ? (day <= lastDay ? day : plan.num_days) : 1

  async function submit(e) {
    e.preventDefault()
    setBusy(true)
    setError('')
    let target = plan
    if (!target) {
      const made = await api.post('/api/travel/plans', { name: name.trim() })
      if (!made.ok) { setBusy(false); setError(errText(made, t)); return }
      // From here on it is an existing trip, so a retry does not make another.
      target = made.plan
      setPlans(ps => [target, ...ps])
      setPlanId(target.id)
    }
    const d = await api.post(`/api/travel/shared/${code}/entries/${entry.id}/copy`, { plan_id: target.id, day_number: chosen })
    setBusy(false)
    if (d.ok) onAdded(target, chosen)
    else setError(errText(d, t))
  }

  return (
    <Modal onClose={onClose} title={t('travel.shared.addTitle')} className="tp-modal">
      {({ titleId }) => (
        <form onSubmit={submit} className="tp-modal__form">
          <div className="modal-header">
            <h5 className="modal-title fw-bold" id={titleId}>{t('travel.shared.addTitle')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body">
            <p className="fw-semibold">{entry.name}</p>
            {error && <div className="alert alert-danger py-2 small" role="alert">{error}</div>}
            {!plans ? !error && <p className="text-muted small">{t('common.loading')}</p> : (
              <>
                <label className="form-label fw-medium small" htmlFor="ts-plan">{t('travel.shared.whichPlan')}</label>
                <select id="ts-plan" className="form-select mb-3" value={planId} onChange={e => setPlanId(e.target.value)}>
                  {plans.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
                  <option value={NEW_PLAN}>{t('travel.shared.newPlan')}</option>
                </select>
                {plan ? (
                  <>
                    <label className="form-label fw-medium small" htmlFor="ts-day">{t('travel.shared.whichDay')}</label>
                    <select id="ts-day" className="form-select" value={chosen} onChange={e => setDay(Number(e.target.value))}>
                      {Array.from({ length: lastDay }, (_, i) => i + 1).map(n => (
                        <option key={n} value={n}>{t(n > plan.num_days ? 'travel.shared.newDay' : 'travel.dayN', { n })}</option>
                      ))}
                    </select>
                  </>
                ) : (
                  <>
                    <label className="form-label fw-medium small" htmlFor="ts-name">{t('travel.planName')}</label>
                    <input id="ts-name" className="form-control" value={name} onChange={e => setName(e.target.value)}
                      placeholder={t('travel.home.namePlaceholder')} />
                  </>
                )}
              </>
            )}
          </div>
          <div className="modal-footer tp-modal__footer">
            <button type="button" className="btn btn-outline-secondary" onClick={onClose}>{t('common.cancel')}</button>
            <button type="submit" className="btn btn-primary" disabled={busy || !plans || (!plan && !name.trim())}>
              {busy && <span className="spinner-border spinner-border-sm me-1" />}
              {t('travel.entry.add')}
            </button>
          </div>
        </form>
      )}
    </Modal>
  )
}

export default function SharedTrip() {
  const { t } = useI18n()
  const { code } = useParams()
  const { user } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const [plan, setPlan] = useState(null)
  const [failed, setFailed] = useState(null)
  const [busy, setBusy] = useState(false)
  const [adding, setAdding] = useState(null)
  const [lastPlan, setLastPlan] = useState('')
  const [toast, setToast] = useState(null)
  const toastTimer = useRef(null)

  useEffect(() => {
    let alive = true
    setPlan(null)
    setFailed(null)
    api.get(`/api/travel/shared/${encodeURIComponent(code)}`).then(d => {
      if (!alive) return
      if (d.ok) setPlan(d.plan)
      else setFailed(d)
    })
    return () => { alive = false }
  }, [code])

  function showToast(msg, type = 'success') {
    clearTimeout(toastTimer.current)
    setToast({ msg, type })
    toastTimer.current = setTimeout(() => setToast(null), 2600)
  }

  // Reading is open; copying needs an account. The link survives the sign-in.
  function signedIn() {
    if (user) return true
    navigate(`/login?next=${encodeURIComponent(location.pathname)}`)
    return false
  }

  async function copyAll() {
    if (!signedIn()) return
    setBusy(true)
    const d = await api.post(`/api/travel/shared/${encodeURIComponent(code)}/copy`)
    setBusy(false)
    if (d.ok) navigate(`/travel?join=${d.plan.id}`, { state: { copied: true } })
    else showToast(errText(d, t), 'danger')
  }

  if (failed) {
    return (
      <div className="page-shell">
        <PageHead title={t('travel.shared.goneTitle')} icon={pageIcon('/travel')}
          sub={failed.status === 404 ? t('travel.shared.goneBody') : errText(failed, t)} />
      </div>
    )
  }
  if (!plan) return <div className="page-shell"><p className="text-muted">{t('common.loading')}</p></div>

  const days = Array.from({ length: plan.num_days }, (_, i) => i + 1)
  const count = plan.entries.length
  return (
    <>
    <div className="page-shell page-shell--narrow ts-page" style={{ '--page-body-max': '960px' }}>
      <Toast toast={toast} />
      <PageHead title={plan.name} icon={pageIcon('/travel')}
        sub={[plan.shared_by && t('travel.shared.by', { name: plan.shared_by }), t('travel.days', { count: plan.num_days, n: plan.num_days }), t('travel.ctx.entries', { count, n: count }), t('travel.shared.readOnly')].filter(Boolean).join(' · ')}
        actions={
          <button type="button" className="btn btn-primary tp-ibtn" onClick={copyAll} disabled={busy}>
            {busy ? <span className="spinner-border spinner-border-sm me-1" /> : <i className="fas fa-copy me-2" aria-hidden="true" />}
            {t(user ? 'travel.shared.copyAll' : 'travel.shared.signInToCopy')}
          </button>
        } />
      {days.length > 1 && (
        <nav className="tp-days ts-days" aria-label={t('travel.shared.jump')}>
          {days.map(n => (
            <button key={n} type="button" className="btn btn-sm btn-outline-secondary tp-day tp-ibtn"
              onClick={() => document.getElementById(`day-${n}`)?.scrollIntoView()}>
              {t('travel.dayN', { n })}
            </button>
          ))}
        </nav>
      )}
      {days.map(n => {
        const entries = plan.entries.filter(e => e.day_number === n)
        return (
          <section key={n} id={`day-${n}`} className="ts-day" aria-labelledby={`day-${n}-title`}>
            <h2 id={`day-${n}-title`} className="ts-day__title">{t('travel.dayN', { n })}</h2>
            {entries.length === 0
              ? <p className="ts-day__empty">{t('travel.journal.dayEmpty')}</p>
              : <ol className="ts-day__list">{entries.map(e => <Entry key={e.id} entry={e} onAdd={x => { if (signedIn()) { setToast(null); setAdding(x) } }} />)}</ol>}
          </section>
        )
      })}
    </div>
      {/* Outside the shell: its body width would narrow the backdrop too. */}
      {adding && (
        <AddEntryDialog code={encodeURIComponent(code)} entry={adding} last={lastPlan}
          onClose={() => setAdding(null)}
          onAdded={(target, day) => {
            setLastPlan(target.id)
            setAdding(null)
            showToast(t('travel.shared.added', { plan: target.name, n: day }))
          }} />
      )}
    </>
  )
}
