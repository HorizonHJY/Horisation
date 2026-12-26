import React, { useEffect, useRef, useState } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import { useAuth } from '../App'
import { api } from '../api'
import { errText, useI18n, usePageTitle } from '../i18n'
import { pageIcon } from '../nav'
import FramedPhoto from '../components/FramedPhoto'
import Modal from '../components/Modal'
import { PageHead } from '../components/PageShell'
import { placeLabel } from '../lib/countries'
import { mapsUrl } from '../lib/maps'
import { COVER_ASPECT, COVER_MAX_CROPPED } from '../lib/photoFit'
import { Toast, TypeBadge } from './TravelPlanner'

const MAX_DAYS = 30
const NEW_PLAN = 'new'

function Entry({ entry, onAdd }) {
  const { t } = useI18n()
  return (
    <li className="tg-entry">
      <div className="tg-entry__time">
        {entry.time_start || <span className="tg-entry__untimed">{t('travel.noTime')}</span>}
        {entry.time_end && <span className="tg-entry__end"> – {entry.time_end}</span>}
      </div>
      <div className="tg-entry__body">
        <div className="tg-entry__name">{entry.name} <TypeBadge type={entry.type} /></div>
        {entry.address && (
          <a className="tp-card__addr" href={mapsUrl(entry.address)} target="_blank" rel="noopener noreferrer" title={t('travel.openInMaps')}>
            <i className="fas fa-map-marker-alt" aria-hidden="true" /><span>{entry.address}</span>
          </a>
        )}
        {entry.notes && <div className="tp-card__notes">{entry.notes}</div>}
      </div>
      <button type="button" className="btn btn-sm btn-outline-primary tp-ibtn tg-entry__add" onClick={onAdd}
        aria-label={t('travel.guides.addAria', { name: entry.name })}>
        <i className="fas fa-plus me-1" aria-hidden="true" />{t('travel.guides.add')}
      </button>
    </li>
  )
}

/** Where a copy goes. `what` is {} (the whole guide), {day} or {entry}. Days
 *  always become new days after the last one; one entry goes on a day that is
 *  there. `last` is the previous choice, so copying several in a row does not
 *  ask for the trip again. */
function CopyDialog({ guide, what, last, onDone, onClose }) {
  const { t } = useI18n()
  const [plans, setPlans] = useState(null)
  const [planId, setPlanId] = useState('')
  const [day, setDay] = useState(1)
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const whole = !what.day && !what.entry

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
  const adds = what.entry ? 0 : whole ? guide.num_days : 1
  const full = plan && adds > 0 && plan.num_days + adds > MAX_DAYS
  const chosen = plan ? Math.min(day, plan.num_days) : 1

  async function submit(e) {
    e.preventDefault()
    if (busy) return
    setBusy(true)
    setError('')
    const d = await api.post(`/api/travel/guides/${guide.id}/copy`, {
      ...(plan ? { plan_id: plan.id } : { name: name.trim() }),
      ...(what.entry ? { entry_id: what.entry.id, ...(plan && { to_day: chosen }) } : {}),
      ...(what.day ? { day: what.day } : {}),
    })
    setBusy(false)
    if (d.ok) onDone(d.plan)
    else setError(errText(d, t))
  }

  const title = t(whole ? 'travel.guides.merge' : what.day ? 'travel.guides.copyDay' : 'travel.guides.add')
  return (
    <Modal onClose={onClose} title={title} className="tp-modal">
      {({ titleId }) => (
        <form onSubmit={submit} className="tp-modal__form">
          <div className="modal-header">
            <h5 className="modal-title fw-bold" id={titleId}>{title}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body">
            <p className="fw-semibold tg-wrap">
              {what.entry ? what.entry.name : what.day ? `${guide.title} · ${t('travel.dayN', { n: what.day })}` : guide.title}
            </p>
            {error && <div className="alert alert-danger py-2 small" role="alert">{error}</div>}
            {!plans ? !error && <p className="text-muted small">{t('common.loading')}</p> : (
              <>
                <label className="form-label fw-medium small" htmlFor="tg-plan">{t('travel.guides.whichPlan')}</label>
                <select id="tg-plan" className="form-select mb-3" value={planId} onChange={e => setPlanId(e.target.value)}>
                  {plans.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
                  <option value={NEW_PLAN}>{t('travel.guides.newPlan')}</option>
                </select>
                {!plan ? (
                  <>
                    <label className="form-label fw-medium small" htmlFor="tg-name">{t('travel.planName')}</label>
                    <input id="tg-name" className="form-control" value={name} onChange={e => setName(e.target.value)} placeholder={guide.title} />
                  </>
                ) : what.entry ? (
                  <>
                    <label className="form-label fw-medium small" htmlFor="tg-day">{t('travel.guides.whichDay')}</label>
                    <select id="tg-day" className="form-select" value={chosen} onChange={e => setDay(Number(e.target.value))}>
                      {Array.from({ length: plan.num_days }, (_, i) => i + 1).map(n => (
                        <option key={n} value={n}>{t('travel.dayN', { n })}</option>
                      ))}
                    </select>
                  </>
                ) : (
                  <p className={`small mb-0 ${full ? 'text-danger' : 'text-muted'}`} role="status">
                    {full ? t('errors.PLAN_FULL', { max: MAX_DAYS })
                      : t(adds === 1 ? 'travel.guides.appendDay' : 'travel.guides.appendDays',
                          { n: plan.num_days + 1, from: plan.num_days + 1, to: plan.num_days + adds })}
                  </p>
                )}
              </>
            )}
          </div>
          <div className="modal-footer tp-modal__footer">
            <button type="button" className="btn btn-outline-secondary" onClick={onClose}>{t('common.cancel')}</button>
            <button type="submit" className="btn btn-primary" disabled={busy || !plans || full}>
              {busy && <span className="spinner-border spinner-border-sm me-1" />}
              {t('travel.entry.add')}
            </button>
          </div>
        </form>
      )}
    </Modal>
  )
}

/* /travel/guides/:guideId: one published trip, day by day, read-only. The
   server decides what is in it; nothing is hidden here. */
export default function TravelGuide() {
  const { t, fmt, lang } = useI18n()
  const { guideId } = useParams()
  const { user } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const [guide, setGuide] = useState(null)
  const [failed, setFailed] = useState(null)
  const [busy, setBusy] = useState(false)
  const [copying, setCopying] = useState(null)
  const [lastPlan, setLastPlan] = useState('')
  const [toast, setToast] = useState(null)
  const toastTimer = useRef(null)
  const path = `/api/travel/guides/${encodeURIComponent(guideId)}`
  usePageTitle('travel.guides.tab', guide?.title)   // the server writes the same one (public_pages.py)

  useEffect(() => {
    let alive = true
    setGuide(null)
    setFailed(null)
    api.get(path).then(d => { if (alive) { if (d.ok) setGuide(d.guide); else setFailed(d) } })
    return () => { alive = false }
  }, [path])

  function showToast(msg, type = 'success') {
    clearTimeout(toastTimer.current)
    setToast({ msg, type })
    toastTimer.current = setTimeout(() => setToast(null), 2600)
  }

  // Reading is open; copying needs an account. The page survives the sign-in.
  function signedIn() {
    if (user) return true
    navigate(`/login?next=${encodeURIComponent(location.pathname)}`)
    return false
  }
  const open = what => { if (signedIn()) { setToast(null); setCopying(what) } }

  async function copyAll() {
    if (!signedIn()) return
    setBusy(true)
    const d = await api.post(`${path}/copy`, {})
    setBusy(false)
    if (d.ok) navigate(`/travel?join=${d.plan.id}`, { state: { copied: true } })
    else showToast(errText(d, t), 'danger')
  }

  async function takeDown(taken_down) {
    const d = await api.put(`${path}/taken-down`, { taken_down })
    if (d.ok) setGuide(g => ({ ...g, taken_down }))
    else showToast(errText(d, t), 'danger')
  }

  const back = (
    <Link className="btn btn-sm btn-outline-secondary tp-ibtn tg-back" to="/travel/guides">
      <i className="fas fa-arrow-left me-1" aria-hidden="true" />{t('travel.guides.tab')}
    </Link>
  )
  if (failed) {
    return (
      <div className="page-shell">
        {back}
        <PageHead title={t('travel.guides.goneTitle')} icon={pageIcon('/travel')}
          sub={failed.status === 404 ? t('travel.guides.goneBody') : errText(failed, t)} />
      </div>
    )
  }
  if (!guide) return <div className="page-shell"><p className="text-muted">{t('common.loading')}</p></div>

  const days = Array.from({ length: guide.num_days }, (_, i) => i + 1)
  return (
    <>
      <div className="page-shell page-shell--narrow tg-page" style={{ '--page-body-max': '960px' }}>
        <Toast toast={toast} />
        {back}
        <PageHead title={guide.title} icon={pageIcon('/travel')}
          sub={[placeLabel(guide.country, guide.city, lang, t), t('travel.days', { count: guide.num_days, n: guide.num_days }),
            guide.shared_by && t('travel.guides.by', { name: guide.shared_by }), fmt.date(guide.updated_at)].filter(Boolean).join(' · ')}
          actions={!user ? (
            <button type="button" className="btn btn-primary tp-ibtn" onClick={signedIn}>{t('travel.guides.signInToCopy')}</button>
          ) : (
            <div className="tg-actions">
              <button type="button" className="btn btn-outline-primary tp-ibtn" onClick={() => open({})}>{t('travel.guides.merge')}</button>
              <button type="button" className="btn btn-primary tp-ibtn" onClick={copyAll} disabled={busy}>
                {busy && <span className="spinner-border spinner-border-sm me-1" />}{t('travel.guides.copyAll')}
              </button>
            </div>
          )} />
        {guide.taken_down !== undefined && (
          <p className="tg-admin">
            {guide.taken_down && <strong>{t('travel.guides.takenDown')}</strong>}
            <button type="button" className={`btn btn-sm tp-ibtn ${guide.taken_down ? 'btn-outline-secondary' : 'btn-outline-danger'}`}
              onClick={() => takeDown(!guide.taken_down)}>
              {t(guide.taken_down ? 'travel.guides.restore' : 'travel.guides.takeDown')}
            </button>
          </p>
        )}
        {(guide.cover_url || guide.intro) && (
          <div className="tg-lead">
            {guide.cover_url && (
              <div className="tg-cover"><FramedPhoto src={guide.cover_url} alt="" frame={COVER_ASPECT} maxCropped={COVER_MAX_CROPPED} /></div>
            )}
            {guide.intro && <p className="tg-intro">{guide.intro}</p>}
          </div>
        )}
        {days.length > 1 && (
          <nav className="tp-days tg-days" aria-label={t('travel.guides.jump')}>
            {days.map(n => (
              <button key={n} type="button" className="btn btn-sm btn-outline-secondary tp-day tp-ibtn"
                onClick={() => document.getElementById(`day-${n}`)?.scrollIntoView()}>
                {t('travel.dayN', { n })}
              </button>
            ))}
          </nav>
        )}
        {days.map(n => {
          const entries = guide.entries.filter(e => e.day_number === n)
          return (
            <section key={n} id={`day-${n}`} className="tg-day" aria-labelledby={`day-${n}-title`}>
              <div className="tg-day__head">
                <h2 id={`day-${n}-title`} className="tg-day__title">{t('travel.dayN', { n })}</h2>
                {entries.length > 0 && (
                  <button type="button" className="btn btn-sm btn-outline-primary tp-ibtn" onClick={() => open({ day: n })}
                    aria-describedby={`day-${n}-title`}>
                    <i className="fas fa-copy me-1" aria-hidden="true" />{t('travel.guides.copyDay')}
                  </button>
                )}
              </div>
              {entries.length === 0
                ? <p className="tg-day__empty">{t('travel.journal.dayEmpty')}</p>
                : <ol className="tg-day__list">{entries.map(e => <Entry key={e.id} entry={e} onAdd={() => open({ entry: e })} />)}</ol>}
            </section>
          )
        })}
      </div>
      {/* Outside the shell: its body width would narrow the backdrop too. */}
      {copying && (
        <CopyDialog guide={guide} what={copying} last={lastPlan} onClose={() => setCopying(null)}
          onDone={plan => {
            setLastPlan(plan.id)
            setCopying(null)
            showToast(t('travel.guides.added', { plan: plan.name, n: plan.day }))
          }} />
      )}
    </>
  )
}
