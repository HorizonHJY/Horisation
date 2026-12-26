import React, { useEffect, useState } from 'react'
import { api } from '../api'
import { errText, useI18n } from '../i18n'
import Modal from './Modal'
import PlaceFields from './PlaceFields'

/* A trip's name and where it goes: a new trip, or with `plan` an existing one.
   Days are added and removed on the itinerary itself. */
export default function PlanDialog({ plan, onSaved, onClose }) {
  const { t } = useI18n()
  const [name, setName] = useState(plan?.name || '')
  const [place, setPlace] = useState({ country: plan?.country || '', city: plan?.city || '' })
  const [where, setWhere] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let alive = true
    api.get('/api/travel/guides/places').then(d => {
      if (!alive) return
      if (d.ok) setWhere(d)
      else setError(errText(d, t))
    })
    return () => { alive = false }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  async function submit(e) {
    e.preventDefault()
    if (busy || !name.trim()) return
    setBusy(true)
    setError('')
    const body = { name: name.trim(), ...(where && { country: place.country, city: place.city.trim() }) }
    const d = await (plan ? api.put(`/api/travel/plans/${plan.id}`, body) : api.post('/api/travel/plans', body))
    setBusy(false)
    if (d.ok) onSaved(d.plan)
    else setError(errText(d, t))
  }

  const title = t(plan ? 'travel.editPlan' : 'travel.home.newPlan')
  return (
    <Modal onClose={onClose} title={title} className="tp-modal">
      {({ titleId }) => (
        <form onSubmit={submit} className="tp-modal__form">
          <div className="modal-header">
            <h5 className="modal-title fw-bold" id={titleId}>{title}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body tg-publish">
            {error && <div className="alert alert-danger py-2 small" role="alert">{error}</div>}
            <label className="form-label fw-medium small" htmlFor="tp-name">{t('travel.planName')} *</label>
            <input id="tp-name" className="form-control mb-3" required value={name} onChange={e => setName(e.target.value)}
              placeholder={t('travel.home.namePlaceholder')} />
            {where && <PlaceFields id="tp" value={place} onChange={setPlace} where={where} kept={plan} />}
          </div>
          <div className="modal-footer tp-modal__footer">
            <button type="button" className="btn btn-outline-secondary" onClick={onClose}>{t('common.cancel')}</button>
            <button type="submit" className="btn btn-primary" disabled={busy || !name.trim()}>
              {busy && <span className="spinner-border spinner-border-sm me-1" />}
              {t(plan ? 'common.save' : 'travel.home.create')}
            </button>
          </div>
        </form>
      )}
    </Modal>
  )
}
