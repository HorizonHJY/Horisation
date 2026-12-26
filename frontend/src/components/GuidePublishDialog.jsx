import React, { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { errText, useI18n } from '../i18n'
import ImageCropModal from './ImageCropModal'
import Modal, { ConfirmDialog } from './Modal'
import PlaceFields from './PlaceFields'

/* The owner publishes a trip as a public guide, or updates or removes the one
   that is there. A guide is a copy of the trip as it was at that moment. */
export default function GuidePublishDialog({ plan, onChange, onClose, showToast }) {
  const { t, fmt } = useI18n()
  const [guide, setGuide] = useState(undefined)   // undefined: loading, null: none yet
  const [form, setForm] = useState({ country: '', city: '', intro: '', show_notes: false })
  const [where, setWhere] = useState({ places: [], countries: [] })
  const [kept, setKept] = useState(null)
  const [cover, setCover] = useState({ file: null, url: '', remove: false })
  const [cropping, setCropping] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [stopping, setStopping] = useState(false)
  const fileRef = useRef(null)
  const url = `/api/travel/plans/${plan.id}/guide`

  function load(g) {
    setGuide(g)
    // Where the trip goes now, and for a new guide what the trip says about itself; an update brings the guide up to date with it.
    const place = plan.country && (plan.city || !g) ? plan : g
    setForm({ country: place?.country || '', city: place?.city || '', intro: g ? g.intro || '' : plan.intro || '', show_notes: !!g?.show_notes })
    setKept(place)
    setCover({ file: null, url: g?.cover_url || '', remove: false })
  }
  useEffect(() => {
    let alive = true
    Promise.all([api.get(url), api.get('/api/travel/guides/places')]).then(([d, w]) => {
      if (!alive) return
      const failed = [d, w].find(x => !x.ok)
      if (failed) { setError(errText(failed, t)); return }
      setWhere(w)
      load(d.guide)
    })
    return () => { alive = false }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  function pick(e) {
    const file = e.target.files?.[0]
    e.target.value = ''   // the same photo can be picked again
    if (!file) return
    if (!['image/jpeg', 'image/png'].includes(file.type)) { setError(t('places.coverWrongType')); return }
    if (file.size > 5 * 1024 * 1024) { setError(t('places.coverTooLarge')); return }
    setError('')
    setCropping(file)
  }

  async function submit(e) {
    e.preventDefault()
    if (busy) return
    setBusy(true)
    setError('')
    const body = new FormData()
    body.append('country', form.country)
    body.append('city', form.city.trim())
    body.append('intro', form.intro.trim())
    body.append('show_notes', form.show_notes ? '1' : '0')
    if (cover.file) body.append('cover', cover.file)
    else if (cover.remove) body.append('remove_cover', '1')
    const d = await api.upload(url, body)
    setBusy(false)
    if (!d.ok) { setError(errText(d, t)); return }
    showToast(t(guide ? 'travel.guide.updated' : 'travel.guide.published'))
    onChange({ is_public: true, country: d.guide.country, city: d.guide.city })
    setForm(f => ({ ...f, city: d.guide.city }))
    setGuide(d.guide)
    setCover({ file: null, url: d.guide.cover_url || '', remove: false })
  }

  async function stop() {
    setBusy(true)
    const d = await api.delete(url)
    setBusy(false)
    setStopping(false)
    if (!d.ok) { setError(errText(d, t)); return }
    showToast(t('travel.guide.stopped'))
    onChange({ is_public: false })
    onClose()
  }

  if (stopping) {
    return <ConfirmDialog title={t('travel.guide.stopTitle')} itemName={plan.name} message={t('travel.guide.stopMsg')}
      confirmLabel={t('travel.guide.stop')} busy={busy} onConfirm={stop} onClose={() => setStopping(false)} />
  }

  const set = key => e => setForm(f => ({ ...f, [key]: e.target.type === 'checkbox' ? e.target.checked : e.target.value }))
  return (
    <Modal onClose={onClose} title={t('travel.guide.title')} className="tp-modal">
      {({ titleId }) => (
        <form onSubmit={submit} className="tp-modal__form">
          <div className="modal-header">
            <h5 className="modal-title fw-bold" id={titleId}>{t('travel.guide.title')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body tg-publish">
            {error && <div className="alert alert-danger py-2 small" role="alert">{error}</div>}
            {guide === undefined ? !error && <p className="text-muted small">{t('common.loading')}</p>
              : guide?.taken_down ? <p>{t('errors.GUIDE_TAKEN_DOWN')}</p> : (
              <>
                {guide
                  ? <p className={guide.outdated ? 'tg-publish__stale' : ''}>
                      {t(guide.outdated ? 'travel.guide.outdated' : 'travel.guide.current', { date: fmt.date(guide.updated_at) })}{' '}
                      <Link to={`/travel/guides/${guide.id}`}>{t('travel.guide.view')}</Link>
                    </p>
                  : <p>{t('travel.guide.body')}</p>}
                <PlaceFields id="tg" required value={form} where={where} kept={kept}
                  onChange={place => setForm(f => ({ ...f, ...place }))} />
                <label className="form-label fw-medium small" htmlFor="tg-intro">{t('travel.guide.intro')} ({t('common.optional')})</label>
                <textarea id="tg-intro" className="form-control mb-3" rows={3} maxLength={200} value={form.intro} onChange={set('intro')}
                  placeholder={t('travel.guide.introPlaceholder')} />
                <div className="form-label fw-medium small">{t('travel.guide.cover')} ({t('common.optional')})</div>
                <div className="tg-publish__cover">
                  {cover.url && <img src={cover.url} alt="" />}
                  <input ref={fileRef} type="file" accept="image/jpeg,image/png" hidden onChange={pick} aria-label={t('travel.guide.cover')} />
                  <button type="button" className="btn btn-sm btn-outline-secondary tp-ibtn" onClick={() => fileRef.current.click()}>
                    {t(cover.url ? 'travel.guide.changeCover' : 'travel.guide.addCover')}
                  </button>
                  {cover.url && (
                    <button type="button" className="btn btn-sm btn-outline-secondary tp-ibtn" onClick={() => setCover({ file: null, url: '', remove: true })}>
                      {t('places.removeCover')}
                    </button>
                  )}
                </div>
                <label className="tg-publish__notes">
                  <input type="checkbox" className="form-check-input" checked={form.show_notes} onChange={set('show_notes')} />
                  <span>{t('travel.guide.showNotes')}<small>{t('travel.guide.showNotesHint')}</small></span>
                </label>
                <p>{t('travel.guide.crawlers')}</p>
                <p className="tg-publish__fine">{t('travel.guide.fields')}</p>
              </>
            )}
            {cropping && (
              <ImageCropModal file={cropping} aspect={16 / 9} onCancel={() => setCropping(null)}
                onConfirm={file => { setCropping(null); setCover({ file, url: URL.createObjectURL(file), remove: false }) }} />
            )}
          </div>
          {guide !== undefined && !guide?.taken_down && (
            <div className="modal-footer tp-modal__footer">
              {guide && (
                <button type="button" className="btn btn-outline-danger me-auto" disabled={busy} onClick={() => setStopping(true)}>
                  {t('travel.guide.stop')}
                </button>
              )}
              <button type="submit" className="btn btn-primary" disabled={busy || !form.country || !form.city.trim()}>
                {busy && <span className="spinner-border spinner-border-sm me-1" />}
                {t(guide ? 'travel.guide.update' : 'travel.guide.start')}
              </button>
            </div>
          )}
        </form>
      )}
    </Modal>
  )
}
