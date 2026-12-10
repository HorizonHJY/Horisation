import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useLoading } from '../components/LoadingOverlay'
import { useAuth } from '../App'
import Modal, { ConfirmDialog } from '../components/Modal'
import HandLoader from '../components/HandLoader'
import { useI18n, usePageTitle } from '../i18n'

/* Sublets — short-term apartment rentals.
   Three sub-tabs: Browse / My Sublets / Post.
   Images use the Market upload pipeline (multipart, max 3).
   The public feed hides any post whose end_date has passed.

   Every UI string comes from sublets.* / common.*. The apartment name, area,
   description and contact line are the poster's own words and stay as typed.
   Layout and furnishing are server codes; their text lives under
   sublets.layout.<code> / sublets.furnished.<code>. */

const LAYOUT_CODES    = ['studio', '1b1b', '2b1b', '2b2b', '3b2b', '3b3b', '4b2b', 'other']
const FURNISHED_CODES = ['yes', 'no', 'partial']
const LISTING_TYPES   = ['sublet', 'landlord']

const layoutLabel    = (t, code) => t(`sublets.layout.${LAYOUT_CODES.includes(code) ? code : 'other'}`)
const furnishedLabel = (t, code) => t(`sublets.furnished.${FURNISHED_CODES.includes(code) ? code : 'no'}`)
const typeLabel      = (t, code) => t(`sublets.types.${LISTING_TYPES.includes(code) ? code : 'sublet'}`)

/** Date-only strings (YYYY-MM-DD) are pinned to UTC noon so the Chicago
 *  formatter never slides them back a day. */
const dayISO = (s) => (/^\d{4}-\d{2}-\d{2}$/.test(s || '') ? `${s}T12:00:00Z` : s)

const EMPTY_FORM = {
  listing_type: 'sublet', lease_months: '',
  apartment: '', rent: '', start_date: '', end_date: '',
  layout: '1b1b', area: '', furnished: 'no',
  description: '', contact: '',
}

const MAX_IMAGES = 3

function todayISO() {
  // Local-day ISO (YYYY-MM-DD). Using toISOString() would drift to UTC and
  // tell someone in Chicago at 23:00 that the min date is tomorrow.
  const d = new Date()
  const y = d.getFullYear()
  const m = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  return `${y}-${m}-${day}`
}

function OwnerAvatar({ username, displayName, avatarUrl, size = 28 }) {
  const style = { width: size, height: size, borderRadius: '50%', flexShrink: 0 }
  const name = displayName || username || '?'
  if (avatarUrl) return <img src={avatarUrl} alt="" style={{ ...style, objectFit: 'cover' }} />
  return (
    <span
      aria-hidden="true"
      style={{
        ...style, background: 'var(--accent-text, #6b9cdb)', color: '#fff',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        fontWeight: 700, fontSize: size * 0.42,
      }}
    >
      {name[0]?.toUpperCase() || '?'}
    </span>
  )
}

// ── Card ─────────────────────────────────────────────────────────
function SubletCard({ s, me, onOpen }) {
  const { t, fmt } = useI18n()
  const firstImg = s.images?.[0]?.url
  const isTaken  = s.status === 'taken'
  const listingType = LISTING_TYPES.includes(s.listing_type) ? s.listing_type : 'sublet'
  const dateText = s.end_date
    ? t('sublets.dateRange', { start: fmt.date(dayISO(s.start_date)), end: fmt.date(dayISO(s.end_date)) })
    : `${fmt.date(dayISO(s.start_date))} · ${t('sublets.longTerm')}`

  return (
    <button
      type="button"
      className={`sl-card${isTaken ? ' sl-card--taken' : ''}`}
      onClick={() => onOpen(s)}
      aria-label={t(isTaken ? 'sublets.card.openTaken' : 'sublets.card.open', { name: s.apartment })}
    >
      <span className="sl-card__img">
        {firstImg
          ? <img src={firstImg} alt="" loading="lazy" />
          : <i className="fas fa-building sl-card__ph" aria-hidden="true" />
        }
        {isTaken && (
          <span className="sl-card__overlay" aria-hidden="true">
            <span className="sl-card__stamp">{t('sublets.taken')}</span>
          </span>
        )}
      </span>

      <span className="sl-card__body">
        <span className="sl-card__title" title={s.apartment}>{s.apartment}</span>
        <span className="sl-card__price">{fmt.money(s.rent)}<small>{t('sublets.perMonth')}</small></span>
        <span className="sl-card__dates">
          <i className="fas fa-calendar-days" aria-hidden="true" />
          {dateText}
        </span>
        <span className="sl-card__meta">
          <span className="sl-pill sl-pill--type">{typeLabel(t, listingType)}</span>
          <span className="sl-pill">{layoutLabel(t, s.layout)}</span>
          {s.area && <span className="sl-pill">{s.area}</span>}
          <span className="sl-pill sl-pill--soft">{furnishedLabel(t, s.furnished)}</span>
        </span>
      </span>
    </button>
  )
}

// ── Detail modal ─────────────────────────────────────────────────
function SubletDetailModal({ sublet, me, onClose, onEdit, onMarkTaken, onReopen, onDelete }) {
  const { t, fmt } = useI18n()
  const [imgIndex, setImgIndex] = useState(0)
  const isMine  = me && me === sublet.owner_username
  const isTaken = sublet.status === 'taken'
  const listingType = LISTING_TYPES.includes(sublet.listing_type) ? sublet.listing_type : 'sublet'
  const hasEnd = Boolean(sublet.end_date)

  return (
    <Modal onClose={onClose} title={sublet.apartment} size="modal-lg">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}>
              {sublet.apartment}
            </h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>

          <div className="modal-body">
            {sublet.images?.length > 0 && (
              <div className="mb-3">
                <div style={{ position: 'relative' }}>
                  <img
                    src={sublet.images[imgIndex].url}
                    alt={t('sublets.detail.photoAlt', { name: sublet.apartment, index: imgIndex + 1, total: sublet.images.length })}
                    style={{
                      width: '100%', maxHeight: 380, objectFit: 'contain',
                      background: 'var(--bg-page)', borderRadius: 'var(--radius-md)',
                      border: '1px solid var(--border-soft)', display: 'block',
                    }}
                  />
                </div>
                {sublet.images.length > 1 && (
                  <div style={{ display: 'flex', gap: 8, marginTop: 8 }} role="group" aria-label={t('sublets.detail.photos')}>
                    {sublet.images.map((img, i) => (
                      <button
                        key={img.id}
                        type="button"
                        onClick={() => setImgIndex(i)}
                        aria-pressed={i === imgIndex}
                        aria-label={t('sublets.detail.showPhoto', { index: i + 1 })}
                        style={{
                          padding: 0, lineHeight: 0, cursor: 'pointer', background: 'none',
                          border: i === imgIndex ? '2px solid var(--accent)' : '1px solid var(--border-medium)',
                          borderRadius: 'var(--radius-sm)',
                        }}
                      >
                        <img src={img.url} alt="" style={{ width: 58, height: 58, objectFit: 'cover', borderRadius: 3 }} />
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            <div className="sl-detail__row">
              <span className="sl-detail__price">{fmt.money(sublet.rent)}<small>{t('sublets.perMonth')}</small></span>
              {isTaken && <span className="sl-pill sl-pill--warn">{t('sublets.taken')}</span>}
            </div>

            <div className="sl-detail__grid">
              <div><strong>{t('sublets.detail.type')}</strong><span>{typeLabel(t, listingType)}</span></div>
              <div>
                <strong>{listingType === 'landlord' ? t('sublets.detail.availableFrom') : t('sublets.detail.start')}</strong>
                <span>{fmt.date(dayISO(sublet.start_date))}</span>
              </div>
              <div>
                <strong>{t('sublets.detail.end')}</strong>
                <span>{hasEnd ? fmt.date(dayISO(sublet.end_date)) : t('sublets.longTerm')}</span>
              </div>
              {listingType === 'landlord' && sublet.lease_months != null && (
                <div>
                  <strong>{t('sublets.detail.leaseMonths')}</strong>
                  <span>{t('sublets.detail.leaseMonthsValue', { months: sublet.lease_months })}</span>
                </div>
              )}
              <div><strong>{t('sublets.detail.layout')}</strong><span>{layoutLabel(t, sublet.layout)}</span></div>
              <div><strong>{t('sublets.detail.area')}</strong><span>{sublet.area || '—'}</span></div>
              <div><strong>{t('sublets.detail.furnished')}</strong><span>{furnishedLabel(t, sublet.furnished)}</span></div>
              <div><strong>{t('sublets.detail.status')}</strong><span>{t(sublet.status === 'open' ? 'sublets.open' : 'sublets.taken')}</span></div>
            </div>

            {sublet.description && (
              <>
                <hr />
                <p className="sl-detail__desc">{sublet.description}</p>
              </>
            )}

            <hr />
            <div className="d-flex align-items-center gap-2">
              <OwnerAvatar
                username={sublet.owner_username}
                displayName={sublet.owner_display}
                avatarUrl={sublet.owner_avatar}
                size={34}
              />
              <div>
                <div style={{ fontWeight: 600 }}>{sublet.owner_display || t('common.member')}</div>
                <Link to={`/u/${sublet.owner_username}`} style={{ fontSize: '.8rem' }}>
                  {t('friends.menu.viewProfile')}
                </Link>
              </div>
            </div>

            {sublet.contact && (
              <p className="small mt-2 mb-0" style={{ color: 'var(--text-muted)' }}>
                <i className="fas fa-phone me-1" aria-hidden="true" />
                {t('sublets.detail.contact', { contact: sublet.contact })}
              </p>
            )}
          </div>

          <div className="modal-footer" style={{ gap: 8 }}>
            {isMine ? (
              <>
                {!isTaken && (
                  <>
                    <button className="btn btn-outline-primary btn-sm" onClick={() => { onEdit(sublet); onClose() }}>
                      <i className="fas fa-pen me-1" aria-hidden="true" />{t('common.edit')}
                    </button>
                    <button className="btn btn-outline-success btn-sm" onClick={() => { onMarkTaken(sublet); onClose() }}>
                      <i className="fas fa-check me-1" aria-hidden="true" />{t('sublets.detail.markTaken')}
                    </button>
                  </>
                )}
                {isTaken && (
                  <button className="btn btn-outline-secondary btn-sm" onClick={() => { onReopen(sublet); onClose() }}>
                    <i className="fas fa-rotate-left me-1" aria-hidden="true" />{t('sublets.detail.reopen')}
                  </button>
                )}
                <button className="btn btn-outline-danger btn-sm" onClick={() => { onDelete(sublet) }}>
                  <i className="fas fa-trash me-1" aria-hidden="true" />{t('common.delete')}
                </button>
              </>
            ) : (
              !isTaken && me && sublet.contact && (
                <span className="small" style={{ color: 'var(--text-muted)' }}>
                  {t('sublets.detail.useContact')}
                </span>
              )
            )}
            {!me && (
              <Link to="/login" className="btn btn-sm btn-primary">{t('sublets.detail.signInContact')}</Link>
            )}
          </div>
        </>
      )}
    </Modal>
  )
}

// ── Post / Edit form ─────────────────────────────────────────────
function SubletForm({ initial, onSubmit, onCancel, busy, existingImages = [] }) {
  const { t } = useI18n()
  const [f, setF] = useState(initial || EMPTY_FORM)
  const [images, setImages]     = useState([])
  const [previews, setPreviews] = useState([])
  // Kept as a dictionary key + vars so a language switch re-translates it.
  const [err, setErr] = useState(null)
  const fileRef = useRef()

  const set = k => e => setF(p => ({ ...p, [k]: e.target.value }))

  const handleFileChange = (e) => {
    const incoming = Array.from(e.target.files)
    const incomingPreviews = incoming.map(x => URL.createObjectURL(x))
    const slots = MAX_IMAGES - existingImages.length
    setImages(prev => [...prev, ...incoming].slice(0, slots))
    setPreviews(prev => {
      const combined = [...prev, ...incomingPreviews]
      if (combined.length > slots) combined.slice(slots).forEach(u => URL.revokeObjectURL(u))
      return combined.slice(0, slots)
    })
    if (fileRef.current) fileRef.current.value = ''
  }

  const removeImage = (idx) => {
    URL.revokeObjectURL(previews[idx])
    setImages(prev => prev.filter((_, i) => i !== idx))
    setPreviews(prev => prev.filter((_, i) => i !== idx))
  }

  useEffect(() => () => {
    previews.forEach(u => URL.revokeObjectURL(u))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const submit = (e) => {
    e.preventDefault()
    setErr(null)
    if (!f.apartment.trim()) return setErr({ key: 'sublets.form.errApartment' })
    if (f.apartment.trim().length > 80) return setErr({ key: 'sublets.form.errApartmentLong', vars: { max: 80 } })
    const rentNum = Number(f.rent)
    if (!f.rent || isNaN(rentNum) || rentNum <= 0) return setErr({ key: 'sublets.form.errRent' })
    if (!f.start_date) return setErr({ key: 'sublets.form.errStart' })
    const isSublet = f.listing_type === 'sublet'
    if (isSublet && !f.end_date)   return setErr({ key: 'sublets.form.errEnd' })
    if (isSublet && f.start_date > f.end_date) return setErr({ key: 'sublets.form.errRange' })
    let leaseMonths = ''
    if (!isSublet && f.lease_months) {
      const n = Number(f.lease_months)
      if (!Number.isInteger(n) || n < 1 || n > 60) return setErr({ key: 'sublets.form.errLeaseMonths' })
      leaseMonths = String(n)
    }
    if ((existingImages.length + images.length) > MAX_IMAGES) return setErr({ key: 'sublets.form.errImages', vars: { max: MAX_IMAGES } })

    const fd = new FormData()
    fd.append('listing_type', f.listing_type)
    if (!isSublet && leaseMonths) fd.append('lease_months', leaseMonths)
    fd.append('apartment', f.apartment.trim())
    fd.append('rent', String(rentNum))
    fd.append('start_date', f.start_date)
    // Sublets require end_date; landlord may leave it blank for open-ended.
    if (isSublet || f.end_date) fd.append('end_date', f.end_date)
    fd.append('layout', f.layout)
    fd.append('area', f.area.trim())
    fd.append('furnished', f.furnished)
    fd.append('description', f.description.trim())
    fd.append('contact', f.contact.trim())
    images.forEach(img => fd.append('images', img))
    onSubmit(fd)
  }

  const today = todayISO()

  return (
    <form className="sl-form" onSubmit={submit}>
      {err && <div className="alert alert-danger py-2 small" role="alert">{t(err.key, err.vars)}</div>}

      <div className="mb-3">
        <label className="form-label d-block">{t('sublets.form.typeLabel')}</label>
        <div className="btn-group" role="group" aria-label={t('sublets.form.typeLabel')}>
          {LISTING_TYPES.map(code => (
            <button key={code} type="button"
                    className={`btn btn-sm ${f.listing_type === code ? 'btn-primary' : 'btn-outline-primary'}`}
                    aria-pressed={f.listing_type === code}
                    onClick={() => setF(p => ({ ...p, listing_type: code,
                                               end_date: code === 'landlord' ? '' : p.end_date,
                                               lease_months: code === 'landlord' ? p.lease_months : '' }))}>
              {t(`sublets.form.type${code === 'sublet' ? 'Sublet' : 'Landlord'}`)}
            </button>
          ))}
        </div>
      </div>

      <div className="mb-3">
        <label className="form-label">{t('sublets.form.apartment')}</label>
        <input className="form-control" required maxLength={80}
               value={f.apartment} onChange={set('apartment')}
               placeholder={t('sublets.form.apartmentPlaceholder')} />
      </div>

      <div className="row g-3">
        <div className="col-6">
          <label className="form-label">{t('sublets.form.rent')}</label>
          <input className="form-control" type="number" min="0" step="1" required
                 value={f.rent} onChange={set('rent')} placeholder={t('sublets.form.rentPlaceholder')} />
        </div>
        <div className="col-6">
          <label className="form-label">{t('sublets.form.area')}</label>
          <input className="form-control" maxLength={100}
                 value={f.area} onChange={set('area')} placeholder={t('sublets.form.areaPlaceholder')} />
        </div>
      </div>

      <div className="row g-3 mt-1">
        <div className="col-6">
          <label className="form-label">
            {f.listing_type === 'landlord' ? t('sublets.form.availableFrom') : t('sublets.form.start')}
          </label>
          <input className="form-control" type="date" required
                 min={today}
                 value={f.start_date} onChange={set('start_date')} />
        </div>
        <div className="col-6">
          {f.listing_type === 'sublet' ? (
            <>
              <label className="form-label">{t('sublets.form.end')}</label>
              <input className="form-control" type="date" required
                     min={f.start_date || today}
                     value={f.end_date} onChange={set('end_date')} />
            </>
          ) : (
            <>
              <label className="form-label">
                {t('sublets.form.leaseMonths')} <small className="text-muted">{t('sublets.form.leaseMonthsHint')}</small>
              </label>
              <input className="form-control" type="number" min="1" max="60" step="1"
                     value={f.lease_months} onChange={set('lease_months')}
                     placeholder={t('sublets.form.leaseMonthsPlaceholder')} />
            </>
          )}
        </div>
      </div>

      <div className="row g-3 mt-1">
        <div className="col-6">
          <label className="form-label">{t('sublets.form.layout')}</label>
          <select className="form-select" value={f.layout} onChange={set('layout')}>
            {LAYOUT_CODES.map(code => <option key={code} value={code}>{layoutLabel(t, code)}</option>)}
          </select>
        </div>
        <div className="col-6">
          <label className="form-label">{t('sublets.form.furnished')}</label>
          <select className="form-select" value={f.furnished} onChange={set('furnished')}>
            {FURNISHED_CODES.map(code => <option key={code} value={code}>{furnishedLabel(t, code)}</option>)}
          </select>
        </div>
      </div>

      <div className="mb-3 mt-3">
        <label className="form-label">{t('sublets.form.description')}</label>
        <textarea className="form-control" rows={4}
                  value={f.description} onChange={set('description')}
                  placeholder={t('sublets.form.descPlaceholder')} />
      </div>

      <div className="mb-3">
        <label className="form-label">{t('sublets.form.contact')} <small className="text-muted">{t('sublets.form.contactHint')}</small></label>
        <input className="form-control" maxLength={200}
               value={f.contact} onChange={set('contact')} placeholder={t('sublets.form.contactPlaceholder')} />
      </div>

      <div className="mb-3">
        <label className="form-label">{t('sublets.form.photos')} <small className="text-muted">{t('sublets.form.photosHint', { max: MAX_IMAGES })}</small></label>
        <input ref={fileRef} type="file" accept="image/jpeg,image/png"
               multiple onChange={handleFileChange} className="form-control"
               disabled={(existingImages.length + images.length) >= MAX_IMAGES} />
        {(previews.length > 0 || existingImages.length > 0) && (
          <div className="sl-form__previews mt-2">
            {existingImages.map(img => (
              <div key={img.id} className="sl-form__preview">
                <img src={img.url} alt="" />
                <span className="sl-form__exist">{t('sublets.form.uploaded')}</span>
              </div>
            ))}
            {previews.map((src, i) => (
              <div key={i} className="sl-form__preview">
                <img src={src} alt="" />
                <button type="button" className="sl-form__remove"
                        onClick={() => removeImage(i)} aria-label={t('sublets.form.removeImage', { index: i + 1 })}>×</button>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="d-flex gap-2 justify-content-end">
        {onCancel && (
          <button type="button" className="btn btn-outline-secondary" onClick={onCancel} disabled={busy}>
            {t('common.cancel')}
          </button>
        )}
        <button type="submit" className="btn btn-primary" disabled={busy}>
          {busy ? t('common.saving') : t('common.save')}
        </button>
      </div>
    </form>
  )
}

// ── Page ─────────────────────────────────────────────────────────
export default function Sublets() {
  const { withLoading } = useLoading()
  const { user } = useAuth()
  const { t } = useI18n()
  usePageTitle('nav.sublets')
  const me = user?.username

  const SUB_TABS = useMemo(() => [
    { key: 'browse', label: t('sublets.tabs.browse') },
    user && { key: 'mine',   label: t('sublets.tabs.mine') },
    user && { key: 'create', label: t('sublets.tabs.post') },
  ].filter(Boolean), [user, t])

  const [subTab, setSubTab] = useState('browse')
  const [typeFilter, setTypeFilter] = useState('all')
  const [loading, setLoading] = useState(true)
  const [items, setItems] = useState([])
  const [myItems, setMyItems] = useState([])
  const [error, setError] = useState('')
  const [posting, setPosting] = useState(false)
  const [detail, setDetail] = useState(null)
  const [editing, setEditing] = useState(null)
  const [confirmDelete, setConfirmDelete] = useState(null)

  const loadBrowse = useCallback(async () => {
    setLoading(true); setError('')
    const d = await api.get('/api/market/sublets')
    if (d.ok) setItems(d.items || []); else setError(d.error || t('sublets.loadFailed'))
    setLoading(false)
  }, [t])

  const loadMine = useCallback(async () => {
    if (!user) return
    setLoading(true); setError('')
    const d = await api.get('/api/market/sublets/mine')
    if (d.ok) setMyItems(d.items || []); else setError(d.error || t('sublets.loadFailed'))
    setLoading(false)
  }, [user, t])

  useEffect(() => {
    if (subTab === 'browse') loadBrowse()
    if (subTab === 'mine')   loadMine()
  }, [subTab, loadBrowse, loadMine])

  const submitNew = async (fd) => {
    if (posting) return
    setPosting(true); setError('')
    const d = await withLoading(api.upload('/api/market/sublets', fd), { label: t('sublets.postingLabel') })
    setPosting(false)
    if (!d.ok) { setError(d.error || t('sublets.postFailed')); return }
    setSubTab('mine'); loadMine()
  }

  const markTaken = async (s) => {
    const d = await api.post(`/api/market/sublets/${s.id}/taken`)
    if (!d.ok) { setError(d.error); return }
    if (subTab === 'browse') loadBrowse()
    loadMine()
  }

  const reopen = async (s) => {
    const d = await api.post(`/api/market/sublets/${s.id}/reopen`)
    if (!d.ok) { setError(d.error); return }
    if (subTab === 'browse') loadBrowse()
    loadMine()
  }

  const confirmThenDelete = (s) => { setDetail(null); setConfirmDelete(s) }
  const doDelete = async () => {
    const s = confirmDelete; setConfirmDelete(null)
    if (!s) return
    const d = await api.delete(`/api/market/sublets/${s.id}`)
    if (!d.ok) { setError(d.error); return }
    if (subTab === 'browse') loadBrowse()
    loadMine()
  }

  const rawList = subTab === 'mine' ? myItems : items
  const list = typeFilter === 'all'
    ? rawList
    : rawList.filter(x => (LISTING_TYPES.includes(x.listing_type) ? x.listing_type : 'sublet') === typeFilter)

  return (
    <div className="sl-page container py-4">
      <header className="sl-header mb-3">
        <h2 className="sl-title">{t('sublets.title')}</h2>
        <p className="sl-sub text-muted">{t('sublets.subtitle')}</p>
      </header>

      <div className="radio-inputs mb-4">
        {SUB_TABS.map(t => (
          <label className="radio" key={t.key}>
            <input type="radio" name="sl-subtab"
                   checked={subTab === t.key}
                   onChange={() => setSubTab(t.key)} />
            <span className="name">{t.label}</span>
          </label>
        ))}
      </div>

      {subTab !== 'create' && (
        <div className="sl-type-filter mb-3" role="tablist" aria-label={t('sublets.form.typeLabel')}>
          {['all', ...LISTING_TYPES].map(code => (
            <button key={code} type="button"
                    className={`btn btn-sm ${typeFilter === code ? 'btn-primary' : 'btn-outline-primary'}`}
                    style={{ marginRight: 6 }}
                    aria-pressed={typeFilter === code}
                    onClick={() => setTypeFilter(code)}>
              {t(`sublets.types.${code}`)}
            </button>
          ))}
        </div>
      )}

      {error && <div className="alert alert-danger py-2" role="alert">{error}</div>}

      {subTab === 'create' ? (
        <SubletForm
          onSubmit={submitNew}
          busy={posting}
          onCancel={() => setSubTab('browse')}
        />
      ) : loading ? (
        <div className="text-center py-5"><HandLoader /></div>
      ) : list.length === 0 ? (
        <div className="sl-empty text-center py-5">
          <i className="fas fa-building fa-2x mb-3 text-muted" aria-hidden="true" />
          <p className="text-muted mb-3">
            {t(subTab === 'mine' ? 'sublets.empty.mine' : 'sublets.empty.browse')}
          </p>
          {user && (
            <button className="btn btn-primary" onClick={() => setSubTab('create')}>
              {t('sublets.empty.post')}
            </button>
          )}
          {!user && (
            <Link to="/login" className="btn btn-primary">{t('sublets.empty.signInPost')}</Link>
          )}
        </div>
      ) : (
        <div className="sl-grid">
          {list.map(s => (
            <SubletCard key={s.id} s={s} me={me} onOpen={setDetail} />
          ))}
        </div>
      )}

      {detail && (
        <SubletDetailModal
          sublet={detail}
          me={me}
          onClose={() => setDetail(null)}
          onEdit={(s) => { setDetail(null); setEditing(s) }}
          onMarkTaken={markTaken}
          onReopen={reopen}
          onDelete={confirmThenDelete}
        />
      )}

      {editing && (
        <Modal onClose={() => setEditing(null)} title={t('sublets.editTitle')} size="modal-lg">
          {({ titleId }) => (
            <>
              <div className="modal-header">
                <h5 className="modal-title fw-semibold" id={titleId}>{t('sublets.editTitle')}</h5>
                <button type="button" className="btn-close" aria-label={t('common.close')} onClick={() => setEditing(null)} />
              </div>
              <div className="modal-body">
                <SubletEditForm
                  sublet={editing}
                  onCancel={() => setEditing(null)}
                  onSaved={() => { setEditing(null); loadMine(); if (subTab === 'browse') loadBrowse() }}
                  onError={setError}
                />
              </div>
            </>
          )}
        </Modal>
      )}

      {confirmDelete && (
        <ConfirmDialog
          title={t('sublets.deleteTitle')}
          itemName={confirmDelete.apartment}
          message={t('common.cannotUndo')}
          confirmLabel={t('common.delete')}
          destructive
          onConfirm={doDelete}
          onClose={() => setConfirmDelete(null)}
        />
      )}
    </div>
  )
}

// Edit uses PUT + multipart; api.upload is POST, so do the fetch ourselves.
function SubletEditForm({ sublet, onCancel, onSaved, onError }) {
  const { withLoading } = useLoading()
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const initial = {
    listing_type: LISTING_TYPES.includes(sublet.listing_type) ? sublet.listing_type : 'sublet',
    lease_months: sublet.lease_months != null ? String(sublet.lease_months) : '',
    apartment: sublet.apartment,
    rent: String(sublet.rent),
    start_date: sublet.start_date || '',
    end_date:   sublet.end_date   || '',
    layout: sublet.layout,
    area:   sublet.area || '',
    furnished: sublet.furnished,
    description: sublet.description || '',
    contact: sublet.contact || '',
  }
  const submit = async (fd) => {
    if (busy) return
    setBusy(true)
    try {
      await withLoading((async () => {
        const res = await fetch(`/api/market/sublets/${sublet.id}`, {
          method: 'PUT', credentials: 'include', body: fd,
        })
        const text = await res.text()
        let body = {}
        try { body = JSON.parse(text) } catch { /* ignore */ }
        if (!res.ok || body.ok === false) {
          onError(body.error || `HTTP ${res.status}`)
          return
        }
        onSaved()
      })(), { label: t('sublets.savingLabel') })
    } catch (e) {
      onError(t('common.networkRetry'))
    } finally {
      setBusy(false)
    }
  }
  return (
    <SubletForm
      initial={initial}
      existingImages={sublet.images || []}
      busy={busy}
      onSubmit={submit}
      onCancel={onCancel}
    />
  )
}
