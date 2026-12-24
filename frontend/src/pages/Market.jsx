import React, { useState, useEffect, useRef, useCallback, useMemo, useId } from 'react'
import { PageIcon } from '../components/PageShell'
import { pageIcon } from '../nav'
import { useNavigate, useParams, useSearchParams, useLocation, Link } from 'react-router-dom'
import { api } from '../api'
import { useLoading } from '../components/LoadingOverlay'
import AddFriendButton from '../components/AddFriendButton'
import { useAuth, useNotifications } from '../App'
import HandLoader from '../components/HandLoader'
import FramedPhoto from '../components/FramedPhoto'
import Modal, { ConfirmDialog } from '../components/Modal'
import { saveImage, isStandalone } from '../utils/saveImage'
import MarketWanted from './MarketWanted'
import MarketMeetups from './MarketMeetups'
import ReviewComposer from '../components/ReviewComposer'
import OfferSheet from '../components/OfferSheet'
import { groupOffers } from '../lib/offers'
import { parseTs } from '../i18n/fmt'
import FilterSheet, { FilterTrigger, FilterChips } from '../components/FilterSheet'
import ModuleShell, { useToast, SearchBox } from '../components/ModuleShell'
import { useI18n, usePageTitle, errText } from '../i18n'
import {
  FALLBACK_CATEGORIES, CONDITION_CODES, DELIVERY_CODES, LISTING_STATUS_CODES, REVIEW_TAG_CODES,
  enumLabel, categoryName,
} from '../lib/marketEnums'
import { DELIVERY_ICON, marketBrowseSchema, listingMatches, justListedCutoff } from '../lib/marketFilters'
import { MINE_SORT_DEFAULT, filterMyListings, sortMyListings, listingDateOnly } from '../lib/myListings'
import { fromParams, toParams, countActive } from '../lib/filterState'
import { PDF_EXT, cleanExportName, dispositionName, requestedExportName } from '../lib/exportFile'

/* Enums are codes; their text lives at market.enum.<group>.<code> and shows
   one language at a time (PRODUCT.md, 2026-12-07). Server categories carry
   `label` / `label_zh` and go through categoryName(). */

// Badge copy for a reserved listing. The API only sends `reserved_for` to
// the seller and to that buyer, so anyone else just sees "Reserved".
function reservedLabel(t, listing, currentUser, fmt) {
  const who = listing?.reserved_for
  if (!who) return enumLabel(t, 'status', 'reserved')
  if (who === currentUser) return Number.isFinite(listing.agreed_price)
    ? t('market.card.reservedForYouAt', { amount: fmt.money(listing.agreed_price) })
    : t('market.card.reservedForYou')
  // Never render the buyer's account name; use the neutral reserved label.
  return enumLabel(t, 'status', 'reserved')
}

const EMPTY_FORM = {
  title: '', description: '', price: '', original_price: '',
  category: 'clothing',
  condition: 'new', negotiable: false,
  pickup_available: true, delivery_available: false,
  delivery_fee: '',
}

function PriceModeControl({ value, onChange }) {
  const { t } = useI18n()
  const id = useId()
  return (
    <fieldset className="mt-3 mb-3">
      <legend className="form-label fw-medium">{t('market.form.priceMode')}</legend>
      <div className="d-flex gap-3 flex-wrap">
        {[false, true].map(flag => (
          <div className="form-check mb-0 py-2 ps-4 pe-3 border rounded" key={String(flag)}>
            <input type="radio" className="form-check-input" id={`${id}-${flag}`} name={`negotiable-${id}`}
              value={String(flag)} checked={value === flag} onChange={() => onChange(flag)} />
            <label className="form-check-label" htmlFor={`${id}-${flag}`}>{enumLabel(t, 'negotiable', flag ? 'yes' : 'no')}</label>
          </div>
        ))}
      </div>
      <p className="small mb-0 mt-1" style={{ color: 'var(--text-secondary)' }}>{t('market.form.priceModeHint')}</p>
    </fieldset>
  )
}

// ── Price Display ────────────────────────────────────────────────────────────
function PriceDisplay({ listing, large = false, inlineDelivery = false }) {
  const { t, fmt } = useI18n()
  const { price, original_price, delivery_type, delivery_fee,
          pickup_available, delivery_available } = listing
  // The booleans are the truth; derive them from the legacy enum when the
  // server is on an older build and only ships `delivery_type`.
  const pickupOn   = typeof pickup_available   === 'boolean' ? pickup_available
                     : delivery_type === 'pickup' || delivery_type === 'both'
  const deliveryOn = typeof delivery_available === 'boolean' ? delivery_available
                     : delivery_type === 'delivery' || delivery_type === 'both'
  const hasOriginal  = original_price && original_price > price
  const hasFee       = delivery_fee && delivery_fee > 0
  const showBoth     = pickupOn && deliveryOn && hasFee
  const deliveryOnly = !pickupOn && deliveryOn && hasFee
  const freeDelivery = deliveryOn && !hasFee

  const bigSz = large ? '1.5rem' : undefined
  const smSz  = large ? '.85rem' : '.78rem'

  /* In a card everything else is left-aligned, so prices are too — otherwise
     two of the four branches sat flush right and the eye could not run down
     the column. In the detail modal the price is paired opposite the category,
     where flush right is correct. */
  const stackAlign = large ? 'flex-end' : 'flex-start'

  const Struck = () => hasOriginal ? (
    <span className="tnum" style={{ fontSize: smSz, color: 'var(--text-muted)', textDecoration: 'line-through' }}>
      {fmt.money(original_price)}
    </span>
  ) : null

  /* Inline card variant: the price owns its own line in Playfair, and the
     struck original plus the delivery glyphs sit on a smaller line under it.
     One mixed row made the number compete with its own footnotes, and a long
     fee wrapped the price mid-column. The glyphs carry aria-labels so screen
     readers still get the mode. */
  if (inlineDelivery) {
    /* The sub-line is a flex row with its own gap, so the glyphs no longer
       carry margins of their own. */
    const glyphs = []
    if (pickupOn) {
      glyphs.push(
        <i key="p" className="fas fa-walking"
           aria-label={t('market.card.pickupAvailable')} title={t('market.card.pickupAvailable')} />
      )
    }
    if (deliveryOn) {
      glyphs.push(
        <i key="d" className="fas fa-truck"
           aria-label={hasFee ? t('market.card.deliveryFee', { fee: fmt.money(delivery_fee) }) : t('market.card.freeDelivery')}
           title={hasFee ? t('market.card.deliveryFee', { fee: fmt.money(delivery_fee) }) : t('market.card.freeDelivery')} />
      )
    }
    let feeText = null
    if (deliveryOn) feeText = hasFee ? `+${fmt.money(delivery_fee)}` : t('common.free')
    const hasSub = hasOriginal || glyphs.length > 0 || feeText
    return (
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: 2 }}>
        <span className="market-card__price-main tnum">{fmt.money(price)}</span>
        {hasSub && (
          <span className="market-card__price-sub">
            <Struck />
            {glyphs}
            {feeText && <span className="tnum">{feeText}</span>}
          </span>
        )}
      </div>
    )
  }

  if (showBoth) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: stackAlign, gap: 2 }}>
        <div style={{ display: 'flex', alignItems: 'baseline', flexWrap: 'wrap', gap: 5 }}>
          <span className="tnum" style={{ fontSize: bigSz, fontWeight: 600 }}>{fmt.money(price)}</span>
          <Struck />
          <span className="badge-pill">{enumLabel(t, 'delivery', 'pickup')}</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'baseline', flexWrap: 'wrap', gap: 5 }}>
          <span className="tnum" style={{ fontSize: large ? '1.1rem' : '.9rem', fontWeight: 600, color: 'var(--badge-info-fg)' }}>
            {fmt.money(Number(price) + Number(delivery_fee))}
          </span>
          <span className="badge-pill badge-pill--info badge-pill--wrap">{t('market.card.deliveredFee', { fee: fmt.money(delivery_fee) })}</span>
        </div>
      </div>
    )
  }

  if (deliveryOnly) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: stackAlign, gap: 2 }}>
        <div style={{ display: 'flex', alignItems: 'baseline', flexWrap: 'wrap', gap: 5 }}>
          <span className="tnum" style={{ fontSize: bigSz, fontWeight: 600, color: 'var(--badge-info-fg)' }}>
            {fmt.money(Number(price) + Number(delivery_fee))}
          </span>
          <Struck />
        </div>
        <span className="badge-pill badge-pill--info badge-pill--wrap">{t('market.card.includesDelivery', { fee: fmt.money(delivery_fee) })}</span>
      </div>
    )
  }

  if (freeDelivery) {
    return (
      <div style={{ display: 'flex', alignItems: 'baseline', flexWrap: 'wrap', gap: 6 }}>
        <span className="tnum" style={{ fontSize: bigSz, fontWeight: 600 }}>{fmt.money(price)}</span>
        <Struck />
        <span className="badge-pill badge-pill--good">{t('market.card.freeDelivery')}</span>
      </div>
    )
  }

  return (
    <div style={{ display: 'flex', alignItems: 'baseline', flexWrap: 'wrap', gap: 6 }}>
      <span className="tnum" style={{ fontSize: bigSz, fontWeight: 600 }}>{fmt.money(price)}</span>
      <Struck />
    </div>
  )
}

// ── Seller Avatar ─────────────────────────────────────────────────────────────
function SellerAvatar({ username, displayName, avatarUrl, size = 28 }) {
  const style = { width: size, height: size, borderRadius: '50%', flexShrink: 0 }
  const name = displayName || username || 'Unknown'

  if (avatarUrl) {
    return <img src={avatarUrl} alt="" style={{ ...style, objectFit: 'cover' }} />
  }
  return (
    <span
      aria-hidden="true"
      style={{
        ...style,
        /* --accent-text, not --accent: white on #6b9cdb is 2.84:1 and this
           initial stands in for a real person across every module. */
        background: 'var(--accent-text)', color: '#fff',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        fontWeight: 700, fontSize: size * 0.42,
      }}
    >
      {name[0]?.toUpperCase() || '?'}
    </span>
  )
}

// ── Delivery badge ────────────────────────────────────────────────────────────
function DeliveryBadge({ type }) {
  const { t } = useI18n()
  const code = DELIVERY_CODES.includes(type) ? type : 'pickup'
  const tone = code === 'pickup' ? '' : ' badge-pill--info'
  return (
    <span className={`badge-pill badge-pill--wrap${tone}`}>
      <i className={`fas ${DELIVERY_ICON[code]}`} aria-hidden="true" />
      {enumLabel(t, 'delivery', code)}
    </span>
  )
}

// ── Edit Modal ────────────────────────────────────────────────────────────────
function EditModal({ listing, onClose, onSave, onAddImages, onRemoveImage, categories }) {
  const { t, lang } = useI18n()
  const [form, setForm] = useState({
    title:          listing.title,
    description:    listing.description,
    price:          String(listing.price),
    original_price: listing.original_price != null ? String(listing.original_price) : '',
    category:       listing.category,
    condition:      listing.condition || 'new',
    negotiable:     Boolean(listing.negotiable),
    pickup_available: typeof listing.pickup_available === 'boolean'
      ? listing.pickup_available
      : ['pickup', 'both'].includes(listing.delivery_type),
    delivery_available: typeof listing.delivery_available === 'boolean'
      ? listing.delivery_available
      : ['delivery', 'both'].includes(listing.delivery_type),
    delivery_fee:   listing.delivery_fee != null ? String(listing.delivery_fee) : '',
  })
  const [saving, setSaving] = useState(false)
  const [err, setErr]       = useState('')

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (saving) return
    if (!form.title.trim())       return setErr(t('market.form.errTitle'))
    if (!form.description.trim()) return setErr(t('market.form.errDescription'))
    if (!form.price || isNaN(form.price)) return setErr(t('market.form.errPrice'))
    if (!form.pickup_available && !form.delivery_available) {
      return setErr(t('market.form.errDelivery'))
    }
    setSaving(true)
    await onSave(listing.id, {
      title:          form.title.trim(),
      description:    form.description.trim(),
      price:          Number(form.price),
      original_price: form.original_price !== '' ? Number(form.original_price) : '',
      category:       form.category,
      condition:      form.condition,
      negotiable:     form.negotiable,
      pickup_available:   form.pickup_available,
      delivery_available: form.delivery_available,
      delivery_fee:   form.delivery_fee !== '' ? Number(form.delivery_fee) : null,
    })
    setSaving(false)
  }

  return (
    <Modal onClose={onClose} title={t('market.form.editTitle')} scrollable={false}>
      {({ titleId }) => (
        <form onSubmit={handleSubmit}>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}>{t('market.form.editTitle')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body">
            {err && <div className="alert alert-danger py-2 small" role="alert">{err}</div>}
            <div className="mb-3">
              <label className="form-label fw-medium" htmlFor="edit-title">{t('market.form.title')}</label>
              <input id="edit-title" className="form-control" maxLength={100} value={form.title}
                onChange={e => setForm(f => ({ ...f, title: e.target.value }))} required />
            </div>
            <div className="mb-3">
              <label className="form-label fw-medium" htmlFor="edit-desc">{t('market.form.description')}</label>
              <textarea id="edit-desc" className="form-control" rows={3} value={form.description}
                onChange={e => setForm(f => ({ ...f, description: e.target.value }))} required />
            </div>
            <div className="row g-2 mb-3">
              <div className="col-12 col-sm-6">
                <label className="form-label fw-medium" htmlFor="edit-orig">{t('market.form.originalPrice')}</label>
                <input id="edit-orig" type="number" className="form-control" min={0} step="0.01"
                  placeholder={t('common.optional')} value={form.original_price}
                  onChange={e => setForm(f => ({ ...f, original_price: e.target.value }))} />
              </div>
              <div className="col-12 col-sm-6">
                <label className="form-label fw-medium" htmlFor="edit-price">{t('market.form.sellingPrice')}</label>
                <input id="edit-price" type="number" className="form-control" min={0} step="0.01"
                  value={form.price}
                  onChange={e => setForm(f => ({ ...f, price: e.target.value }))} required />
              </div>
            </div>
            <div className="mb-1">
              <label className="form-label fw-medium" htmlFor="edit-cat">{t('market.form.category')}</label>
              <select id="edit-cat" className="form-select" value={form.category}
                onChange={e => setForm(f => ({ ...f, category: e.target.value }))}>
                {categories.map(c => (
                  <option key={c.slug} value={c.slug}>
                    {categoryName(c, lang, t)}
                  </option>
                ))}
              </select>
            </div>
            <div className="mb-1 mt-3">
              <label className="form-label fw-medium" htmlFor="edit-cond">{t('market.form.condition')}</label>
              <select id="edit-cond" className="form-select" value={form.condition}
                onChange={e => setForm(f => ({ ...f, condition: e.target.value }))}>
                {CONDITION_CODES.map(code => (
                  <option key={code} value={code}>{enumLabel(t, 'condition', code)}</option>
                ))}
              </select>
            </div>
            <PriceModeControl value={form.negotiable} onChange={negotiable => setForm(f => ({ ...f, negotiable }))} />
            <fieldset className="mt-3">
              <legend className="form-label fw-medium">{t('market.form.deliveryOptions')}</legend>
              <div className="d-flex gap-3 flex-wrap">
                <div className="form-check" key="pickup">
                  <input className="form-check-input" type="checkbox"
                    id="edit-dt-pickup"
                    checked={form.pickup_available}
                    onChange={() => setForm(f => ({ ...f, pickup_available: !f.pickup_available }))} />
                  <label className="form-check-label small" htmlFor="edit-dt-pickup">
                    <i className="fas fa-walking me-1" aria-hidden="true" />
                    {enumLabel(t, 'delivery', 'pickup')}
                  </label>
                </div>
                <div className="form-check" key="delivery">
                  <input className="form-check-input" type="checkbox"
                    id="edit-dt-delivery"
                    checked={form.delivery_available}
                    onChange={() => setForm(f => ({ ...f, delivery_available: !f.delivery_available }))} />
                  <label className="form-check-label small" htmlFor="edit-dt-delivery">
                    <i className="fas fa-truck me-1" aria-hidden="true" />
                    {enumLabel(t, 'delivery', 'delivery')}
                  </label>
                </div>
              </div>
              {form.delivery_available && (
                <div className="mt-2">
                  <label className="form-label small" htmlFor="edit-fee">{t('market.form.deliveryFee')}</label>
                  <input id="edit-fee" type="number" className="form-control form-control-sm" min={0} step="0.01"
                    placeholder="0.00" value={form.delivery_fee}
                    onChange={e => setForm(f => ({ ...f, delivery_fee: e.target.value }))} />
                </div>
              )}
            </fieldset>
            <EditPhotos
              listing={listing}
              onAdd={files => onAddImages(listing.id, files)}
              onRemove={imageId => onRemoveImage(listing.id, imageId)}
            />
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={onClose}>{t('common.cancel')}</button>
            <button type="submit" className="btn btn-primary" disabled={saving}>
              {saving ? <span className="spinner-border spinner-border-sm me-1" /> : null}
              {t('market.form.saveChanges')}
            </button>
          </div>
        </form>
      )}
    </Modal>
  )
}

/* Photo editing inside EditModal. Photos save on their own, not with the
   form: each add / remove is one request against the listing's image set,
   so the listing keeps its id, share link and view count (the old way was
   delete + repost). New picks are previewed first and go up on Upload;
   removing asks once, inline, because the object is gone for good. */
const EDIT_MAX_PHOTOS = 3
function EditPhotos({ listing, onAdd, onRemove }) {
  const { t, fmt } = useI18n()
  const inputId = useId()
  const current = listing.images || []
  const [pending, setPending] = useState([])        // [{ file, url }]
  const [uploading, setUploading] = useState(false)
  const [confirmId, setConfirmId] = useState(null)  // image awaiting the Remove answer
  const [removing, setRemoving] = useState(null)
  const [err, setErr] = useState('')
  const room = Math.max(0, EDIT_MAX_PHOTOS - current.length - pending.length)
  const busy = uploading || removing !== null

  const pendingRef = useRef(pending)
  useEffect(() => { pendingRef.current = pending }, [pending])
  useEffect(() => () => { pendingRef.current.forEach(p => URL.revokeObjectURL(p.url)) }, [])

  function pick(e) {
    const files = Array.from(e.target.files || [])
    e.target.value = ''
    if (!files.length) return
    setErr(files.length > room ? t('errors.TOO_MANY_IMAGES', { max: EDIT_MAX_PHOTOS }) : '')
    setPending(prev => [...prev, ...files.slice(0, room).map(file => ({ file, url: URL.createObjectURL(file) }))])
  }

  function discard(idx) {
    setPending(prev => {
      URL.revokeObjectURL(prev[idx].url)
      return prev.filter((_, i) => i !== idx)
    })
  }

  async function upload() {
    if (!pending.length || busy) return
    setUploading(true)
    setErr('')
    const d = await onAdd(pending.map(p => p.file))
    setUploading(false)
    if (d.ok) {
      pending.forEach(p => URL.revokeObjectURL(p.url))
      setPending([])
    } else {
      setErr(errText(d, t, 'market.form.photosAddFailed'))
    }
  }

  async function remove(imageId) {
    if (busy) return
    setRemoving(imageId)
    setErr('')
    const d = await onRemove(imageId)
    setRemoving(null)
    setConfirmId(null)
    if (!d.ok) setErr(errText(d, t, 'market.form.photoRemoveFailed'))
  }

  const thumb = { width: 72, height: 72, objectFit: 'cover', borderRadius: 'var(--radius-md)', display: 'block' }
  const corner = { width: 26, height: 26, padding: 0, borderRadius: '50%', top: -8, right: -8, lineHeight: 1 }

  return (
    <div className="mt-3" data-edit-photos>
      <div className="form-label fw-medium mb-0">{t('market.form.photos')}</div>
      <p className="small mb-2" style={{ color: 'var(--text-muted)' }}>{t('market.form.photosEditHint')}</p>
      {err && <div className="alert alert-danger py-2 small" role="alert">{err}</div>}

      {current.length === 0 && pending.length === 0 && (
        <p className="small mb-2" style={{ color: 'var(--text-muted)' }}>{t('market.form.photosNone')}</p>
      )}
      <div className="d-flex gap-3 flex-wrap" style={{ padding: '8px 8px 0 0' }}>
        {current.map((img, i) => (
          <div key={img.id} className="position-relative">
            <img src={img.url} alt={t('market.form.currentPhotoAlt', { index: fmt.number(i + 1) })} style={thumb} />
            {removing === img.id ? (
              <span className="position-absolute d-flex align-items-center justify-content-center"
                    style={{ inset: 0, background: 'rgba(255,255,255,.6)', borderRadius: 'var(--radius-md)' }} aria-hidden="true">
                <span className="spinner-border spinner-border-sm" />
              </span>
            ) : (
              <button
                type="button"
                className="btn btn-danger position-absolute d-flex align-items-center justify-content-center"
                style={corner}
                disabled={busy}
                aria-pressed={confirmId === img.id}
                onClick={() => setConfirmId(confirmId === img.id ? null : img.id)}
                aria-label={t('market.form.removePhoto', { index: fmt.number(i + 1) })}
              >
                <i className="fas fa-times" aria-hidden="true" />
              </button>
            )}
          </div>
        ))}
        {pending.map((p, i) => (
          <div key={p.url} className="position-relative">
            <img src={p.url} alt={t('market.form.pendingPhotoAlt', { index: fmt.number(i + 1) })}
                 style={{ ...thumb, outline: '2px dashed var(--border-medium)', outlineOffset: 2, opacity: uploading ? .6 : 1 }} />
            <button
              type="button"
              className="btn btn-secondary position-absolute d-flex align-items-center justify-content-center"
              style={corner}
              disabled={busy}
              onClick={() => discard(i)}
              aria-label={t('market.form.discardPhoto', { index: fmt.number(i + 1) })}
            >
              <i className="fas fa-times" aria-hidden="true" />
            </button>
          </div>
        ))}
      </div>

      {confirmId && current.some(img => img.id === confirmId) && (
        <div className="d-flex align-items-center gap-2 flex-wrap mt-2 small" role="group">
          <span>{t('market.form.removePhotoAsk')}</span>
          <button type="button" className="btn btn-sm btn-danger" disabled={busy} onClick={() => remove(confirmId)}>
            {t('market.form.removePhotoYes')}
          </button>
          <button type="button" className="btn btn-sm btn-outline-secondary" disabled={busy} onClick={() => setConfirmId(null)}>
            {t('market.form.removePhotoNo')}
          </button>
        </div>
      )}

      <div className="d-flex align-items-center gap-2 flex-wrap mt-2">
        <input id={inputId} type="file" className="visually-hidden" accept=".jpg,.jpeg,.png" multiple
               disabled={busy || room === 0} onChange={pick} />
        <label htmlFor={inputId} className={`btn btn-sm btn-outline-secondary mb-0${busy || room === 0 ? ' disabled' : ''}`}
               aria-disabled={busy || room === 0 ? 'true' : undefined}>
          <i className="fas fa-plus me-1" aria-hidden="true" />{t('market.form.addPhotos')}
        </label>
        {pending.length > 0 && (
          <button type="button" className="btn btn-sm btn-primary" disabled={busy} onClick={upload}>
            {uploading
              ? <><span className="spinner-border spinner-border-sm me-1" aria-hidden="true" />{t('market.form.uploadingPhotos')}</>
              : <><i className="fas fa-upload me-1" aria-hidden="true" />{t('market.form.uploadPhotos', { n: fmt.number(pending.length) })}</>}
          </button>
        )}
        <span className="small" style={{ color: 'var(--text-muted)' }}>
          {room > 0 ? t('market.form.photosRoom', { left: fmt.number(room) }) : t('market.form.photosFull')}
        </span>
      </div>
    </div>
  )
}

// ── Listing Card ──────────────────────────────────────────────────────────────
// Cover photo with a load placeholder: the image stays hidden until it has
// actually decoded, so a slow first fetch shows a spinner instead of the
// half-sized / mis-sized flash that a raw <img> leaves on dark cards.
// `mask` is 'sold' | 'paused' | null: both draw the same rotated stamp over
// the cover; paused is grey, sold stays the dark wash + red badge.
function ListingCover({ src, alt = '', sold = false, mask = null }) {
  const [status, setStatus] = useState('loading') // loading | ok | error
  const kind = mask || (sold ? 'sold' : null)
  const stamp = kind === 'sold' ? (
    <span className="market-card__sold-overlay" aria-hidden="true">
      <span className="market-card__sold-mark">Sold<span className="zh">已售出</span></span>
    </span>
  ) : kind === 'paused' ? (
    <span className="market-card__sold-overlay" aria-hidden="true">
      <span className="market-card__sold-mark market-card__sold-mark--paused">Paused<span className="zh">已下架</span></span>
    </span>
  ) : null
  // No photo: the placeholder icon still gets the stamp, otherwise a sold or
  // paused listing without pictures looked exactly like a live one.
  if (!src) return <><i className="fas fa-image placeholder-icon" aria-hidden="true" />{stamp}</>
  return (
    <>
      {status !== 'ok' && (
        <span className="market-card__img-loading" aria-hidden="true">
          <i className={status === 'error' ? 'fas fa-image' : 'fas fa-spinner fa-spin'} />
        </span>
      )}
      {status !== 'error' && (
        <FramedPhoto
          src={src}
          alt={alt}
          width="320"
          height="400"
          loading="lazy"
          decoding="async"
          onLoad={() => setStatus('ok')}
          onError={() => setStatus('error')}
          style={{ visibility: status === 'ok' ? 'visible' : 'hidden' }}
        />
      )}
      {stamp}
    </>
  )
}

function ListingCard({
  listing, currentUser, categoryLabel, isAdmin = false, isHorizon = false, funnel, showFunnel = false,
  // My Listings only: the owner scans his own grid by day, so the date is a
  // bare calendar day (2026-12-08). Browse keeps the reader's locale date.
  dateOnly = false,
  onSold, onRestore, onDelete, onEdit, onReachOut, onSellerClick, onDetail,
  onReserve, onUnreserve, onPause, onUnpause,
  pendingOffer = null, onMakeOffer = null, onOfferChat = null,
  // Multi-select (My Listings only). While `selectable`, the whole card is
  // one toggle and the owner action row is hidden so a tap can't land on
  // Delete by accident.
  selectable = false, selected = false, onToggleSelect,
  onShare = null,
}) {
  const { t, fmt } = useI18n()
  const isMine     = listing.seller_username === currentUser
  const canModerate = isAdmin && !isMine
  const firstImg   = listing.images?.[0]?.url
  const isSold     = listing.status === 'sold'
  const isReserved = listing.status === 'reserved'
  const isPaused   = listing.status === 'paused'
  // The paused wash is the seller's own "this is parked" cue. Browse never
  // shows paused rows and strangers only ever get the placeholder sheet, so
  // gating on isMine keeps it to My Listings without a separate prop.
  const pausedMask = isPaused && isMine
  const mask       = isSold ? 'sold' : pausedMask ? 'paused' : null
  const cat        = categoryLabel(listing.category)

  return (
    <div
      className={`market-card${selectable ? ' market-card--selectable' : ''}${selected ? ' market-card--selected' : ''}`}
      aria-selected={selectable ? selected : undefined}
    >
      {selectable && (
        <label className="market-card__check" onClick={e => e.stopPropagation()}>
          <input
            type="checkbox"
            checked={selected}
            onChange={() => onToggleSelect?.(listing)}
            aria-label={t(selected ? 'market.card.deselect' : 'market.card.select', { title: listing.title })}
          />
          <span className="market-card__check-box" aria-hidden="true">
            {selected && <i className="fas fa-check" />}
          </span>
        </label>
      )}
      {/* Image and title are ONE focusable control. They used to be divs with
          onClick, which left the grid with no keyboard path into any listing. */}
      <button
        type="button"
        className="market-card__open"
        onClick={selectable ? () => onToggleSelect?.(listing) : onDetail}
        aria-label={selectable
          ? t(selected ? 'market.card.deselect' : 'market.card.select', { title: listing.title })
          : t('market.card.open', { title: listing.title, status: isSold || pausedMask ? ` — ${enumLabel(t, 'status', listing.status)}` : '' })}
      >
        <span className={`market-card__img${isSold ? ' market-card__img--sold' : ''}${pausedMask ? ' market-card__img--paused' : ''}`}>
          <ListingCover src={firstImg} mask={mask} />
        </span>
        <span className="market-card__title" title={listing.title}>{listing.title}</span>
      </button>

      <div className="market-card__meta">
        <span className="market-card__category">
          <i className={`fas ${listing.category_icon || 'fa-tag'} me-1`} aria-hidden="true" />
          <span className="market-card__category-label">{cat.label}</span>
        </span>
        {/* Non-new only, so the common case (brand new) stays quiet. Buyers who
            filter by new arrivals already know; buyers browsing the mixed grid need
            the used-6m / 1y / 1y+ distinction, otherwise they can't tell. */}
        {listing.condition && listing.condition !== 'new' && CONDITION_CODES.includes(listing.condition) && (
          <span className="badge-pill">
            <i className="fas fa-clock" aria-hidden="true" />
            {enumLabel(t, 'condition', listing.condition)}
          </span>
        )}
        {listing.negotiable && (
          <span className="badge-pill badge-pill--info"><i className="fas fa-comments-dollar" aria-hidden="true" />{enumLabel(t, 'negotiable', 'yes')}</span>
        )}
        {isMine && listing.pending_offer_count > 0 && (
          <button type="button" className="badge-pill badge-pill--warn"
            onClick={selectable ? () => onToggleSelect?.(listing) : onDetail}>
            {t('market.offer.count', { count: listing.pending_offer_count, n: fmt.number(listing.pending_offer_count) })}
          </button>
        )}
        {isSold && <span className="market-card__sold-badge">{enumLabel(t, 'status', 'sold')}</span>}
        {isPaused && <span className="market-card__paused-badge">{enumLabel(t, 'status', 'paused')}</span>}
        {isReserved && !isSold && (
          <span className="badge-pill badge-pill--warn">
            {reservedLabel(t, listing, currentUser, fmt)}
          </span>
        )}
        {listing.view_count > 0 && (
          <span className="tnum" style={{ fontSize: 'var(--text-xs)', color: 'var(--text-muted)', whiteSpace: 'nowrap', marginLeft: 'auto' }}>
            <i className="fas fa-eye me-1" aria-hidden="true" />
            <span aria-hidden="true">{fmt.number(listing.view_count)}</span>
            <span className="visually-hidden">{t('market.card.views', { count: listing.view_count, n: fmt.number(listing.view_count) })}</span>
          </span>
        )}
      </div>

      <p className="market-card__desc">{listing.description}</p>

      <hr className="market-card__divider" />

      {!isSold && (
        <div className="market-card__price mb-1">
          <PriceDisplay listing={listing} inlineDelivery />
        </div>
      )}

      <button
        type="button"
        className="market-card__seller"
        onClick={selectable ? () => onToggleSelect?.(listing) : () => onSellerClick(listing.seller_username)}
        tabIndex={selectable ? -1 : undefined}
        aria-label={t('market.card.sellerListings', { name: listing.seller_display || t('common.member') })}
      >
        <SellerAvatar
          username={listing.seller_username}
          displayName={listing.seller_display}
          avatarUrl={listing.seller_avatar}
          size={24}
        />
        <span>
          <span style={{ display: 'block', fontWeight: 600, fontSize: '.75rem', color: 'var(--mc-font)' }}>
            {listing.seller_display || t('common.member')}
            {listing.seller_rating_count > 0 && (
              <span className="ms-1" style={{ fontSize: '.68rem', color: 'var(--mc-muted)', fontWeight: 500 }}>
                <i className="fas fa-star" style={{ color: '#d6a73a', marginRight: 2 }} aria-hidden="true" />
                {fmt.number(Number(Number(listing.seller_avg_rating).toFixed(1)))} · {t('market.card.reviews', { count: listing.seller_rating_count, n: fmt.number(listing.seller_rating_count) })}
              </span>
            )}
          </span>
          <span style={{ display: 'block', fontSize: '.68rem' }}>
            {dateOnly ? listingDateOnly(listing.created_at) : fmt.date(listing.created_at)}
          </span>
        </span>
      </button>

      {/* Owner actions */}
      {isMine && !selectable && (
        <div className="market-card__action">
          {!isSold && (
            <>
              {/* Paused = "not selling right now": no reserve / sold from
                  this state, only relist, edit, delete. */}
              {!isPaused && (isReserved ? (
                onUnreserve && (
                  <button className="market-card__btn" onClick={() => onUnreserve(listing)}>
                    <i className="fas fa-rotate-left" aria-hidden="true" />
                    {t('market.card.unreserve')}
                  </button>
                )
              ) : (
                onReserve && (
                  <button className="market-card__btn" onClick={() => onReserve(listing)}>
                    <i className="fas fa-hourglass-half" aria-hidden="true" />
                    {t('market.card.markReserved')}
                  </button>
                )
              ))}
              {!isPaused && (
                <button className="market-card__btn" onClick={() => onSold(listing.id)}>
                  <i className="fas fa-check-circle" aria-hidden="true" />{t('market.card.markSold')}
                </button>
              )}
              {isPaused ? (
                onUnpause && (
                  <button className="market-card__btn" onClick={() => onUnpause(listing)}>
                    <i className="fas fa-eye" aria-hidden="true" />{t('market.card.relist')}
                  </button>
                )
              ) : (
                onPause && !isReserved && (
                  <button className="market-card__btn" onClick={() => onPause(listing)}>
                    <i className="fas fa-eye-slash" aria-hidden="true" />{t('market.card.pause')}
                  </button>
                )
              )}
              <button className="market-card__btn market-card__btn--edit" onClick={() => onEdit(listing)}>
                <i className="fas fa-pen" aria-hidden="true" />{t('common.edit')}
              </button>
            </>
          )}
          {isSold && (
            <button className="market-card__btn market-card__btn--restore" onClick={() => onRestore(listing.id)}>
              <i className="fas fa-undo" aria-hidden="true" />{t('market.card.restore')}
            </button>
          )}
          {onShare && (
            <button
              className="market-card__btn"
              onClick={onShare}
              aria-label={t('market.card.copyShare', { title: listing.title })}
              title={t('market.detail.shareListing')}
            >
              <i className="fas fa-share-nodes" aria-hidden="true" />{t('common.share')}
            </button>
          )}
          <button
            className="market-card__btn market-card__btn--danger"
            onClick={() => onDelete(listing)}
            aria-label={t('market.card.deleteListing', { title: listing.title })}
          >
            <i className="fas fa-trash" aria-hidden="true" />{t('common.delete')}
          </button>
        </div>
      )}

      {/* Moderation on someone else's listing: admin and horizon can delete;
          horizon can also edit it (e.g. fix a wrong category). One row, so
          horizon never sees two Delete buttons. */}
      {canModerate && (
        <div className="market-card__action">
          {isHorizon && (
            <button className="market-card__btn market-card__btn--edit" onClick={() => onEdit(listing)}>
              <i className="fas fa-pen" aria-hidden="true" />{t('common.edit')}
            </button>
          )}
          <button
            className="market-card__btn market-card__btn--danger"
            onClick={() => onDelete(listing)}
            aria-label={t('market.card.adminDelete', { title: listing.title })}
          >
            <i className="fas fa-trash" aria-hidden="true" />{t('common.delete')}
          </button>
        </div>
      )}

      {/* Buyer actions */}
      {!isMine && !isSold && !isPaused && (
        <div className="market-card__action">
          {isReserved && (
            <span className="badge-pill badge-pill--warn badge-pill--block">
              {reservedLabel(t, listing, currentUser, fmt)}
            </span>
          )}
          <button
            className="market-card__btn market-card__btn--reach"
            style={{ flex: '1 1 130px' }}
            onClick={() => onReachOut(listing)}
            aria-label={t('market.card.messageAbout', { title: listing.title })}
          >
            <i className="fas fa-comment-dots" aria-hidden="true" />
            {t('market.card.messageSeller')}
          </button>
          {currentUser && listing.negotiable && ['active', 'reserved'].includes(listing.status) && onMakeOffer && (
            <button
              type="button"
              className="market-card__btn"
              style={{ flex: '1 1 130px' }}
              onClick={() => (pendingOffer ? onOfferChat?.(listing) : onMakeOffer(listing))}
            >
              <i className="fas fa-hand-holding-dollar" aria-hidden="true" />
              {pendingOffer
                ? t('market.offer.pending', { amount: fmt.money(pendingOffer.amount) })
                : t('market.offer.make')}
            </button>
          )}
        </div>
      )}
      {showFunnel && <ListingFunnel funnel={funnel} />}
    </div>
  )
}

function SellerOfferStrip({ listing, now, onResponded, showToast }) {
  const { t, fmt } = useI18n()
  const [offers, setOffers] = useState([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(null)
  const busyRef = useRef(false)
  const [confirmOffer, setConfirmOffer] = useState(null)
  const [reload, setReload] = useState(0)
  const pending = groupOffers(offers, now).pending
  const heldFor = listing.reserved_for_display
    || offers.find(o => o.buyer === listing.reserved_for)?.other_display
    || t('common.member')

  useEffect(() => {
    let cancelled = false
    setError('')
    api.get(`/api/market/listings/${listing.id}/offers`).then(d => {
      if (cancelled) return
      if (d.ok) setOffers(d.offers || [])
      else setError(errText(d, t, 'market.offer.loadFailed'))
    })
    return () => { cancelled = true }
  }, [listing.id, listing.status, listing.negotiable, reload, t])

  async function respond(offer, action) {
    if (busyRef.current) return
    busyRef.current = true
    setBusy(offer.id)
    const d = await api.post(`/api/market/offers/${offer.id}/respond`, { action })
    busyRef.current = false
    setBusy(null)
    setConfirmOffer(null)
    setReload(n => n + 1)
    if (d.ok) showToast(t(action === 'accept' ? 'market.offer.accepted' : 'market.offer.declined'))
    else showToast(errText(d, t, 'market.offer.actionFailed'), 'danger')
    if (d.ok) setOffers(rows => rows.map(row => row.id === offer.id
      ? { ...row, status: action === 'accept' ? 'accepted' : 'declined' }
      : action === 'accept' && row.status === 'pending' ? { ...row, status: 'declined' } : row))
    onResponded(d.ok ? { ...listing, ...d.listing, pending_offer_count: action === 'accept' ? 0 : Math.max(0, pending.length - 1) } : null)
  }

  if (!pending.length && !error) return null
  return (
    <section className="mt-3" aria-label={t('market.offer.count', { count: pending.length, n: fmt.number(pending.length) })}>
      {error && <p className="field-error" role="alert">{error}</p>}
      {pending.length > 0 && <>
        <p className="small fw-semibold mb-2">
          {t('market.offer.count', { count: pending.length, n: fmt.number(pending.length) })}
          {' · '}{t('market.offer.highest', { amount: fmt.money(Math.max(...pending.map(o => o.amount))) })}
        </p>
        {listing.status === 'reserved' && <p className="small mb-2" style={{ color: 'var(--text-secondary)' }}>{t('market.offer.heldFor', { name: heldFor })}</p>}
        <ul className="meetup-agenda__list">
          {pending.map(offer => (
            <li className="meetup-row" key={offer.id}>
              <div className="meetup-row__main">
                <div className="meetup-row__when">
                  <SellerAvatar displayName={offer.other_display || t('common.member')} avatarUrl={offer.other_avatar} size={26} />
                  <span>{offer.other_display || t('common.member')}</span>
                  <strong className="tnum">{fmt.money(offer.amount)}</strong>
                </div>
                <div className="meetup-row__what">
                  <span>{fmt.relative(parseTs(offer.created_at).getTime() - now)}</span>
                  {offer.message && <span className="meetup-row__note" style={{ overflowWrap: 'anywhere' }}>{offer.message}</span>}
                </div>
              </div>
              <div className="meetup-row__actions">
                <button type="button" className="btn btn-outline-primary btn-sm" disabled={busy !== null}
                  onClick={() => listing.status === 'reserved' && listing.reserved_for !== offer.buyer ? setConfirmOffer(offer) : respond(offer, 'accept')}>
                  {t('market.offer.accept')}
                </button>
                <button type="button" className="btn btn-outline-secondary btn-sm" disabled={busy !== null} onClick={() => respond(offer, 'decline')}>
                  {t('market.offer.decline')}
                </button>
              </div>
            </li>
          ))}
        </ul>
      </>}
      {confirmOffer && (
        <ConfirmDialog title={t('market.offer.switchTitle')} itemName={listing.title}
          message={t('market.offer.switchBody', { name: heldFor })} confirmLabel={t('market.offer.switchConfirm')}
          destructive={false} busy={busy !== null} onConfirm={() => respond(confirmOffer, 'accept')}
          onClose={() => setConfirmOffer(null)} />
      )}
    </section>
  )
}

// ── Listing Detail Modal ──────────────────────────────────────────────────────
function ListingDetailModal({
  listing, currentUser, categoryLabel, shareUrl, clickedListings, dateOnly = false, isHorizon = false,
  onClose, onSold, onRestore, onDelete, onEdit, onReachOut, onSellerClick, onCopyLink,
  onReserve, onUnreserve, onPause, onUnpause, showToast, pendingOffer, offerNow, onMakeOffer, onOfferChat, onOfferResponded,
}) {
  const { t, fmt } = useI18n()
  const [imgIndex, setImgIndex] = useState(0)
  // Only a PWA install needs the extra save affordance: on desktop and in a
  // regular browser tab, long-press and right-click already work. Recompute
  // on mount so Safari switching between standalone and in-app Safari View
  // Controller shows the right label.
  const standalone = useMemo(() => isStandalone(), [])
  const location = useLocation()
  const clickedRef = useRef(null)
  // location.search is in the deps so a `?from=` that lands after the
  // modal opens (navigate() + setDetailListing can commit in different
  // ticks) still picks up the correct source. The per-listing guard below
  // keeps this to one POST per listing even if the effect re-runs.
  useEffect(() => {
    if (!listing?.id || clickedRef.current === listing.id || clickedListings.current.has(listing.id)) return
    if (!['active', 'reserved'].includes(listing.status)) return
    const params = new URLSearchParams(location.search)
    let source = params.get('from') || ''
    const whitelist = ['rail', 'category', 'search', 'profile', 'deep_link', 'other']
    if (!whitelist.includes(source)) {
      const ref = document.referrer || ''
      source = !params.has('from') && ref && !ref.startsWith(window.location.origin + '/market')
        ? 'deep_link' : 'other'
    }
    clickedRef.current = listing.id
    clickedListings.current.add(listing.id)
    api.post(`/api/market/listings/${listing.id}/click`, { source })
  }, [listing?.id, location.search])   // eslint-disable-line react-hooks/exhaustive-deps
  const isMine     = listing.seller_username === currentUser
  const isSold     = listing.status === 'sold'
  const isReserved = listing.status === 'reserved'
  const isPaused   = listing.status === 'paused'
  const cat        = categoryLabel(listing.category)

  // Someone else opened a paused listing from a chat card or a share link.
  // The server only sent title + price (no photos, description or contact),
  // so render a placeholder instead of the full sheet, and never a 404: the
  // link they were handed is still real, the item is just off the shelf.
  if ((isPaused && !isMine) || listing.status === 'removed') {
    return (
      <Modal onClose={onClose} title={listing.title || t('market.detail.unavailable')} size="modal-md">
        {({ titleId }) => (
          <>
            <div className="modal-header">
              <h5 className="modal-title fw-semibold" id={titleId}
                  style={{ fontSize: '1.15rem', fontFamily: 'var(--font-display)' }}>
                {listing.title || t('market.detail.unavailable')}
              </h5>
              <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
            </div>
            <div className="modal-body market-paused-placeholder">
              <i className="fas fa-eye-slash" aria-hidden="true" />
              <div className="market-paused-placeholder__title">{isPaused ? t('market.detail.pausedTitle') : t('market.detail.removedTitle')}</div>
              <div className="market-paused-placeholder__sub">
                {isPaused ? t('market.detail.pausedHint') : t('market.detail.removedHint')}
              </div>
              {isPaused && <div className="d-flex align-items-center gap-2 mt-2" style={{ flexWrap: 'wrap', justifyContent: 'center' }}>
                <span className="market-card__paused-badge">{enumLabel(t, 'status', 'paused')}</span>
                {listing.price != null && <PriceDisplay listing={listing} />}
              </div>}
            </div>
            <div className="modal-footer" style={{ gap: 8 }}>
              <button className="market-card__btn" style={{ flex: 1 }} onClick={onClose}>
                <i className="fas fa-store" aria-hidden="true" />{t('market.detail.backToMarket')}
              </button>
            </div>
          </>
        )}
      </Modal>
    )
  }

  // Prefer the boolean columns; fall back to the legacy enum.
  const pickupOn   = typeof listing.pickup_available === 'boolean'
    ? listing.pickup_available
    : ['pickup', 'both'].includes(listing.delivery_type)
  const deliveryOn = typeof listing.delivery_available === 'boolean'
    ? listing.delivery_available
    : ['delivery', 'both'].includes(listing.delivery_type)
  const hasFee     = listing.delivery_fee != null && listing.delivery_fee > 0

  return (
    <Modal onClose={onClose} title={listing.title || t('market.detail.unavailable')} size="modal-lg">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}
                style={{ fontSize: '1.15rem', fontFamily: 'var(--font-display)' }}>
              {listing.title || t('market.detail.unavailable')}
            </h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>

          <div className="modal-body">
            {listing.images?.length > 0 && (
              <div className="mb-3">
                <div style={{ position: 'relative' }}>
                  <img
                    src={listing.images[imgIndex].url}
                    alt={t('market.detail.photoAlt', { title: listing.title, index: fmt.number(imgIndex + 1), total: fmt.number(listing.images.length) })}
                    style={{
                      width: '100%', maxHeight: 380, objectFit: 'contain',
                      background: 'var(--bg-page)',
                      borderRadius: 'var(--radius-md)',
                      border: '1px solid var(--border-soft)',
                      display: 'block',
                    }}
                  />
                  {standalone && (
                    <button
                      type="button"
                      className="market-detail__save-photo"
                      aria-label={t('market.detail.savePhotoAria')}
                      title={t('market.detail.savePhoto')}
                      onClick={() => saveImage({
                        url: listing.images[imgIndex].url,
                        filename: `${(listing.title || 'photo').replace(/[^a-z0-9-_ ]+/gi, '').trim() || 'photo'}-${imgIndex + 1}.jpg`,
                        title: listing.title,
                        text: listing.title,
                        onError: showToast,
                      })}
                    >
                      <i className="fas fa-image" aria-hidden="true" />
                      <span>{t('market.detail.savePhoto')}</span>
                    </button>
                  )}
                  {isSold && (
                    <div aria-hidden="true" style={{
                      position: 'absolute', inset: 0, borderRadius: 'var(--radius-md)',
                      background: 'rgba(20, 22, 26, 0.46)',
                      display: 'flex', alignItems: 'center', justifyContent: 'center',
                      pointerEvents: 'none',
                    }}>
                      <span className="market-card__sold-mark market-card__sold-mark--detail">
                        Sold<span className="zh">已售出</span>
                      </span>
                    </div>
                  )}
                  {/* Only the seller reaches this sheet for a paused item
                      (others got the placeholder above), so the mask here is
                      always the owner's own cue. Grey, not the sold wash. */}
                  {isPaused && (
                    <div aria-hidden="true" style={{
                      position: 'absolute', inset: 0, borderRadius: 'var(--radius-md)',
                      background: 'rgba(120, 128, 140, 0.42)',
                      display: 'flex', alignItems: 'center', justifyContent: 'center',
                      pointerEvents: 'none',
                    }}>
                      <span className="market-card__sold-mark market-card__sold-mark--detail market-card__sold-mark--paused">
                        Paused<span className="zh">已下架</span>
                      </span>
                    </div>
                  )}
                </div>
                {listing.images.length > 1 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 8 }} role="group" aria-label={t('market.detail.photos')}>
                    {listing.images.map((img, i) => (
                      <button
                        key={img.id}
                        type="button"
                        onClick={() => setImgIndex(i)}
                        aria-label={t('market.detail.showPhoto', { index: fmt.number(i + 1) })}
                        aria-pressed={i === imgIndex}
                        style={{
                          padding: 0, lineHeight: 0, cursor: 'pointer',
                          background: 'none',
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

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 10, flexWrap: 'wrap' }}>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                <span className="market-card__category"><span className="market-card__category-label">{cat.label}</span></span>
                {/* Detail view shows condition for new and used both: the modal
                    is where someone decides to buy, so brand new vs used six months is as
                    load-bearing as price. */}
                {CONDITION_CODES.includes(listing.condition) && (
                  <span
                    className={`badge-pill ${listing.condition === 'new' ? 'badge-pill--good' : ''}`}
                  >
                    <i
                      className={`fas ${listing.condition === 'new' ? 'fa-certificate' : 'fa-clock'}`}
                      aria-hidden="true"
                    />
                    {enumLabel(t, 'condition', listing.condition)}
                  </span>
                )}
                {isSold && <span className="market-card__sold-badge">{enumLabel(t, 'status', 'sold')}</span>}
                {isPaused && <span className="market-card__paused-badge">{enumLabel(t, 'status', 'paused')}</span>}
                {isReserved && !isSold && (
                  <span className="badge-pill badge-pill--warn">{reservedLabel(t, listing, currentUser, fmt)}</span>
                )}
              </div>
              {!isSold && (
                <div className="d-flex flex-column align-items-end gap-1">
                  <PriceDisplay listing={listing} large />
                  <span className={listing.negotiable ? 'badge-pill badge-pill--info' : 'small'} style={{ color: listing.negotiable ? undefined : 'var(--text-secondary)' }}>
                    {listing.negotiable && <i className="fas fa-comments-dollar" aria-hidden="true" />}
                    {enumLabel(t, 'negotiable', listing.negotiable ? 'yes' : 'no')}
                  </span>
                </div>
              )}
            </div>

            <div style={{ marginBottom: 12, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              {pickupOn && (
                <span className="badge-pill badge-pill--wrap">
                  <i className="fas fa-walking" aria-hidden="true" />
                  {enumLabel(t, 'delivery', 'pickup')}
                </span>
              )}
              {deliveryOn && (
                <span className="badge-pill badge-pill--wrap badge-pill--info">
                  <i className="fas fa-truck" aria-hidden="true" />
                  {enumLabel(t, 'delivery', 'delivery')}
                  <span className="tnum">
                    {' '}{hasFee ? fmt.money(listing.delivery_fee) : t('common.free')}
                  </span>
                </span>
              )}
            </div>

            <hr className="market-card__divider" />

            <p style={{ fontSize: '.9rem', color: 'var(--text-secondary)', lineHeight: 1.7, whiteSpace: 'pre-wrap', margin: '16px 0' }}>
              {listing.description}
            </p>

            <hr className="market-card__divider" />

            <button
              type="button"
              onClick={() => onSellerClick(listing.seller_username)}
              aria-label={t('market.card.sellerListings', { name: listing.seller_display || t('common.member') })}
              style={{
                display: 'flex', alignItems: 'center', gap: 10, width: '100%',
                marginTop: 12, padding: '6px 0',
                background: 'none', border: 'none', font: 'inherit', textAlign: 'left', cursor: 'pointer',
              }}
            >
              <SellerAvatar
                username={listing.seller_username}
                displayName={listing.seller_display}
                avatarUrl={listing.seller_avatar}
                size={34}
              />
              <span>
                <span style={{ display: 'block', fontWeight: 600, fontSize: '.9rem', color: 'var(--text-primary)' }}>
                  {listing.seller_display || t('common.member')}
                </span>
                <span style={{ display: 'block', fontSize: '.75rem', color: 'var(--text-muted)' }}>
                  {t('market.detail.posted', {
                    date: dateOnly ? listingDateOnly(listing.created_at) : fmt.date(listing.created_at),
                  })}
                  {listing.view_count > 0 && (
                    <span className="ms-2 tnum">
                      <i className="fas fa-eye me-1" aria-hidden="true" />
                      {t('market.card.views', { count: listing.view_count, n: fmt.number(listing.view_count) })}
                    </span>
                  )}
                </span>
              </span>
              <i className="fas fa-chevron-right ms-auto" aria-hidden="true" style={{ fontSize: '.75rem', color: 'var(--text-muted)' }} />
            </button>
            {isMine && listing.negotiable && ['active', 'reserved'].includes(listing.status) && (
              <SellerOfferStrip listing={listing} now={offerNow} onResponded={onOfferResponded} showToast={showToast} />
            )}
          </div>

          <div className="modal-footer" style={{ gap: 8 }}>
            {/* The whole point of a shared friend graph: hand someone the item. */}
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', flex: '0 0 auto', gap: 2 }}>
              <span style={{ fontSize: '.68rem', color: 'var(--text-muted)', lineHeight: 1.3 }}>{t('market.detail.shareListing')}</span>
              <button className="market-card__btn"
                onClick={() => onCopyLink(shareUrl)}>
                <i className="fas fa-link" aria-hidden="true" />{t('common.copyLink')}
              </button>
            </div>

            {isHorizon && !isMine && (
              <div style={{ display: 'flex', gap: 8, flex: 1, flexWrap: 'wrap' }}>
                <button className="market-card__btn" onClick={() => { onEdit(listing); onClose() }}>
                  <i className="fas fa-pen" aria-hidden="true" />{t('common.edit')}
                </button>
              </div>
            )}
            {isMine ? (
              <div style={{ display: 'flex', gap: 8, flex: 1, flexWrap: 'wrap' }}>
                {!isSold && (
                  <>
                    {!isPaused && (isReserved ? (
                      onUnreserve && (
                        <button className="market-card__btn" style={{ flex: 1 }}
                          onClick={() => { onUnreserve(listing); onClose() }}>
                          <i className="fas fa-rotate-left" aria-hidden="true" />
                          {t('market.card.unreserve')}
                        </button>
                      )
                    ) : (
                      onReserve && (
                        <button className="market-card__btn" style={{ flex: 1 }}
                          onClick={() => { onReserve(listing); onClose() }}>
                          <i className="fas fa-hourglass-half" aria-hidden="true" />
                          {t('market.card.markReserved')}
                        </button>
                      )
                    ))}
                    {!isPaused && (
                      <button className="market-card__btn" style={{ flex: 1 }}
                        onClick={() => { onSold(listing.id); onClose() }}>
                        <i className="fas fa-check-circle" aria-hidden="true" />{t('market.card.markSold')}
                      </button>
                    )}
                    {isPaused ? (
                      onUnpause && (
                        <button className="market-card__btn" style={{ flex: 1 }}
                          onClick={() => onUnpause(listing)}>
                          <i className="fas fa-eye" aria-hidden="true" />{t('market.card.relist')}
                        </button>
                      )
                    ) : (
                      onPause && !isReserved && (
                        <button className="market-card__btn" style={{ flex: 1 }}
                          onClick={() => onPause(listing)}>
                          <i className="fas fa-eye-slash" aria-hidden="true" />{t('market.card.pause')}
                        </button>
                      )
                    )}
                    <button className="market-card__btn market-card__btn--edit" style={{ flex: 1 }}
                      onClick={() => { onEdit(listing); onClose() }}>
                      <i className="fas fa-pen" aria-hidden="true" />{t('common.edit')}
                    </button>
                  </>
                )}
                {isSold && (
                  <button className="market-card__btn market-card__btn--restore" style={{ flex: 1 }}
                    onClick={() => { onRestore(listing.id); onClose() }}>
                    <i className="fas fa-undo" aria-hidden="true" />{t('market.card.restore')}
                  </button>
                )}
                <button className="market-card__btn market-card__btn--danger" style={{ flex: 1 }}
                  onClick={() => onDelete(listing)}>
                  <i className="fas fa-trash" aria-hidden="true" />{t('common.delete')}
                </button>
              </div>
            ) : !isSold ? (
              <div style={{ display: 'flex', gap: 8, flex: '1 1 260px', flexWrap: 'wrap' }}>
                {isReserved && (
                  <span className="badge-pill badge-pill--warn" style={{ flex: 1, justifyContent: 'center' }}>
                    {reservedLabel(t, listing, currentUser, fmt)}
                  </span>
                )}
                <button className="market-card__btn market-card__btn--reach" style={{ flex: '1 1 130px' }}
                  onClick={() => onReachOut(listing)}>
                  <i className="fas fa-comment-dots" aria-hidden="true" />
                  {t('market.card.messageSeller')}
                </button>
                {currentUser && listing.negotiable && ['active', 'reserved'].includes(listing.status) && (
                  <button type="button" className="market-card__btn" style={{ flex: '1 1 130px' }}
                    onClick={() => pendingOffer ? onOfferChat(listing) : onMakeOffer(listing)}>
                    <i className="fas fa-hand-holding-dollar" aria-hidden="true" />
                    {pendingOffer ? t('market.offer.pending', { amount: fmt.money(pendingOffer.amount) }) : t('market.offer.make')}
                  </button>
                )}
              </div>
            ) : null}
          </div>
        </>
      )}
    </Modal>
  )
}

// ── Seller Modal ──────────────────────────────────────────────────────────────
/* Read-only summary card. The old version reused ListingCard with every
   callback stubbed to () => {}, so it rendered a grid of buttons that looked
   live and did nothing. */
function ListingFunnel({ funnel }) {
  const { t, fmt } = useI18n()
  return (
    <div className="market-card__funnel">
      {funnel ? ['impressions', 'clicks', 'contacts'].map(metric =>
        t(`market.funnel.${metric}`, { count: funnel[metric], n: fmt.number(funnel[metric]) })
      ).join(' · ') : '—'}
    </div>
  )
}

function SellerListingCard({ listing, categoryLabel, onOpen, funnel }) {
  const { t } = useI18n()
  const firstImg = listing.images?.[0]?.url
  const cat = categoryLabel(listing.category)
  return (
    <div className="market-card">
      <button
        type="button"
        className="market-card__open"
        onClick={onOpen}
        aria-label={t('market.card.open', { title: listing.title, status: listing.status === 'sold' ? ` — ${enumLabel(t, 'status', 'sold')}` : '' })}
      >
        <span className={`market-card__img${listing.status === 'sold' ? ' market-card__img--sold' : ''}`}>
          <ListingCover src={firstImg} sold={listing.status === 'sold'} />
        </span>
        <span className="market-card__title" title={listing.title}>{listing.title}</span>
      </button>
      <div className="market-card__meta">
        <span className="market-card__category">{cat.label}</span>
        {listing.status === 'sold' && <span className="market-card__sold-badge">{enumLabel(t, 'status', 'sold')}</span>}
        {listing.status === 'paused' && <span className="market-card__paused-badge">{enumLabel(t, 'status', 'paused')}</span>}
        {listing.status === 'reserved' && (
          <span className="badge-pill badge-pill--warn">{reservedLabel(t, listing, null)}</span>
        )}
      </div>
      <div className="market-card__price mb-1">
        <PriceDisplay listing={listing} inlineDelivery />
      </div>
      <ListingFunnel funnel={funnel} />
    </div>
  )
}

function SellerModal({ seller, listings, loading, funnels, categoryLabel, onClose, onReachOut, onOpenListing, onViewProfile }) {
  const { t, fmt } = useI18n()
  return (
    <Modal onClose={onClose} title={seller.display_name || t('common.member')} size="modal-lg">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <div className="d-flex align-items-center gap-3 flex-wrap">
              <SellerAvatar username={seller.username} displayName={seller.display_name} avatarUrl={seller.avatar_url} size={44} />
              <div>
                <div className="fw-bold" id={titleId}>{seller.display_name || t('common.member')}</div>
                <div className="small" style={{ color: 'var(--text-muted)' }}>
                  <button
                    type="button"
                    onClick={() => onViewProfile(seller.username)}
                    style={{ background: 'none', border: 'none', padding: 0, font: 'inherit', color: 'var(--accent-text)', cursor: 'pointer' }}
                  >
                    {t('market.seller.viewProfile')}
                  </button>
                </div>
              </div>
              <AddFriendButton key={seller.username} username={seller.username} />
              <button className="btn btn-sm btn-primary ms-2" onClick={() => onReachOut(null)}>
                <i className="fas fa-comment-dots me-1" aria-hidden="true" />{t('common.message')}
              </button>
            </div>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>

          <div className="modal-body">
            {loading ? (
              <div className="text-center py-4"><HandLoader /></div>
            ) : (
              <>
                <p className="small mb-3" style={{ color: 'var(--text-muted)' }}>
                  <i className="fas fa-store me-1" aria-hidden="true" />
                  {t('market.seller.activeListings', { count: listings.length, n: fmt.number(listings.length) })}
                </p>
                {listings.length === 0 ? (
                  <div className="text-center py-4" style={{ color: 'var(--text-muted)' }}>
                    <i className="fas fa-box-open fa-2x mb-2 d-block opacity-25" aria-hidden="true" />
                    {t('market.seller.empty')}
                  </div>
                ) : (
                  <div className="row row-cols-2 row-cols-sm-3 g-2">
                    {listings.map(l => (
                      <div className="col" key={l.id}>
                        <SellerListingCard
                          listing={l}
                          funnel={funnels[l.id]}
                          categoryLabel={categoryLabel}
                          onOpen={() => onOpenListing(l.id)}
                        />
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        </>
      )}
    </Modal>
  )
}

// ── Buyer Picker Modal ─────────────────────────────────────────────
/* Marking a listing sold opens this picker first. Picking a buyer starts a
   two-sided deal both parties can rate; skipping keeps the old one-tap feel. */
function BuyerPickerModal({ candidates, busy, onPick, onSkip, onClose, initial = null }) {
  const { t } = useI18n()
  // Preselect the person the listing was reserved for; the seller can
  // still tap someone else or skip.
  const [picked, setPicked] = useState(initial)
  return (
    <Modal onClose={busy ? () => {} : onClose} title={t('market.mine.buyerTitle')}>
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}>
              <i className="fas fa-handshake me-2" aria-hidden="true" />{t('market.mine.buyerTitle')}
            </h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} disabled={busy} />
          </div>
          <div className="modal-body">
            <p className="small mb-3" style={{ color: 'var(--text-muted)' }}>
              {t('market.mine.buyerIntro')}
            </p>
            {candidates.length === 0 && (
              <div className="text-center small py-3" style={{ color: 'var(--text-muted)' }}>
                {t('market.mine.buyerNone')}
              </div>
            )}
            {candidates.length > 0 && (
              <div className="d-flex flex-column gap-2" style={{ maxHeight: 320, overflowY: 'auto' }}>
                {candidates.map(c => {
                  const active = picked === c.username
                  return (
                    <button
                      key={c.username}
                      type="button"
                      className="btn text-start d-flex align-items-center gap-2"
                      style={{
                        border: active ? '1.5px solid var(--accent-primary)' : '1px solid var(--border-soft)',
                        background: active ? 'var(--accent-soft)' : 'transparent',
                        padding: '.55rem .7rem',
                        borderRadius: 10,
                      }}
                      onClick={() => setPicked(c.username)}
                      disabled={busy}
                    >
                      {c.avatar_url
                        ? <img src={c.avatar_url} alt="" width={32} height={32} style={{ borderRadius: '50%', objectFit: 'cover' }} />
                        : <span style={{
                            width: 32, height: 32, borderRadius: '50%', background: 'var(--surface-soft)',
                            display: 'inline-flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)',
                          }}><i className="fas fa-user" aria-hidden="true" /></span>
                      }
                      <span className="flex-grow-1">
                        <span className="d-block fw-semibold" style={{ fontSize: '.95rem' }}>
                          {c.display_name || t('common.member')}
                        </span>
                        {c.reason && (
                          <span className="d-block small" style={{ color: 'var(--text-muted)' }}>
                            {c.reason === 'reserved' ? t('market.mine.reasonReserved')
                              : c.reason === 'chat' ? t('market.mine.reasonChat') : t('market.mine.reasonFriend')}
                          </span>
                        )}
                      </span>
                      {active && <i className="fas fa-check" style={{ color: 'var(--accent-primary)' }} aria-hidden="true" />}
                    </button>
                  )
                })}
              </div>
            )}
          </div>
          <div className="modal-footer" style={{ gap: 8 }}>
            <button className="btn btn-outline-secondary" onClick={onSkip} disabled={busy}>
              {t('common.skip')}
            </button>
            <button
              className="btn btn-primary"
              onClick={() => onPick(picked)}
              disabled={busy || !picked}
            >
              {busy ? t('common.saving') : t('market.mine.confirmBuyer')}
            </button>
          </div>
        </>
      )}
    </Modal>
  )
}

// ── Display-board date range ─────────────────────────────────────────────────
function ExportBoardsModal({ busy, onConfirm, onClose }) {
  const { t } = useI18n()
  const id = useId()
  const [preset, setPreset] = useState('all')
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [error, setError] = useState(false)

  const submit = (event) => {
    event.preventDefault()
    if (busy) return
    if (preset === 'all') return onConfirm()
    let first = from, last = to
    if (preset !== 'custom') {
      last = listingDateOnly(new Date().toISOString())
      // Calendar arithmetic in UTC avoids the device zone and DST day lengths.
      const [year, month, day] = last.split('-').map(Number)
      const start = new Date(Date.UTC(year, month - 1, day - (preset === 'week' ? 6 : 29)))
      first = start.toISOString().slice(0, 10)
    }
    if (!first || !last || first > last) { setError(true); return }
    setError(false)
    onConfirm({ from: first, to: last })
  }

  return (
    <Modal onClose={onClose} title={t('market.mine.boardsRangeTitle')}>
      {({ titleId }) => (
        <form onSubmit={submit}>
          <div className="modal-header">
            <h6 className="modal-title" id={titleId}>{t('market.mine.boardsRangeTitle')}</h6>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body">
            <fieldset disabled={busy}>
              <legend className="form-label fs-6">{t('market.mine.boardsListedRange')}</legend>
              {['all', 'week', 'month', 'custom'].map(value => (
                <label className="form-check mb-2" key={value}>
                  <input type="radio" className="form-check-input" name={`${id}-preset`} value={value}
                    checked={preset === value} onChange={() => { setPreset(value); setError(false) }} />
                  <span className="form-check-label">{t(`market.mine.boardsRange_${value}`)}</span>
                </label>
              ))}
              {preset === 'custom' && (
                <div className="row g-2 mt-1">
                  {[['from', from, setFrom], ['to', to, setTo]].map(([name, value, setValue]) => (
                    <label className="col-12 col-sm-6" key={name}>
                      <span className="form-label">{t(`market.mine.boardsRange_${name}`)}</span>
                      <input type="date" className="form-control" style={{ minWidth: 0 }} value={value}
                        aria-invalid={error || undefined} aria-describedby={error ? `${id}-error` : undefined}
                        onChange={event => { setValue(event.target.value); setError(false) }} />
                    </label>
                  ))}
                </div>
              )}
            </fieldset>
            {error && <p className="text-danger mt-2 mb-0" role="alert" id={`${id}-error`}>{t('market.mine.boardsInvalidRange')}</p>}
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={onClose}>{t('common.cancel')}</button>
            <button type="submit" className="btn btn-primary" disabled={busy} aria-busy={busy}>
              {busy && <span className="spinner-border spinner-border-sm me-1" aria-hidden="true" />}
              {t('market.mine.boardsRangeConfirm')}
            </button>
          </div>
        </form>
      )}
    </Modal>
  )
}

// ── Export Modal ──────────────────────────────────────────────────────────────
/* Exporting your own listings for sharing outside the circle is a confirmed
   product need (PRODUCT.md, 2026-09-07). It has to work on iOS Safari, where
   a scripted click on a data: URL silently does nothing — so the rendered
   image is always shown in-page and can be saved by long-press. */
/* The card is drawn on the server (GET /api/market/export-card.png, see
   Backend/Service/export_card.py). The browser used to rasterise an in-page
   card with a canvas library, which needed a CORS dance for every R2 photo, a
   Google Fonts wait for Chinese glyphs and a canvas that stalled on phone
   networks. Now the dialog fetches one file with the session cookie and
   shows it; everything else here is about saving it on this device.

   Two formats, both built on the server: the document
   (GET /api/market/export-listings.pdf, Backend/Service/export_pdf.py: every
   photo, the whole description, a link per listing, text you can select) and
   the one-image card. The dialog asks which before it fetches and remembers
   the answer. `ids` narrows either one to the listings picked in select
   mode; the server filters them again to the caller's own active ones. */
const EXPORT_FORMAT_KEY = 'archbay.export.format'
// Contact details the PDF cover can carry, in the order they are printed.
const EXPORT_CONTACTS = ['address', 'phone', 'wechat']
const EXPORT_KINDS = {
  pdf: { path: '/api/market/export-listings.pdf', mime: 'application/pdf', ext: 'pdf' },
  png: { path: '/api/market/export-card.png',     mime: 'image/',          ext: 'png' },
}
function readExportFormat() {
  try { return localStorage.getItem(EXPORT_FORMAT_KEY) === 'png' ? 'png' : 'pdf' } catch { return 'pdf' }
}
function fileSize(bytes, t) {
  return bytes >= 1048576
    ? t('market.export.sizeMb', { n: (bytes / 1048576).toFixed(1) })
    : t('market.export.sizeKb', { n: Math.max(1, Math.round(bytes / 1024)) })
}

// Local calendar date for the file name: an evening export in Chicago is
// already tomorrow in UTC.
const isoDay = () => {
  const d = new Date()
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

/* Shown once the image exists. The old panel just swapped the footer button
   label, and nobody noticed the image still had to be saved. */
function ExportReady({ title, hint }) {
  return (
    <div className="export-ready" role="status">
      <i className="fas fa-circle-check export-ready__icon" aria-hidden="true" />
      <div>
        <div className="export-ready__title">{title}</div>
        <div className="export-ready__hint">{hint}</div>
      </div>
    </div>
  )
}

/* Every await in the export flow has a ceiling. On a phone network one
   stalled request used to park the user on the loading overlay forever,
   with the close button locked. `fetch` is the server round trip (the server
   itself gives each photo 5 s); `total` caps the whole job. */
const EXPORT_LIMITS = { fetch: 30000, total: 90000 }
// Dev only: tests shrink the limits to reach the timeout path without a
// 30-second wait. Vite drops this branch from production builds.
const exportLimits = () => (import.meta.env?.DEV && typeof window !== 'undefined' && window.__exportLimits)
  ? { ...EXPORT_LIMITS, ...window.__exportLimits }
  : EXPORT_LIMITS

class ExportTimeout extends Error {
  constructor(label, ms) {
    super(`${label} timed out after ${ms}ms`)
    this.name = 'ExportTimeout'
  }
}

/* Resolve/reject with `promise`, or reject with ExportTimeout after `ms`.
   The timer is cleared either way so a finished job leaves nothing pending. */
function withTimeout(promise, ms, label) {
  let timer
  const limit = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new ExportTimeout(label, ms)), ms)
  })
  return Promise.race([Promise.resolve(promise), limit]).finally(() => clearTimeout(timer))
}

/* A refusal the server explained ({code, error, params}); the dialog shows
   its translated text instead of the generic failure. */
class ExportRefused extends Error {
  constructor(status, data) {
    super(`export ${status}`)
    this.name = 'ExportRefused'
    this.data = data
  }
}

/* Fetch the server-built file as a Blob. `controller` is the dialog's abort
   handle (close cancels the request); the time limit aborts the same
   controller and is reported as ExportTimeout so the dialog can say "took
   too long" instead of the generic failure. The page and listing counts ride
   on response headers; the file name is the server's (the name asked for, or
   its default with the Chicago date), read from the RFC 5987 `filename*`.
   `filename` and `contacts` apply to the PDF only: the name typed in the
   dialog and the contact details ticked for the cover. */
async function fetchExport(kind, { lang, ids, filename, contacts }, controller, ms) {
  const spec = EXPORT_KINDS[kind]
  let timedOut = false
  const timer = setTimeout(() => { timedOut = true; controller.abort() }, ms)
  try {
    const qs = new URLSearchParams({ lang })
    if (ids) qs.set('ids', ids.join(','))
    if (kind === 'pdf') {
      if (filename) qs.set('filename', filename)
      if (contacts?.length) qs.set('contacts', contacts.join(','))
    }
    const res = await fetch(`${spec.path}?${qs}`, {
      credentials: 'include', signal: controller.signal, cache: 'no-store',
    })
    if (!res.ok) {
      let data = null
      try { data = await res.json() } catch { /* not JSON: generic failure */ }
      if (data?.code) throw new ExportRefused(res.status, data)
      throw new Error(`export ${kind} ${res.status}`)
    }
    const blob = await res.blob()
    if (!blob.type.startsWith(spec.mime)) throw new Error(`export ${kind} ${blob.type || 'no type'}`)
    return {
      kind, blob,
      name: dispositionName(res.headers.get('Content-Disposition')) || `arch-bay-listings-${isoDay()}.${spec.ext}`,
      pages: Number(res.headers.get('X-Export-Pages')) || null,
      count: Number(res.headers.get('X-Export-Count')) || null,
      missing: Number(res.headers.get('X-Export-Photos-Missing')) || 0,
    }
  } catch (err) {
    if (timedOut) throw new ExportTimeout(`export ${kind}`, ms)
    throw err
  } finally {
    clearTimeout(timer)
  }
}

/* Can this browser hand a PNG to the system share sheet? The probe is a real
   (empty) File because canShare() looks at the type and returns false for
   data it would refuse — a bare {files: []} tells us nothing. Desktop
   browsers mostly say no, and then the dialog shows a plain Download button
   instead of a Share button that silently downloads. */
function canShareFiles(type = 'image/png', name = 'probe.png') {
  try {
    if (typeof navigator === 'undefined') return false
    if (typeof navigator.share !== 'function' || typeof navigator.canShare !== 'function') return false
    return navigator.canShare({ files: [new File([''], name, { type })] }) === true
  } catch {
    return false
  }
}

/* Plain anchor download — never the share sheet. Object URLs are revoked
   late because Safari aborts a download whose URL is revoked synchronously
   after click. */
function forceDownload(href, filename) {
  const a = document.createElement('a')
  a.href = href
  a.download = filename
  a.rel = 'noopener'
  document.body.appendChild(a)
  a.click()
  a.remove()
  if (href.startsWith('blob:')) setTimeout(() => URL.revokeObjectURL(href), 10_000)
}

/* Phones get one button. iOS ignores <a download> for data: URLs (the file
   "downloads" to nowhere, which is what broke last round), so on a small or
   touch screen the only offer is Save / Share, which goes through the share
   sheet and falls back to a download where that exists. */
const MOBILE_EXPORT_QUERY = '(max-width: 640px), (pointer: coarse)'
function useMobileExport() {
  const read = () => typeof window !== 'undefined' && !!window.matchMedia?.(MOBILE_EXPORT_QUERY).matches
  const [mobile, setMobile] = useState(read)
  useEffect(() => {
    const mq = window.matchMedia?.(MOBILE_EXPORT_QUERY)
    if (!mq?.addEventListener) return
    const onChange = () => setMobile(mq.matches)
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])
  return mobile
}

function ExportModal({ listings, selection = null, onClose }) {
  const { t, lang, fmt } = useI18n()
  const [format, setFormat]       = useState(readExportFormat)
  const [rendering, setRendering] = useState(false)
  /* { kind, blob, url, name, pages, count, missing }: the file and an object URL for
     the preview / Open link. The URL lives as long as the dialog; downloads
     mint their own so forceDownload's late revoke never blanks the preview. */
  const [rendered, setRendered]   = useState(null)
  /* Failures show inside the dialog. The page toast now sits under the tab
     bar, behind this dialog's backdrop, where nobody mid-export would see it. */
  const [error, setError]         = useState(null)
  /* PDF only. `options` is what the server says about this seller: the
     default file name and which contact details their profile has. The name
     box starts with that default; the three ticks start off, and a detail
     the profile does not have cannot be ticked. */
  const [options, setOptions]     = useState(null)
  const [optionsState, setOptionsState] = useState('loading')   // loading | ok | failed
  const [optionsTry, setOptionsTry] = useState(0)
  const [fileName, setFileName]   = useState('')
  const [contacts, setContacts]   = useState({ address: false, phone: false, wechat: false })
  const nameTouched = useRef(false)
  const fieldId = useId()
  const mobile = useMobileExport()
  /* Closing the dialog cancels whatever is generating: the request is
     aborted, every await re-checks this flag and bails out silently, and the
     loading overlay is released right away through cancelSignal(). This
     replaces the locked close button, which trapped the user whenever a
     phone network stalled the export. */
  const cancelledRef = useRef(false)
  const abortRef = useRef(null)
  const cancelWaitersRef = useRef([])
  const cancelSignal = () => new Promise(resolve => { cancelWaitersRef.current.push(resolve) })
  const cancelExport = useCallback(() => {
    cancelledRef.current = true
    abortRef.current?.abort()
    cancelWaitersRef.current.splice(0).forEach(resolve => resolve())
  }, [])
  useEffect(() => {
    cancelledRef.current = false
    return cancelExport   // unmount by any route (tab change, navigation) cancels too
  }, [cancelExport])
  useEffect(() => () => { if (rendered?.url) URL.revokeObjectURL(rendered.url) }, [rendered])
  const handleClose = () => { cancelExport(); onClose() }
  useEffect(() => {
    let alive = true
    setOptionsState('loading')
    api.get(`/api/market/export-options?lang=${lang}`).then(d => {
      if (!alive) return
      if (!d.ok) { setOptionsState('failed'); return }
      setOptions(d)
      setOptionsState('ok')
      if (!nameTouched.current) setFileName(String(d.filename || '').replace(/\.pdf$/i, ''))
    })
    return () => { alive = false }
  }, [lang, optionsTry])
  const shareable = useMemo(() => canShareFiles('image/png'), [])
  const pdfShareable = useMemo(() => canShareFiles('application/pdf', 'probe.pdf'), [])
  // Only what is for sale right now goes on a file meant for strangers; the
  // server applies the same filter, this count is for the button and copy.
  // In select mode the caller has already split the selection.
  const activeCount = selection ? selection.ids.length : listings.filter(l => l.status === 'active').length
  const isPdf = format === 'pdf'

  function chooseFormat(next) {
    setFormat(next)
    try { localStorage.setItem(EXPORT_FORMAT_KEY, next) } catch { /* private mode: not remembered */ }
  }

  /* Run the export job. Progress shows inside the dialog (the button's
     spinner and its label), not under the full-screen loading overlay: the
     overlay sat on top of the dialog and made Close unreachable for as long as
     the server took. The wait ends with whichever comes first: the job
     finishing, the total time limit, or the user closing the dialog. A cancelled job never reports; a timed-out one
     says so instead of the generic failure, because the fix is different
     (wait for better signal, not "try again"). */
  async function runExport(job, { failKey }) {
    const limits = exportLimits()
    try {
      await Promise.race([withTimeout(job(limits), limits.total, 'export'), cancelSignal()])
    } catch (err) {
      if (cancelledRef.current) return
      if (err instanceof ExportRefused) setError(errText(err.data, t, failKey))
      else setError(t(err instanceof ExportTimeout ? 'market.export.exportTimedOut' : failKey))
    }
  }

  async function handleRender() {
    if (rendering) return
    setRendering(true)
    setError(null)
    try {
      await runExport(async (limits) => {
        const controller = new AbortController()
        abortRef.current = controller
        try {
          const file = await fetchExport(format, {
            lang, ids: selection?.ids,
            filename: requestedExportName(fileName),
            contacts: EXPORT_CONTACTS.filter(key => contacts[key] && options?.contacts?.[key]?.available),
          }, controller, limits.fetch)
          if (cancelledRef.current) return
          setRendered({ ...file, url: URL.createObjectURL(file.blob) })
        } finally {
          abortRef.current = null
        }
      }, isPdf
        ? { failKey: 'market.export.pdfFailed' }
        : { failKey: 'market.export.renderFailed' })
    } finally {
      setRendering(false)
    }
  }

  const failedSave = () => setError(t(rendered?.kind === 'pdf' ? 'market.export.pdfSaveFailed' : 'market.export.saveFailed'))
  function handleDownload() {
    if (!rendered) return
    try {
      forceDownload(URL.createObjectURL(rendered.blob), rendered.name)
    } catch {
      failedSave()
    }
  }
  /* Must run inside the tap handler: iOS only opens the share sheet from a
     user gesture. */
  function handleSaveShare() {
    if (!rendered) return
    return saveImage({
      url: rendered.url,
      filename: rendered.name,
      title: t('market.export.shareTitle'),
      text: t('market.export.shareText'),
      onError: failedSave,
    })
  }
  /* The document goes to the share sheet as a file. Dismissing the sheet is
     not an error; anything else points at Open, which always works. */
  async function handleSharePdf() {
    if (!rendered) return
    try {
      const file = new File([rendered.blob], rendered.name, { type: 'application/pdf' })
      await navigator.share({ files: [file], title: t('market.export.shareTitle') })
    } catch (err) {
      if (err?.name !== 'AbortError') failedSave()
    }
  }

  const done = rendered?.kind
  const readyHint = done === 'pdf'
    ? (mobile ? (pdfShareable ? 'market.export.pdfReadyHintShare' : 'market.export.pdfReadyHintOpen') : 'market.export.pdfReadyHintDownload')
    : ((mobile || shareable) ? 'market.export.imageReadyHint' : 'market.export.imageReadyHintDownload')
  const includeKey = selection
    ? (isPdf ? 'market.export.selectedIncludePdf' : 'market.export.selectedInclude')
    : (isPdf ? 'market.export.willIncludePdf' : 'market.export.willInclude')
  const openPdf = (cls) => (
    <a className={`btn ${cls} btn-sm`} href={rendered.url} target="_blank" rel="noopener" data-export-open>
      <i className="fas fa-arrow-up-right-from-square me-1" aria-hidden="true" />{t('market.export.openPdf')}
    </a>
  )

  return (
    <Modal onClose={handleClose} title={t('market.export.title')}>
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h6 className="modal-title fw-semibold" id={titleId}>
              <i className="fas fa-file-export me-2" aria-hidden="true" />{t('market.export.title')}
            </h6>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={handleClose} />
          </div>

          <div className="modal-body">
            {error && (
              <div className="alert alert-danger export-error" role="alert">{error}</div>
            )}
            {done === 'pdf' && (
              <div data-export-rendered-pdf>
                <ExportReady title={t('market.export.pdfReady')} hint={t(readyHint)} />
                <dl className="export-file">
                  <dt>{t('market.export.metaFile')}</dt><dd className="export-file__name">{rendered.name}</dd>
                  {rendered.count != null && <><dt>{t('market.export.metaCount')}</dt><dd className="tnum">{fmt.number(rendered.count)}</dd></>}
                  {rendered.pages != null && <><dt>{t('market.export.metaPages')}</dt><dd className="tnum">{fmt.number(rendered.pages)}</dd></>}
                  <dt>{t('market.export.metaSize')}</dt><dd className="tnum">{fileSize(rendered.blob.size, t)}</dd>
                </dl>
                {rendered.missing > 0 && (
                  <p className="export-missing" role="status" data-export-missing>
                    <i className="fas fa-triangle-exclamation me-1" aria-hidden="true" />
                    {t('market.export.photosMissing', { count: rendered.missing, n: fmt.number(rendered.missing) })}
                  </p>
                )}
              </div>
            )}
            {done === 'png' && (
              <div className="text-center">
                <ExportReady title={t('market.export.imageReady')} hint={t(readyHint)} />
                <img
                  src={rendered.url}
                  alt={t('market.export.renderedAlt')}
                  data-export-rendered
                  style={{ maxWidth: '100%', height: 'auto', border: '1px solid var(--border-soft)', borderRadius: 'var(--radius-md)' }}
                />
                {mobile && (
                  <p className="small mt-2 mb-0" style={{ color: 'var(--text-muted)' }}>
                    {t('market.export.holdToSave')}
                  </p>
                )}
              </div>
            )}
            {!done && (
              <div data-export-pending>
                <div className="export-format" role="radiogroup" aria-label={t('market.export.formatLabel')}>
                  {[['pdf', 'fa-file-lines', 'formatPdf', 'formatPdfHint'],
                    ['png', 'fa-image', 'formatImage', 'formatImageHint']].map(([value, icon, name, hint]) => (
                    <button key={value} type="button" role="radio" aria-checked={format === value}
                            className={`export-format__opt${format === value ? ' is-on' : ''}`}
                            disabled={rendering} onClick={() => chooseFormat(value)}>
                      <i className={`fas ${icon} export-format__icon`} aria-hidden="true" />
                      <span className="export-format__text">
                        <span className="export-format__name">{t(`market.export.${name}`)}</span>
                        <span className="export-format__hint">{t(`market.export.${hint}`)}</span>
                      </span>
                      <i className={`fas ${format === value ? 'fa-circle-check' : 'fa-circle'} export-format__mark`} aria-hidden="true" />
                    </button>
                  ))}
                </div>
                {isPdf && (
                  <div className="export-pdf-options" data-export-pdf-options>
                    <div className="export-field">
                      <label className="export-field__label" htmlFor={`${fieldId}-name`}>{t('market.export.fileNameLabel')}</label>
                      <div className="export-name">
                        <input id={`${fieldId}-name`} type="text" className="form-control form-control-sm export-name__input"
                               value={fileName} maxLength={120} disabled={rendering} autoComplete="off" spellCheck={false}
                               aria-describedby={`${fieldId}-name-hint`} data-export-filename
                               onChange={e => { nameTouched.current = true; setFileName(cleanExportName(e.target.value)) }} />
                        <span className="export-name__ext" aria-hidden="true">{PDF_EXT}</span>
                      </div>
                      <p className="export-field__hint" id={`${fieldId}-name-hint`}>{t('market.export.fileNameHint')}</p>
                    </div>
                    <fieldset className="export-field export-contacts" disabled={rendering}
                              aria-describedby={`${fieldId}-contacts-hint`} data-export-options-state={optionsState}>
                      <legend className="export-field__label">{t('market.export.contactsLabel')}</legend>
                      <p className="export-field__hint" id={`${fieldId}-contacts-hint`}>{t('market.export.contactsHint')}</p>
                      {EXPORT_CONTACTS.map(key => {
                        const info = options?.contacts?.[key]
                        const available = !!info?.available
                        return (
                          <div className="form-check export-contacts__row" key={key}>
                            <input type="checkbox" className="form-check-input" id={`${fieldId}-${key}`}
                                   checked={available && contacts[key]} disabled={!available} data-export-contact={key}
                                   onChange={e => setContacts(prev => ({ ...prev, [key]: e.target.checked }))} />
                            <label className="form-check-label" htmlFor={`${fieldId}-${key}`}>
                              <span className="export-contacts__name">{t(`market.export.contact.${key}`)}</span>
                              <span className={`export-contacts__value${available ? '' : ' is-empty'}`}>
                                {available ? info.value
                                  : optionsState === 'ok' ? t('market.export.contactEmpty')
                                  : optionsState === 'loading' ? t('market.export.contactsLoading') : ''}
                              </span>
                            </label>
                          </div>
                        )
                      })}
                      {optionsState === 'failed' && (
                        <p className="export-field__hint" role="status" data-export-options-failed>
                          {t('market.export.contactsFailed')}{' '}
                          <button type="button" className="btn btn-link btn-sm p-0 align-baseline"
                                  onClick={() => setOptionsTry(n => n + 1)}>{t('market.export.contactsRetry')}</button>
                        </p>
                      )}
                      {optionsState === 'ok' && options && EXPORT_CONTACTS.some(key => !options.contacts?.[key]?.available) && (
                        <p className="export-field__hint" data-export-contacts-where>
                          {t('market.export.contactsWhere')}{' '}
                          <Link to="/profile" onClick={handleClose}>{t('market.export.contactsOpenProfile')}</Link>
                        </p>
                      )}
                    </fieldset>
                  </div>
                )}
                <p className="export-count" data-export-count>
                  {activeCount === 0
                    ? t(selection ? 'market.export.noneActiveSelected' : 'market.export.noneActive')
                    : t(includeKey, { count: activeCount, n: fmt.number(activeCount) })}
                  {selection?.skipped > 0 && (
                    <span className="export-count__skip">
                      {' '}{t('market.export.selectedSkipped', { count: selection.skipped, n: fmt.number(selection.skipped) })}
                    </span>
                  )}
                </p>
              </div>
            )}
          </div>

          {/* One row, never wrapped: Close, then the save actions this device
              can honour. Image: phones get Save / Share alone; a desktop that
              can share files gets an outline Download beside the green Share;
              a desktop that cannot gets a green Download. PDF: a phone gets
              the system share when it takes PDF files (Open beside it),
              otherwise Open alone; a desktop gets Open and a green Download. */}
          <div className="modal-footer export-footer">
            <button type="button" className="btn btn-outline-secondary btn-sm" onClick={handleClose}>{t('common.close')}</button>
            {done === 'pdf' && (mobile ? (
              pdfShareable ? (
                <>
                  {openPdf('btn-outline-secondary')}
                  <button type="button" className="btn btn-success btn-sm" onClick={handleSharePdf}>
                    <i className="fas fa-share-nodes me-1" aria-hidden="true" />{t('market.export.sharePdf')}
                  </button>
                </>
              ) : openPdf('btn-success')
            ) : (
              <>
                {openPdf('btn-outline-secondary')}
                <button type="button" className="btn btn-success btn-sm" onClick={handleDownload}>
                  <i className="fas fa-download me-1" aria-hidden="true" />{t('market.export.downloadPdf')}
                </button>
              </>
            ))}
            {done === 'png' && (
              <>
                {!mobile && shareable && (
                  <button type="button" className="btn btn-outline-secondary btn-sm" onClick={handleDownload}>
                    <i className="fas fa-download me-1" aria-hidden="true" />{t('market.export.downloadImage')}
                  </button>
                )}
                {(mobile || shareable) ? (
                  <button type="button" className="btn btn-success btn-sm" onClick={handleSaveShare}>
                    <i className={`fas ${isStandalone() ? 'fa-image' : 'fa-share-nodes'} me-1`} aria-hidden="true" />
                    {t('market.export.saveShareImage')}
                  </button>
                ) : (
                  <button type="button" className="btn btn-success btn-sm" onClick={handleDownload}>
                    <i className="fas fa-download me-1" aria-hidden="true" />{t('market.export.downloadImage')}
                  </button>
                )}
              </>
            )}
            {!done && (
              <button type="button" className="btn btn-primary btn-sm" onClick={handleRender} disabled={rendering || activeCount === 0}>
                {rendering
                  ? <><span className="spinner-border spinner-border-sm me-1" aria-hidden="true" /><span role="status">{t(isPdf ? 'market.export.generatingPdf' : 'market.export.generating')}</span></>
                  : <><i className="fas fa-wand-magic-sparkles me-1" aria-hidden="true" />{t(isPdf ? 'market.export.createPdf' : 'market.export.create')}</>
                }
              </button>
            )}
          </div>
        </>
      )}
    </Modal>
  )
}

// ── Main Component ────────────────────────────────────────────────────────────
function detailSearchFor(tab, qs) {
  const params = new URLSearchParams(qs)
  const source = tab === 'mylistings' || tab === 'profile' ? 'profile'
    : tab === 'browse' ? (params.get('q') ? 'search' : 'category') : 'other'
  params.set('from', source)
  return `?${params.toString()}`
}

// ── First-use Onboarding Guide ───────────────────────────────────────────────
function OnboardingModal({ onClose }) {
  const { t, fmt } = useI18n()
  const steps = [
    { icon: 'fa-store',        title: t('market.browse.stepBrowse'),    desc: t('market.browse.stepBrowseHint') },
    { icon: 'fa-comment-dots', title: t('market.browse.stepContact'),  desc: t('market.browse.stepContactHint') },
    { icon: 'fa-handshake',    title: t('market.browse.stepMeet'),             desc: t('market.browse.stepMeetHint') },
  ]
  return (
    <Modal onClose={onClose} title={t('market.browse.howTitle')} size="modal-sm">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}>
              <i className="fas fa-circle-info me-2" aria-hidden="true" />{t('market.browse.howTitle')}
            </h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body py-3">
            <ol className="list-unstyled mb-0" style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
              {steps.map((s, i) => (
                <li key={i} style={{ display: 'flex', alignItems: 'flex-start', gap: 12 }}>
                  <span style={{
                    flexShrink: 0, width: 36, height: 36, borderRadius: '50%',
                    background: 'var(--accent-soft)',
                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                    color: 'var(--accent-text)', fontWeight: 700, fontSize: '.9rem',
                  }}>
                    {fmt.number(i + 1)}
                  </span>
                  <div>
                    <div style={{ fontWeight: 600, fontSize: '.95rem' }}>
                      <i className={`fas ${s.icon} me-1`} aria-hidden="true" />{s.title}
                    </div>
                    <div style={{ fontSize: '.85rem', color: 'var(--text-secondary)', marginTop: 2 }}>{s.desc}</div>
                  </div>
                </li>
              ))}
            </ol>
          </div>
          <div className="modal-footer">
            <button className="btn btn-primary w-100" onClick={onClose}>{t('market.browse.startBrowsing')}</button>
          </div>
        </>
      )}
    </Modal>
  )
}

export default function Market() {
  usePageTitle('nav.market')
  const { t, lang, fmt } = useI18n()
  const { withLoading } = useLoading()
  const { user, requireAuth } = useAuth()
  const isAdmin    = user ? ['horizon', 'admin'].includes(user.role) : false
  const isHorizon  = user?.role === 'horizon'
  const navigate   = useNavigate()
  const location   = useLocation()
  const { clearMarketNew, refreshPendingReviews: refreshPendingReviewsGlobal } = useNotifications() || {}

  // Entering /market in any state (browse, wanted, deep-link detail, etc.)
  // means the viewer has now seen what is new, so clear the sidebar dot and
  // advance the stored "seen" timestamp.
  useEffect(() => {
    if (!user) return
    if (typeof clearMarketNew === 'function') clearMarketNew()
  }, [user, clearMarketNew])
  const { listingId, sellerUsername } = useParams()
  const [searchParams, setSearchParams] = useSearchParams()
  const formErrId = useId()

  const [categories, setCategories] = useState(FALLBACK_CATEGORIES)
  const [listings, setListings]     = useState([])
  const [myListings, setMy]         = useState([])
  const [mineStatus, setMineStatus] = useState('all')
  // Date order inside each status group. Deliberately not persisted: the
  // owner comes back to "what is new", not to last week's choice.
  const [mineSort, setMineSort]     = useState(MINE_SORT_DEFAULT)
  const [mineFilterOpen, setMineFilterOpen] = useState(false)
  const mineSheetRef = useRef(null)
  const [filterOpen, setFilterOpen] = useState(false)
  const [myFunnels, setMyFunnels]   = useState({})
  // Survives closing/reopening the modal while this Market page stays mounted.
  const clickedListings = useRef(new Set())
  const [loading, setLoading]       = useState(false)
  const [browseHasMore, setBrowseHasMore] = useState(false)
  const [browseLoadingMore, setBrowseLoadingMore] = useState(false)
  const [browseTotal, setBrowseTotal] = useState(null)
  const [form, setForm]             = useState(EMPTY_FORM)
  const [fieldErrors, setFieldErrors] = useState({})
  const [images, setImages]         = useState([])
  const [previews, setPreviews]     = useState([])
  const [submitting, setSub]        = useState(false)
  const [autofilling, setAutofilling] = useState(false)
  const [autofillHint, setAutofillHint] = useState('')
  const [toast, showToast]          = useToast()
  const [friendsMap, setFriendsMap] = useState({})
  const [editListing, setEditListing]       = useState(null)
  const [detailListing, setDetailListing]   = useState(null)
  const [offerListing, setOfferListing] = useState(null)
  const [buyerOffers, setBuyerOffers] = useState([])
  const [offersError, setOffersError] = useState('')
  const [offerNow, setOfferNow] = useState(Date.now)
  const [withdrawBusy, setWithdrawBusy] = useState(null)
  const [sellerInfo, setSellerInfo]         = useState(null)
  const [sellerListings, setSellerListings] = useState([])
  const [sellerLoading, setSellerLoading]   = useState(false)
  const [showExport, setShowExport]   = useState(false)
  // null = every active listing; {ids, skipped} = the picks from select mode.
  const [exportSelection, setExportSelection] = useState(null)
  const [pendingDelete, setPendingDelete] = useState(null)
  const [deleting, setDeleting]       = useState(false)
  const [soldPicker, setSoldPicker]   = useState(null)
  const [soldSaving, setSoldSaving]   = useState(false)
  const [reviewDeal,  setReviewDeal]  = useState(null)   // deal awaiting seller review right after mark sold
  const [pendingReviews, setPendingReviews] = useState([])  // all deals pending our review
  const [pendingRateFor, setPendingRateFor] = useState(null)  // pending deal being rated from the banner
  const [exportingBoards, setExportingBoards] = useState(false)
  const [showBoardsRange, setShowBoardsRange] = useState(false)

  /* Horizon only: every active listing drawn as one board per category and
     zipped on the server (GET /api/market/admin/export-collection, see
     Backend/Service/export_collection.py). Fetched with the session cookie,
     saved through the same anchor download the share card uses; the outcome
     is a toast because there is nothing to preview before saving a ZIP. */
  const exportBoards = async (range) => {
    if (exportingBoards) return
    setExportingBoards(true)
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), 60_000)
    try {
      const query = new URLSearchParams({ lang, ...range })
      const res = await fetch(`/api/market/admin/export-collection?${query}`, {
        credentials: 'include', signal: controller.signal, cache: 'no-store',
      })
      if (!res.ok) {
        let body = null
        try { body = await res.json() } catch { /* not JSON: generic message */ }
        showToast(errText(body, t, 'market.mine.boardsFailed'), 'danger')
        return
      }
      const blob = await res.blob()
      // A 200 that is not a ZIP (a proxy's HTML page, a JSON body) must not
      // be saved as market-<date>.zip.
      if (blob.type !== 'application/zip') throw new Error(`export-collection ${blob.type || 'no type'}`)
      const name = /filename="([^"]+)"/.exec(res.headers.get('Content-Disposition') || '')?.[1]
      forceDownload(URL.createObjectURL(blob), name || `market-${isoDay()}.zip`)
      showToast(t('market.mine.boardsDownloaded'))
    } catch {
      showToast(t('market.mine.boardsFailed'), 'danger')
    } finally {
      clearTimeout(timer)
      setExportingBoards(false)
      // Market's inline toast must be visible after either success or failure.
      setShowBoardsRange(false)
    }
  }
  // My Listings multi-select. `selectMode` flips the grid into toggle-only
  // cards; `selectedIds` is the live set; `bulkBusy` names the in-flight
  // action so the bar can disable its buttons; `pendingBulkDelete` opens the
  // same confirm dialog single delete uses.
  const [selectMode, setSelectMode]   = useState(false)
  const [selectedIds, setSelectedIds] = useState(() => new Set())
  const [bulkBusy, setBulkBusy]       = useState(null)
  const [pendingBulkDelete, setPendingBulkDelete] = useState(false)
  const [highlightId, setHighlightId] = useState(null)
  // Bumped after any mutation so an open detail overlay re-fetches its listing.
  const [refreshTick, setRefreshTick] = useState(0)
  /* Opens only from the How-it-works button. It used to auto-open on a
     guest's first visit, which met a stranger with a modal before they had
     seen a single listing — the browse grid has to speak for itself. */
  const [showOnboarding, setShowOnboarding] = useState(false)

  const dismissOnboarding = () => {
    localStorage.setItem('market_onboarding_seen', '1')
    setShowOnboarding(false)
  }

  const fileRef  = useRef()
  const titleRef = useRef()
  const descRef  = useRef()
  const priceRef = useRef()

  // ── URL is the source of truth for tab and filters ──────────────────────────
  // A guest cannot own listings or create them, so a pasted ?tab=mylistings or
  // ?tab=create falls back to Browse rather than rendering a blank panel.
  const rawTab         = searchParams.get('tab') || 'browse'
  // Wanted is public-browsable; mylistings / create / meetup are owner-only.
  const tab            = (!user && (rawTab === 'mylistings' || rawTab === 'create' || rawTab === 'meetup')) ? 'browse' : rawTab
  const searchQuery    = searchParams.get('q') || ''
  // Browse filters: one schema (category / condition / delivery / just
  // listed) read from and written to the query string. `cond=new` is now
  // one member of a list, so old links still mean "brand new only".
  const filterSchema = useMemo(() => marketBrowseSchema({ t, lang, categories }), [t, lang, categories])
  const filters = useMemo(() => fromParams(filterSchema, k => searchParams.get(k)), [filterSchema, searchParams])
  const filterCount = countActive(filterSchema, filters)

  const patchParams = useCallback((patch, opts = {}) => {
    setSearchParams(prev => {
      const next = new URLSearchParams(prev)
      Object.entries(patch).forEach(([k, v]) => {
        if (v === '' || v == null) next.delete(k)
        else next.set(k, v)
      })
      return next
    }, { replace: opts.replace ?? true })
  }, [setSearchParams])

  const setTab = useCallback((key) => patchParams({ tab: key === 'browse' ? '' : key }, { replace: false }), [patchParams])
  const setSearchQuery = useCallback((q) => patchParams({ q }), [patchParams])

  const tabRef = useRef(tab)
  useEffect(() => { tabRef.current = tab }, [tab])
  // An open filter sheet belongs to Browse; leaving the tab closes it so it
  // does not pop back up when the reader returns.
  useEffect(() => { setFilterOpen(false) }, [tab])

  // `label` is the one-language display name for the current `lang`;
  // a slug the server no longer knows shows as itself.
  const categoryLabel = useCallback((slug) => {
    const c = categories.find(x => x.slug === slug)
    return c ? { ...c, label: categoryName(c, lang, t) } : { slug, label: slug, icon: 'fa-tag' }
  }, [categories, lang, t])

  const pendingBuyerOffers = useMemo(() => groupOffers(buyerOffers, offerNow).pending, [buyerOffers, offerNow])
  const pendingOfferTotal = myListings.reduce((n, l) => n + (Number(l.pending_offer_count) || 0), 0)

  useEffect(() => {
    let cancelled = false
    setBuyerOffers([])
    setMy([])
    setOffersError('')
    if (user && tabRef.current !== 'mylistings') api.get('/api/market/my').then(d => {
      if (!cancelled && d.ok) setMy(enrichWithIcon(d.listings || [], categories))
    })
    if (user) api.get('/api/market/offers/mine?role=buyer').then(d => {
      if (cancelled) return
      if (d.ok) setBuyerOffers(d.offers || [])
      else setOffersError(errText(d, t, 'market.offer.loadFailed'))
    })
    return () => { cancelled = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [user?.username])

  useEffect(() => {
    const tick = () => setOfferNow(Date.now())
    const timer = setInterval(tick, 30_000)
    document.addEventListener('visibilitychange', tick)
    return () => { clearInterval(timer); document.removeEventListener('visibilitychange', tick) }
  }, [])

  async function refreshBuyerOffers() {
    if (!user) return
    const d = await api.get('/api/market/offers/mine?role=buyer')
    if (d.ok) { setBuyerOffers(d.offers || []); setOffersError('') }
    else setOffersError(errText(d, t, 'market.offer.loadFailed'))
  }

  function openOfferChat(listing) {
    const username = listing.seller_username || listing.seller
    const partner = friendsMap[username] || {
      username, display_name: listing.seller_display || listing.other_display || t('common.member'),
      avatar_url: listing.seller_avatar || listing.other_avatar || null,
    }
    navigate('/friends', { state: { openChat: partner } })
  }

  async function withdrawOffer(offer) {
    if (withdrawBusy) return
    setWithdrawBusy(offer.id)
    const d = await api.post(`/api/market/offers/${offer.id}/withdraw`)
    setWithdrawBusy(null)
    if (d.ok) showToast(t('market.offer.withdrawn'))
    else showToast(errText(d, t, 'market.offer.actionFailed'), 'danger')
    refreshBuyerOffers()
  }

  // ── Categories ──────────────────────────────────────────────────────────────
  useEffect(() => {
    api.get('/api/market/categories').then(d => {
      if (d.ok && d.categories?.length) {
        const cats = d.categories.map(c => ({
          slug: c.slug, label: c.label, label_zh: c.label_zh || '', icon: c.icon || 'fa-tag',
        }))
        setCategories(cats)
        setListings(prev => enrichWithIcon(prev, cats))
        setMy(prev => enrichWithIcon(prev, cats))
      }
    })
  }, [])

  // Filters are no longer wiped on every return to Browse — they live in the URL.
  useEffect(() => {
    if (tab === 'browse')     loadBrowse()
    if (tab === 'mylistings') { loadMine(); loadPendingReviews() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab])

  // On hard refresh with ?tab=mylistings, user is null on first render so
  // loadPendingReviews returns early. Re-run once user is available.
  useEffect(() => {
    if (!user) return
    if (tab === 'mylistings') loadPendingReviews()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [user])

  useEffect(() => {
    const onVisible = () => {
      if (document.visibilityState !== 'visible') return
      if (tabRef.current === 'browse')          loadBrowse()
      else if (tabRef.current === 'mylistings') loadMine()
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => document.removeEventListener('visibilitychange', onVisible)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function enrichWithIcon(list, cats) {
    const iconMap = Object.fromEntries((cats || []).map(c => [c.slug, c.icon || 'fa-tag']))
    return list.map(l => ({ ...l, category_icon: iconMap[l.category] || 'fa-tag' }))
  }

  const BROWSE_PAGE_SIZE = 100

  async function loadBrowse() {
    setLoading(true)
    /* A guest has no friends list on the server and must not trigger the 401
       prompt just by opening Market. The friends-map is a nicety (badges on
       the seller row), so an empty map is fine for signed-out browsing. */
    const [listRes, friendsRes] = await Promise.all([
      api.get(`/api/market/listings?limit=${BROWSE_PAGE_SIZE}&offset=0`),
      user ? api.get('/api/friends/list') : Promise.resolve({ ok: true, friends: [] }),
    ])

    const fMap = {}
    if (friendsRes.ok) friendsRes.friends.forEach(f => { fMap[f.username] = f })
    setFriendsMap(fMap)

    if (listRes.ok) {
      setListings(enrichWithIcon(listRes.listings, categories))
      setBrowseHasMore(!!listRes.has_more)
      setBrowseTotal(typeof listRes.total === 'number' ? listRes.total : null)
    }
    // A failed fetch used to fall through to "No listings yet. Be the first to
    // post!", making an outage look like an empty market.
    else showToast(t('market.browse.loadFailed'), 'danger')

    setLoading(false)
  }

  async function loadMoreBrowse() {
    if (browseLoadingMore || !browseHasMore) return
    setBrowseLoadingMore(true)
    const offset = listings.length
    const d = await api.get(`/api/market/listings?limit=${BROWSE_PAGE_SIZE}&offset=${offset}`)
    if (d.ok) {
      setListings(prev => {
        const seen = new Set(prev.map(l => l.id))
        const fresh = enrichWithIcon(d.listings, categories).filter(l => !seen.has(l.id))
        return [...prev, ...fresh]
      })
      setBrowseHasMore(!!d.has_more)
      setBrowseTotal(typeof d.total === 'number' ? d.total : browseTotal)
    } else {
      showToast(t('market.browse.loadMoreFailed'), 'danger')
    }
    setBrowseLoadingMore(false)
  }

  async function loadMine() {
    setLoading(true)
    const [d, funnelData] = await Promise.all([
      api.get('/api/market/my'),
      api.get('/api/market/my/funnel'),
    ])
    setMyFunnels(funnelData.ok ? funnelData.funnels : {})
    if (d.ok) {
      setMy(enrichWithIcon(d.listings, categories))
      const currentIds = new Set(d.listings.map(l => l.id))
      setSelectedIds(prev => new Set([...prev].filter(id => currentIds.has(id))))
    }
    else showToast(t('market.browse.loadMineFailed'), 'danger')
    setLoading(false)
  }

  async function loadPendingReviews() {
    if (!user) return
    const d = await api.get('/api/market/deals/pending')
    if (d.ok) setPendingReviews(d.deals || [])
  }

  // After any listing mutation, re-fetch the current tab and whatever overlay is open.
  async function reloadAfterMutation() {
    refreshBuyerOffers()
    if (tabRef.current === 'browse')          loadBrowse()
    else if (tabRef.current === 'mylistings') loadMine()
    setRefreshTick(t => t + 1)
  }

  // ── Route-driven overlays ───────────────────────────────────────────────────
  useEffect(() => {
    if (!listingId) { setDetailListing(null); return }
    let cancelled = false
    ;(async () => {
      const key = `viewed_${listingId}`
      const alreadyCounted = sessionStorage.getItem(key)
      // Always fetch so price and status are current; only count the first view.
      const d = await api.get(`/api/market/listings/${listingId}${alreadyCounted ? '?track=0' : ''}`)
      if (cancelled) return
      if (d.ok) {
        if (!alreadyCounted) sessionStorage.setItem(key, '1')
        setDetailListing(d.listing)
        setListings(prev => prev.map(l => l.id === listingId ? { ...l, view_count: d.listing.view_count } : l))
        setMy(prev => prev.map(l => l.id === listingId ? { ...l, view_count: d.listing.view_count } : l))
      } else if (d.status === 404) {
        setDetailListing({ id: listingId, status: 'removed' })
      } else {
        showToast(t('market.browse.loadDetailFailed'), 'danger')
        navigate(`/market${location.search}`, { replace: true })
      }
    })()
    return () => { cancelled = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [listingId, refreshTick])

  useEffect(() => {
    if (!sellerUsername) { setSellerInfo(null); setSellerListings([]); return }
    if (sellerUsername === user?.username) {
      navigate(`/market?tab=mylistings`, { replace: true })
      return
    }
    let cancelled = false
    ;(async () => {
      // Seed from whatever real identity we already hold, so the avatar and
      // display name never degrade to a grey initial on the way in.
      const known = friendsMap[sellerUsername]
      const fromListing = [...listings, ...myListings].find(l => l.seller_username === sellerUsername)
      setSellerInfo(known ?? {
        username: sellerUsername,
        display_name: fromListing?.seller_display || sellerUsername,
        avatar_url: fromListing?.seller_avatar || null,
      })
      setSellerLoading(true)
      const [profileRes, listRes] = await Promise.all([
        api.get(`/api/auth/users/${sellerUsername}/public`),
        api.get(`/api/market/user/${sellerUsername}`),
      ])
      if (cancelled) return
      // Canonical profile wins, so Market, Friends and /u/:username agree.
      if (profileRes.ok && profileRes.user) {
        setSellerInfo(prev => ({ ...prev, ...profileRes.user, username: sellerUsername }))
      }
      if (listRes.ok) setSellerListings(enrichWithIcon(listRes.listings, categories))
      setSellerLoading(false)
    })()
    return () => { cancelled = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sellerUsername])

  // ── Navigation helpers ──────────────────────────────────────────────────────
  const openDetail   = (id, context = tab) => navigate(`/market/l/${id}${detailSearchFor(context, location.search)}`)
  const openSeller   = (username) => navigate(`/market/u/${username}${location.search}`)
  const closeOverlay = () => navigate(`/market${location.search}`)

  const shareUrlFor = (id) => `${window.location.origin}/market/l/${id}`

  async function handleCopyLink(url) {
    try {
      await navigator.clipboard.writeText(url)
      showToast(t('market.detail.linkCopied'))
    } catch {
      showToast(url, 'info')
    }
  }

  // ── Images ──────────────────────────────────────────────────────────────────
  function handleFileChange(e) {
    const incoming = Array.from(e.target.files)
    const incomingPreviews = incoming.map(f => URL.createObjectURL(f))

    setImages(prev => [...prev, ...incoming].slice(0, 3))
    setPreviews(prev => {
      const combined = [...prev, ...incomingPreviews]
      if (combined.length > 3) combined.slice(3).forEach(url => URL.revokeObjectURL(url))
      return combined.slice(0, 3)
    })
    if (fileRef.current) fileRef.current.value = ''
  }

  function removeImage(idx) {
    URL.revokeObjectURL(previews[idx])
    setImages(prev => prev.filter((_, i) => i !== idx))
    setPreviews(prev => prev.filter((_, i) => i !== idx))
  }

  // ── Create ──────────────────────────────────────────────────────────────────
  function validateForm() {
    const errs = {}
    if (!form.title.trim())       errs.title = t('market.form.errTitle')
    if (!form.description.trim()) errs.description = t('market.form.errDescription')
    if (!form.price || isNaN(form.price) || Number(form.price) < 0) {
      errs.price = t('market.form.errPrice')
    } else if (form.original_price && Number(form.original_price) > 0 &&
               Number(form.original_price) <= Number(form.price)) {
      // Otherwise the strikethrough silently vanishes with no explanation.
      errs.original_price = t('market.form.errOriginalPrice')
    }
    if (!form.pickup_available && !form.delivery_available) {
      errs.delivery = t('market.form.errDelivery')
    }
    return errs
  }

  // Fill the title / description / category by having the AI read the first
  // uploaded photo. The seller still owns every field — this is a typist.
  // No photos → the button stays clickable so we can say why in place,
  // instead of a disabled control that never explains itself.
  async function handleAutofill() {
    if (autofilling) return
    const file = images[0]
    if (!file) {
      setAutofillHint(t('market.form.autofillNeedPhoto'))
      window.setTimeout(() => setAutofillHint(''), 4000)
      return
    }
    setAutofillHint('')
    setAutofilling(true)
    try {
      const fd = new FormData()
      fd.append('image', file)
      const d = await api.upload('/api/market/autofill', fd)
      if (!d.ok) {
        showToast(errText(d, t, 'market.form.autofillFailed'), 'danger')
        return
      }
      const draft = d.draft || {}
      // Patch only the fields the model actually produced; keep whatever the
      // seller already typed otherwise. A blank reply does not nuke the form.
      setForm(f => ({
        ...f,
        title:       draft.title       ? draft.title       : f.title,
        description: draft.description ? draft.description : f.description,
        category:    draft.category    ? draft.category    : f.category,
      }))
      const parts = []
      if (draft.title)       parts.push(t('market.form.title'))
      if (draft.description) parts.push(t('market.form.description'))
      if (draft.category)    parts.push(t('market.form.category'))
      const low  = draft.price_hint_low
      const high = draft.price_hint_high
      let msg = parts.length
        ? t('market.form.autofillFilled', { fields: parts.join(t('common.listSep')) })
        : t('market.form.autofillFailed')
      if (low != null || high != null) {
        const range = (low != null && high != null && low !== high)
          ? `${fmt.money(low)}–${fmt.money(high)}`
          : fmt.money(low ?? high)
        msg += t('market.form.priceHint', { range })
      }
      showToast(msg, parts.length ? 'success' : 'danger')
    } catch (_) {
      showToast(t('common.networkRetry'), 'danger')
    } finally {
      setAutofilling(false)
    }
  }

  async function handleCreate(e) {
    e.preventDefault()
    if (submitting) return
    const errs = validateForm()
    setFieldErrors(errs)

    if (Object.keys(errs).length > 0) {
      // A toast alone fires off-screen when the submit button is at the bottom
      // of a scrolled phone form — take the user to the field instead.
      const first = errs.title ? titleRef : errs.description ? descRef : priceRef
      first.current?.scrollIntoView({ behavior: 'smooth', block: 'center' })
      first.current?.focus({ preventScroll: true })
      showToast(t('market.form.checkHighlighted'), 'danger')
      return
    }

    setSub(true)
    const fd = new FormData()
    Object.entries(form).forEach(([k, v]) => fd.append(k, v))
    images.forEach(img => fd.append('images', img))

    const d = await withLoading(api.upload('/api/market/listings', fd), { label: t('market.form.postingLabel') })
    setSub(false)

    if (d.ok) {
      showToast(t('market.form.posted'))
      setForm(EMPTY_FORM)
      setFieldErrors({})
      previews.forEach(url => URL.revokeObjectURL(url))
      setImages([])
      setPreviews([])
      if (fileRef.current) fileRef.current.value = ''
      // Browse hides your own listings, so landing there after posting showed
      // the seller a market without the thing they had just posted.
      setHighlightId(d.listing?.id || null)
      setTab('mylistings')
    } else {
      showToast(errText(d, t, 'market.form.postFailed'), 'danger')
    }
  }

  useEffect(() => {
    if (!highlightId) return
    const t = setTimeout(() => setHighlightId(null), 2600)
    return () => clearTimeout(t)
  }, [highlightId])

  // ── Listing mutations ───────────────────────────────────────────────────────
  async function handleSold(id) {
    // Open the buyer picker first so the seller can start a rateable deal.
    const res = await api.get(`/api/market/listings/${id}/buyers`)
    const candidates = res.ok ? (res.buyers || []) : []
    const local = [...myListings, ...listings].find(l => l.id === id)
    const reservedFor = (res.ok && res.reserved_for) || local?.reserved_for || null
    setSoldPicker({ listingId: id, candidates, reservedFor })
  }

  async function confirmSold(buyerUsername) {
    if (!soldPicker) return
    setSoldSaving(true)
    // Always name the buyer explicitly (null = skip). The backend falls back
    // to reserved_for only when the key is absent, so Skip here really skips.
    const body = { buyer: buyerUsername || null }
    const d = await api.post(`/api/market/listings/${soldPicker.listingId}/sold`, body)
    setSoldSaving(false)
    if (d.ok) {
      const deal = d.deal
      setSoldPicker(null)
      reloadAfterMutation()
      if (deal && buyerUsername) {
        // Prompt the seller to review the buyer right now.
        const buyerInfo = soldPicker.candidates?.find(c => c.username === buyerUsername)
        const listing = [...myListings, ...listings].find(l => l.id === deal.listing_id)
        setReviewDeal({
          id: deal.id,
          listing_title: listing?.title || null,
          my_role: 'seller',
          counterpart: {
            username: buyerUsername,
            display_name: buyerInfo?.display_name || buyerUsername,
            avatar_url: buyerInfo?.avatar_url || null,
          },
        })
        loadPendingReviews()
      } else {
        showToast(t('market.mine.markedSold'))
      }
    } else {
      showToast(errText(d, t, 'market.mine.updateFailed'), 'danger')
    }
  }

  async function submitMarketReview(payload) {
    if (!reviewDeal) return t('market.review.noDeal')
    const r = await api.post(`/api/market/deals/${reviewDeal.id}/review`, payload)
    if (r.ok) {
      setReviewDeal(null)
      loadPendingReviews()
      refreshPendingReviewsGlobal?.()
      showToast(t('market.review.submitted'))
      return true
    }
    return errText(r, t, 'market.review.submitFailed')
  }

  async function submitPendingReview(payload) {
    if (!pendingRateFor) return t('market.review.noDeal')
    const r = await api.post(`/api/market/deals/${pendingRateFor.id}/review`, payload)
    if (r.ok) {
      setPendingRateFor(null)
      loadPendingReviews()
      refreshPendingReviewsGlobal?.()
      showToast(t('market.review.submitted'))
      return true
    }
    return errText(r, t, 'market.review.submitFailed')
  }

  async function handleRestore(id) {
    const d = await api.post(`/api/market/listings/${id}/restore`)
    if (d.ok) { showToast(t('market.mine.restored')); reloadAfterMutation() }
    else showToast(errText(d, t, 'market.mine.restoreFailed'), 'danger')
  }

  async function handleEditSave(id, fields) {
    const d = await withLoading(api.put(`/api/market/listings/${id}`, fields), { label: t('market.form.savingLabel') })
    if (d.ok) { showToast(t('market.form.updated')); setEditListing(null); reloadAfterMutation() }
    else showToast(errText(d, t, 'market.form.saveFailed'), 'danger')
  }

  // Photo edits return the whole listing; patch it into the grid, the open
  // detail and the modal's own prop so every surface shows the new set at
  // once. No refetch: the row itself (id, views, status) did not change.
  function applyEditedListing(updated) {
    const row = enrichWithIcon([updated], categories)[0]
    patchListingLocal(row)
    setEditListing(prev => prev && prev.id === row.id ? { ...prev, ...row } : prev)
  }

  async function handleAddImages(id, files) {
    const fd = new FormData()
    files.forEach(f => fd.append('images', f))
    const d = await api.upload(`/api/market/listings/${id}/images`, fd)
    if (d.ok && d.listing) { applyEditedListing(d.listing); showToast(t('market.form.photosAdded')) }
    return d
  }

  async function handleRemoveImage(id, imageId) {
    const d = await api.delete(`/api/market/listings/${id}/images/${imageId}`)
    if (d.ok && d.listing) { applyEditedListing(d.listing); showToast(t('market.form.photoRemoved')) }
    return d
  }

  async function confirmDelete() {
    if (!pendingDelete) return
    setDeleting(true)
    const d = await api.delete(`/api/market/listings/${pendingDelete.id}`)
    setDeleting(false)
    setPendingDelete(null)
    if (d.ok) {
      showToast(t('market.mine.deleted'))
      if (listingId === pendingDelete.id) navigate(`/market${location.search}`, { replace: true })
      reloadAfterMutation()
    } else {
      showToast(errText(d, t, 'market.mine.deleteFailed'), 'danger')
    }
  }

  // ── Reserved toggle (seller-controlled) ─────────────────────────────────────
  async function reserveListing(listing) {
    const d = await api.put(`/api/market/listings/${listing.id}/reserve`)
    if (d.ok) { showToast(t('market.mine.reserved')); reloadAfterMutation() }
    else showToast(errText(d, t, 'market.mine.reserveFailed'), 'danger')
  }

  async function unreserveListing(listing) {
    const d = await api.put(`/api/market/listings/${listing.id}/unreserve`)
    if (d.ok) { showToast(t('market.mine.unreserved')); reloadAfterMutation() }
    else showToast(errText(d, t, 'market.mine.unreserveFailed'), 'danger')
  }

  // ── Pause / relist (seller-controlled) ──────────────────────────────────────
  // Patch the row in place first so the badge and buttons flip without a
  // round trip, then re-fetch so counts and ordering catch up.
  function patchListingLocal(updated) {
    setListings(prev => prev.map(l => l.id === updated.id ? { ...l, ...updated } : l))
    setMy(prev => prev.map(l => l.id === updated.id ? { ...l, ...updated } : l))
    setDetailListing(prev => prev && prev.id === updated.id ? { ...prev, ...updated } : prev)
  }

  async function pauseListing(listing) {
    const d = await api.post(`/api/market/listings/${listing.id}/pause`)
    if (d.ok) {
      patchListingLocal(d.listing || { id: listing.id, status: 'paused' })
      showToast(t('market.mine.paused'))
      reloadAfterMutation()
    } else showToast(errText(d, t, 'market.mine.pauseFailed'), 'danger')
  }

  async function unpauseListing(listing) {
    const d = await api.post(`/api/market/listings/${listing.id}/unpause`)
    if (d.ok) {
      patchListingLocal(d.listing || { id: listing.id, status: 'active' })
      showToast(t('market.mine.relisted'))
      reloadAfterMutation()
    } else showToast(errText(d, t, 'market.mine.relistFailed'), 'danger')
  }

  // ── Multi-select + bulk actions (My Listings) ───────────────────────────────
  function exitSelectMode() {
    setSelectMode(false)
    setSelectedIds(new Set())
    setPendingBulkDelete(false)
  }

  // Leaving My Listings (tab change, log-out) drops the selection: a stale
  // set of ids from a previous visit must never drive a bulk delete.
  useEffect(() => { exitSelectMode() }, [tab])

  function toggleSelected(listing) {
    setSelectedIds(prev => {
      const next = new Set(prev)
      if (next.has(listing.id)) next.delete(listing.id)
      else next.add(listing.id)
      return next
    })
  }

  const selectedListings = useMemo(
    () => myListings.filter(l => selectedIds.has(l.id)), [myListings, selectedIds])
  // Which of the selection each action would actually touch; the bar greys a
  // button out when its count is zero. Mirrors the server's rules (active ->
  // paused, paused -> active, reserved and sold are skipped) so the user sees
  // the outcome before the round trip, and the server still has the final say.
  const bulkCounts = useMemo(() => ({
    pause:   selectedListings.filter(l => l.status === 'active').length,
    export:  selectedListings.filter(l => l.status === 'active').length,
    unpause: selectedListings.filter(l => l.status === 'paused').length,
    delete:  selectedListings.length,
  }), [selectedListings])

  // Why a row was skipped, by the server's status word. Known listing
  // statuses reuse the status enum; `not_found` means it is not ours.
  function skipStatusLabel(status) {
    if (status === 'not_found') return t('market.bulk.notYours')
    if (LISTING_STATUS_CODES.includes(status) && status !== 'all') return enumLabel(t, 'status', status)
    return t('market.bulk.other')
  }
  // Export selected: the same dialog as Export, narrowed to the active picks.
  // The rest of the selection is counted so the dialog can say it is left out.
  function exportSelected() {
    const ids = selectedListings.filter(l => l.status === 'active').map(l => l.id)
    if (!ids.length) return
    setExportSelection({ ids, skipped: selectedListings.length - ids.length })
    setShowExport(true)
  }
  function bulkSummary(action, doneCount, skipped) {
    const v = { count: doneCount, n: fmt.number(doneCount) }
    let msg = action === 'pause'   ? t('market.bulk.paused', v)
            : action === 'unpause' ? t('market.bulk.relisted', v)
            :                        t('market.bulk.deleted', v)
    if (skipped.length) {
      const byStatus = {}
      skipped.forEach(s => { const k = s.status || 'other'; byStatus[k] = (byStatus[k] || 0) + 1 })
      const parts = Object.entries(byStatus)
        .map(([k, n]) => t('market.bulk.skipPart', { n: fmt.number(n), status: skipStatusLabel(k) }))
      msg += t('market.bulk.skipped', { n: fmt.number(skipped.length), parts: parts.join(t('common.listSep')) })
    }
    return msg + '.'
  }

  async function runBulk(action) {
    const ids = selectedListings.map(l => l.id)
    if (!ids.length || bulkBusy) return
    setBulkBusy(action)
    const label = { pause: t('market.bulk.pausing'), unpause: t('market.bulk.relisting'), delete: t('market.bulk.deleting') }[action]
    const d = await withLoading(api.post('/api/market/listings/bulk', { action, ids }), { label })
    setBulkBusy(null)
    setPendingBulkDelete(false)
    if (d.error && !Array.isArray(d.ok)) {
      showToast(errText(d, t, 'market.bulk.failed'), 'danger')
      return
    }
    const done    = Array.isArray(d.done) ? d.done : (Array.isArray(d.ok) ? d.ok : [])
    const skipped = d.skipped || []
    // Patch locally first so the grid reflects the result before the refetch.
    if (action === 'delete') {
      setSelectedIds(new Set())
      const gone = new Set(done)
      setMy(prev => prev.filter(l => !gone.has(l.id)))
      setListings(prev => prev.filter(l => !gone.has(l.id)))
      if (listingId && gone.has(listingId)) navigate(`/market${location.search}`, { replace: true })
    } else {
      const rows = d.listings || done.map(id => ({ id, status: action === 'pause' ? 'paused' : 'active' }))
      rows.forEach(patchListingLocal)
    }
    showToast(bulkSummary(action, done.length, skipped), skipped.length && !done.length ? 'danger' : 'success')
    exitSelectMode()
    reloadAfterMutation()
  }

  async function handleReachOut(listing, sellerName) {
    /* A guest used to be bounced by the PrivateRoute redirect on /friends,
       landing on a login page with no explanation. Ask here instead, naming
       the action, so the sign-up prompt reads as an answer to the tap. */
    if (!requireAuth(t('market.card.messageSeller'))) return
    const username = sellerName ?? listing?.seller_username
    let chatPartner = friendsMap[username]
    if (!chatPartner) {
      if (listing && listing.seller_display) {
        chatPartner = {
          username,
          display_name: listing.seller_display || t('common.member'),
          avatar_url:   listing.seller_avatar  || null,
        }
      } else if (sellerInfo && sellerInfo.username === username) {
        chatPartner = { ...sellerInfo }
      } else {
        chatPartner = { username, display_name: username, avatar_url: null }
      }
    }

    // When the buyer came from a specific listing, hand the Friends page a
    // draft reference to the item. Friends.jsx renders a card above the
    // composer so the buyer can preview or cancel before anything is sent;
    // the API call only happens when the user actually hits send. Previously
    // this POSTed right here, so closing the chat without saying anything
    // still left a bubble behind — users complained about that.
    const openChatState = { openChat: chatPartner }
    if (listing?.id && user && listing.seller_username !== user.username) {
      // The draft card already carries the title and price; leave text optional.
      openChatState.interestDraft = {
        listingId:  listing.id,
        title:      listing.title,
        price:      listing.price,
        imageUrl:   listing.images?.[0]?.url || listing.image_url || null,
        category:   listing.category,
        prefill:    '',
      }
    }
    navigate('/friends', { state: openChatState })
  }

  // ── Filters ─────────────────────────────────────────────────────────────────
  const browseListing = listings.filter(l => l.seller_username !== user?.username)
  // "Just listed" is a moving window (7 days back from the newest listing
  // in the set), so a quiet month still returns something. Empty set → 0.
  const newCutoff = justListedCutoff(browseListing)
  const browseCountFor = (f) => browseListing.filter(l => listingMatches(l, f, { query: searchQuery, newCutoff })).length
  const filteredBrowse = browseListing.filter(l => listingMatches(l, filters, { query: searchQuery, newCutoff }))
  const hasActiveFilters = Boolean(searchQuery) || filterCount > 0

  // Apply = write the whole value back to the URL; sections at their default
  // drop their param, so a clean page has a clean address.
  const applyFilters = (next) => patchParams(toParams(filterSchema, next))
  const clearAllFilters = () => patchParams({ q: '', ...toParams(filterSchema, {}) })

  // My Listings default order: what is for sale first, then holds, then
  // paused, then sold, then removed. Within a group the sort control picks
  // newest or oldest first; the grouping never flips. The status chips below
  // narrow the same list; counts always describe the full set.
  // Order and date rules live in lib/myListings.js so node:test can prove them.
  useEffect(() => {
    if (mineFilterOpen) mineSheetRef.current?.focus()
  }, [mineFilterOpen])
  const mineVisible = useMemo(
    () => sortMyListings(filterMyListings(myListings, mineStatus), mineSort),
    [myListings, mineStatus, mineSort],
  )
  const mineSortKey = mineSort === 'oldest' ? 'market.mine.sortOldest' : 'market.mine.sortNewest'
  const mineCounts = useMemo(() => {
    const out = { all: myListings.length, active: 0, reserved: 0, paused: 0, sold: 0, removed: 0 }
    for (const l of myListings) if (out[l.status] != null) out[l.status] += 1
    return out
  }, [myListings])

  const displayList = tab === 'mylistings' ? mineVisible : filteredBrowse

  return (
    <div className="page-shell">

      {detailListing && (
        <ListingDetailModal
          listing={detailListing}
          isHorizon={isHorizon}
          clickedListings={clickedListings}
          currentUser={user?.username}
          categoryLabel={categoryLabel}
          shareUrl={shareUrlFor(detailListing.id)}
          dateOnly={tab === 'mylistings'}
          onClose={closeOverlay}
          onSold={handleSold}
          onRestore={handleRestore}
          onDelete={setPendingDelete}
          onEdit={setEditListing}
          onReachOut={handleReachOut}
          onSellerClick={openSeller}
          onCopyLink={handleCopyLink}
          onReserve={reserveListing}
          onUnreserve={unreserveListing}
          onPause={pauseListing}
          onUnpause={unpauseListing}
          showToast={showToast}
          pendingOffer={pendingBuyerOffers.find(o => o.listing_id === detailListing.id)}
          offerNow={offerNow}
          onMakeOffer={setOfferListing}
          onOfferChat={openOfferChat}
          onOfferResponded={updated => { if (updated) patchListingLocal(updated); reloadAfterMutation() }}
        />
      )}

      {offerListing && (
        <OfferSheet listing={offerListing} onClose={() => setOfferListing(null)} showToast={showToast}
          onSent={() => { refreshBuyerOffers(); openOfferChat(offerListing) }} />
      )}

      {sellerInfo && (
        <SellerModal
          seller={sellerInfo}
          funnels={sellerInfo.username === user?.username ? myFunnels : {}}
          listings={sellerListings}
          loading={sellerLoading}
          categoryLabel={categoryLabel}
          onClose={closeOverlay}
          onReachOut={(listing) => handleReachOut(listing, sellerInfo.username)}
          onOpenListing={(id) => openDetail(id, 'profile')}
          onViewProfile={(username) => navigate(`/u/${username}`)}
        />
      )}

      {editListing && (
        <EditModal
          listing={editListing}
          onClose={() => setEditListing(null)}
          onSave={handleEditSave}
          onAddImages={handleAddImages}
          onRemoveImage={handleRemoveImage}
          categories={categories}
        />
      )}

      {pendingDelete && (
        <ConfirmDialog
          title={t('market.mine.deleteTitle')}
          itemName={pendingDelete.title}
          message={t('market.mine.deleteMessage')}
          confirmLabel={t('market.mine.deleteConfirm')}
          busy={deleting}
          onConfirm={confirmDelete}
          onClose={() => setPendingDelete(null)}
        />
      )}

      {pendingBulkDelete && (
        <ConfirmDialog
          title={t('market.bulk.deleteTitle', { count: selectedListings.length, n: fmt.number(selectedListings.length) })}
          itemName={selectedListings.slice(0, 3).map(l => l.title).join(' · ')
            + (selectedListings.length > 3 ? t('market.bulk.more', { n: fmt.number(selectedListings.length - 3) }) : '')}
          message={t('market.bulk.deleteMessage')}
          confirmLabel={t('market.bulk.deleteConfirm', { n: fmt.number(selectedListings.length) })}
          busy={bulkBusy === 'delete'}
          onConfirm={() => runBulk('delete')}
          onClose={() => setPendingBulkDelete(false)}
        />
      )}

      {showExport && (
        <ExportModal
          listings={myListings}
          selection={exportSelection}
          onClose={() => { setShowExport(false); setExportSelection(null) }}
        />
      )}

      {showBoardsRange && (
        <ExportBoardsModal busy={exportingBoards} onConfirm={exportBoards} onClose={() => setShowBoardsRange(false)} />
      )}

      {soldPicker && (
        <BuyerPickerModal
          candidates={soldPicker.candidates}
          initial={soldPicker.reservedFor}
          busy={soldSaving}
          onPick={confirmSold}
          onSkip={() => confirmSold(null)}
          onClose={() => setSoldPicker(null)}
        />
      )}

      <div className="page-head">
        <h1 className="page-title"><PageIcon icon={pageIcon('/market')} /><span>{t('nav.market')}</span></h1>
        <div className="page-head__actions">
          {/* Horizon's whole-market export lives in the title row, not the
              My Listings bar: that bar only renders when the viewer owns a
              listing, and this export has nothing to do with own listings. */}
          {isHorizon && (
            <button type="button" className="btn btn-outline-secondary btn-sm market-boards-btn"
                    data-export-boards
                    onClick={() => setShowBoardsRange(true)} disabled={exportingBoards} aria-busy={exportingBoards}
                    title={t('market.mine.exportBoards')}>
              <i className={`fas ${exportingBoards ? 'fa-spinner fa-spin' : 'fa-images'} me-1`} aria-hidden="true" />
              {t('market.mine.exportBoards')}
            </button>
          )}
          <button
            type="button"
            className="btn btn-link btn-sm p-0"
            style={{ color: 'var(--text-muted)', fontSize: '.82rem', textDecoration: 'none' }}
            onClick={() => setShowOnboarding(true)}
          >
            <i className="fas fa-circle-info me-1" aria-hidden="true" />{t('market.browse.howItWorks')}
          </button>
        </div>
      </div>
      {showOnboarding && <OnboardingModal onClose={dismissOnboarding} />}

      {/* Feedback lands where the eye already is: under the tabs, inside the
          content box, not fixed over the avatar/menu corner (inlineToast). */}
      <ModuleShell
        tabName="market-tab"
        scrollTabs
        tabs={[
          { key: 'browse',     label: t('market.browse.tabs.browse') },
          { key: 'wanted',     label: t('market.browse.tabs.wanted') },
          user && { key: 'create',     label: t('market.browse.tabs.post') },
          user && { key: 'mylistings', label: t('market.browse.tabs.myListings'), badge: (() => { const ids = new Set(pendingReviews.map(d => d.id)); if (reviewDeal && !ids.has(reviewDeal.id)) ids.add(reviewDeal.id); return (ids.size + pendingOfferTotal) || null })() },
          user && { key: 'meetup',     label: t('market.browse.tabs.meetup') },
        ].filter(Boolean)}
        tab={tab}
        onTab={setTab}
        toast={toast}
        inlineToast
        assertiveToast
      >

      {tab === 'wanted' && (
        <MarketWanted categories={categories} user={user} />
      )}

      {tab === 'meetup' && user && (
        <MarketMeetups user={user} showToast={showToast} />
      )}

      {(tab === 'browse' || tab === 'mylistings') && (
        <>
          {tab === 'browse' && user && <>
            {offersError && <p className="field-error" role="alert">{offersError}</p>}
            {pendingBuyerOffers.length > 0 && (
              <details className="meetup-agenda__group meetup-agenda__history mb-3">
                <summary className="meetup-agenda__h">
                  {t('market.offer.yoursTitle')}
                  <span className="meetup-agenda__count tnum">{fmt.number(pendingBuyerOffers.length)}</span>
                  <i className="fas fa-chevron-down meetup-agenda__chev" aria-hidden="true" />
                </summary>
                <ul className="meetup-agenda__list">
                  {pendingBuyerOffers.map(offer => (
                    <li className="meetup-row" key={offer.id}>
                      <div className="meetup-row__main">
                        <div className="meetup-row__when">
                          <Link to={`/market/l/${offer.listing_id}`}>{offer.listing_title || t('market.detail.unavailable')}</Link>
                          <strong className="tnum">{fmt.money(offer.amount)}</strong>
                        </div>
                        <div className="meetup-row__what">
                          <span>{offer.other_display || t('common.member')}</span>
                          <span>{t('friends.card.offerExpiresAt', { time: fmt.datetime(offer.expires_at) })}</span>
                        </div>
                      </div>
                      <div className="meetup-row__actions">
                        <button type="button" className="btn btn-outline-primary btn-sm" onClick={() => openOfferChat(offer)}>{t('common.message')}</button>
                        <button type="button" className="btn btn-outline-secondary btn-sm" disabled={withdrawBusy !== null} onClick={() => withdrawOffer(offer)}>{t('market.offer.withdraw')}</button>
                      </div>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </>}
          {tab === 'browse' && (
            <div className="mb-4">
              {/* Search and one Filters button on a single row; what is
                  applied shows as removable chips underneath. Choosing
                  happens in FilterSheet, never in an inline bar. */}
              <div className="market-toolbar mb-3">
                <SearchBox
                  id="market-search"
                  className="market-toolbar__search"
                  value={searchQuery}
                  onChange={setSearchQuery}
                  placeholder={t('market.browse.searchPlaceholder')}
                  label={t('market.browse.searchLabel')}
                  clearLabel={t('market.browse.clearSearch')}
                />
                <FilterTrigger schema={filterSchema} value={filters} open={filterOpen} onClick={() => setFilterOpen(true)} />
              </div>

              {hasActiveFilters && !loading && (
                <FilterChips
                  schema={filterSchema}
                  value={filters}
                  onChange={applyFilters}
                  summary={
                    t('market.browse.results', { count: filteredBrowse.length, n: fmt.number(filteredBrowse.length) })
                    + (browseHasMore && listings.length > 0
                      ? t('market.browse.loaded', { count: listings.length, n: fmt.number(listings.length) })
                        + (browseTotal != null ? t('market.browse.total', { count: browseTotal, n: fmt.number(browseTotal) }) : '')
                      : '')
                  }
                />
              )}

              {filterOpen && (
                <FilterSheet
                  title={t('market.filters.title')}
                  schema={filterSchema}
                  value={filters}
                  onApply={applyFilters}
                  onClose={() => setFilterOpen(false)}
                  previewCount={browseCountFor}
                />
              )}
            </div>
          )}

          {/* ── Seller review prompt: shown immediately after Mark Sold ─────── */}
          {tab === 'mylistings' && reviewDeal && (
            <div className="mb-3" style={{ border: '1px solid #d4c89a', borderRadius: 10, background: '#fdf8ec', padding: '1rem' }}>
              <div className="fw-semibold small mb-2">
                <i className="fas fa-star me-1" style={{ color: '#d6a73a' }} aria-hidden="true" />
                {t('market.review.dealDone', { name: reviewDeal.counterpart?.display_name || reviewDeal.counterpart?.username })}
                {reviewDeal.listing_title && <span className="text-muted"> · {reviewDeal.listing_title}</span>}
              </div>
              <ReviewComposer
                deal={reviewDeal}
                tags={REVIEW_TAG_CODES}
                onCancel={() => setReviewDeal(null)}
                onSubmit={submitMarketReview}
              />
            </div>
          )}

          {/* ── Pending reviews banner: buyer + seller deals awaiting review ── */}
          {tab === 'mylistings' && !reviewDeal && pendingReviews.length > 0 && (
            <div className="mb-3 p-3" style={{ background: '#fbf6ec', border: '1px solid #e3d8be', borderRadius: 10 }}>
              <div className="fw-semibold small mb-2">
                <i className="fas fa-pen-to-square me-1" aria-hidden="true" />
                {t('market.review.pendingTitle', { count: pendingReviews.length })}
              </div>
              {pendingRateFor ? (
                <ReviewComposer
                  deal={pendingRateFor}
                  tags={REVIEW_TAG_CODES}
                  onCancel={() => setPendingRateFor(null)}
                  onSubmit={submitPendingReview}
                />
              ) : (
                pendingReviews.map(d => (
                  <div key={d.id} className="d-flex align-items-center justify-content-between gap-2 py-1">
                    <span className="small" style={{ minWidth: 0, flex: 1 }}>
                      <i className="fas fa-box me-1 text-muted" aria-hidden="true" />
                      {d.listing_title || d.listing_id}
                      <span className="text-muted ms-1">· {d.my_role === 'seller' ? t('market.review.youSold') : t('market.review.youBought')} · {d.other_display || t('common.member')}</span>
                    </span>
                    <button
                      className="btn btn-primary btn-sm"
                      onClick={() => setPendingRateFor(d)}
                    >{t('market.review.review')}</button>
                  </div>
                ))
              )}
            </div>
          )}

          {tab === 'mylistings' && myListings.length > 0 && (
            <div className="market-mine-bar mb-3">
              {selectMode ? (
                <>
                  <button type="button" className="market-mine-bar__text-btn"
                          onClick={() => setSelectedIds(new Set(mineVisible.map(l => l.id)))}
                          disabled={selectedListings.length === mineVisible.length}>
                    <i className="fas fa-check-double me-1" aria-hidden="true" />{t('common.selectAll')}
                  </button>
                  <button type="button" className="market-mine-bar__text-btn" onClick={exitSelectMode}>
                    <i className="fas fa-times me-1" aria-hidden="true" />{t('common.cancel')}
                  </button>
                </>
              ) : (
                <>
                  {/* Status and sort share one row that pans rather than
                      wraps, so a long label can never push the actions onto
                      a second line on a phone. */}
                  <div className="market-mine-bar__group">
                    <button type="button" className="market-mine-bar__filter"
                            onClick={() => setMineFilterOpen(true)}
                            aria-haspopup="dialog" aria-expanded={mineFilterOpen}>
                      <i className="fas fa-sliders" aria-hidden="true" />
                      <span>{enumLabel(t, 'status', mineStatus)}</span>
                      <span className="market-mine-bar__count tnum">{fmt.number(mineCounts[mineStatus])}</span>
                    </button>
                    {/* One button, not a Newest | Oldest segmented pair: two
                        segments are 140px and overflow the 390px row. This
                        names the order in force; the arrow shows its direction. */}
                    <button type="button" className="market-mine-bar__sort"
                            onClick={() => setMineSort(mineSort === 'newest' ? 'oldest' : 'newest')}
                            title={t('market.mine.sortLabel')}
                            aria-label={t('market.mine.sortToggle', { order: t(mineSortKey) })}>
                      <i className={`fas ${mineSort === 'oldest' ? 'fa-arrow-up-short-wide' : 'fa-arrow-down-wide-short'}`}
                         aria-hidden="true" />
                      <span>{t(mineSortKey)}</span>
                    </button>
                  </div>
                  <div className="market-mine-bar__actions">
                    <button type="button" title={t('market.mine.selectListings')} aria-label={t('market.mine.selectListings')}
                            onClick={() => setSelectMode(true)}>
                      <i className="fas fa-check-square" aria-hidden="true" />
                      <span className="market-mine-bar__lbl">{t('common.select')}</span>
                    </button>
                    <button type="button" title={t('market.mine.shareMyPage')} aria-label={t('market.mine.shareMyPage')}
                            onClick={() => handleCopyLink(`${window.location.origin}/u/${user.username}`)}>
                      <i className="fas fa-share-nodes" aria-hidden="true" />
                      <span className="market-mine-bar__lbl">{t('common.share')}</span>
                    </button>
                    <button type="button" title={t('market.mine.exportImage')} aria-label={t('market.mine.exportImage')}
                            onClick={() => { setExportSelection(null); setShowExport(true) }}>
                      <i className="fas fa-download" aria-hidden="true" />
                      <span className="market-mine-bar__lbl">{t('market.mine.export')}</span>
                    </button>
                  </div>
                </>
              )}
            </div>
          )}

          {tab === 'mylistings' && mineFilterOpen && (
            <div className="mine-filter-backdrop" role="presentation" onClick={() => setMineFilterOpen(false)}>
              <div className="mine-filter-sheet" role="dialog" aria-modal="true" aria-label={t('market.mine.filterMy')}
                   ref={mineSheetRef} tabIndex={-1}
                   onClick={e => e.stopPropagation()}>
                <div className="mine-filter-sheet__head">
                  <span>{t('market.mine.filterTitle')}</span>
                  <button type="button" aria-label={t('common.close')} onClick={() => setMineFilterOpen(false)}>
                    <i className="fas fa-times" aria-hidden="true" />
                  </button>
                </div>
                {LISTING_STATUS_CODES.map(key => (
                  <button key={key} type="button"
                          className={`mine-filter-option ${mineStatus === key ? 'is-active' : ''}`}
                          aria-pressed={mineStatus === key}
                          onClick={() => { setMineStatus(key); setMineFilterOpen(false) }}>
                    <span>{enumLabel(t, 'status', key)}</span>
                    <span className="tnum">{fmt.number(mineCounts[key])}</span>
                    {mineStatus === key && <i className="fas fa-check" aria-hidden="true" />}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Bulk action bar: inline under the toolbar on desktop, pinned to
              the bottom of the viewport on phones (CSS). Buttons grey out
              when nothing in the selection qualifies; the note under them
              says why reserved / sold rows will be skipped. */}
          {tab === 'mylistings' && selectMode && (
            <div className="market-bulk-bar" role="region" aria-label={t('market.bulk.aria')}>
              <span className="market-bulk-bar__count tnum">
                {t('market.bulk.selected', { n: fmt.number(selectedListings.length) })}
              </span>
              <div className="market-bulk-bar__btns">
                <button type="button" className="btn btn-outline-secondary btn-sm"
                        disabled={!bulkCounts.export || !!bulkBusy}
                        onClick={exportSelected}
                        title={bulkCounts.export ? t('market.bulk.exportHint', { count: bulkCounts.export, n: fmt.number(bulkCounts.export) }) : t('market.bulk.exportOnlyActive')}>
                  <i className="fas fa-file-export me-1" aria-hidden="true" />
                  {t('market.bulk.export')}{bulkCounts.export ? ` (${fmt.number(bulkCounts.export)})` : ''}
                </button>
                <button type="button" className="btn btn-outline-secondary btn-sm"
                        disabled={!bulkCounts.pause || !!bulkBusy}
                        onClick={() => runBulk('pause')}
                        title={bulkCounts.pause ? t('market.bulk.pauseHint', { n: fmt.number(bulkCounts.pause) }) : t('market.bulk.onlyActive')}>
                  {bulkBusy === 'pause'
                    ? <i className="fas fa-spinner fa-spin me-1" aria-hidden="true" />
                    : <i className="fas fa-eye-slash me-1" aria-hidden="true" />}
                  {t('market.bulk.pause')}{bulkCounts.pause ? ` (${fmt.number(bulkCounts.pause)})` : ''}
                </button>
                <button type="button" className="btn btn-outline-secondary btn-sm"
                        disabled={!bulkCounts.unpause || !!bulkBusy}
                        onClick={() => runBulk('unpause')}
                        title={bulkCounts.unpause ? t('market.bulk.relistHint', { n: fmt.number(bulkCounts.unpause) }) : t('market.bulk.onlyPaused')}>
                  {bulkBusy === 'unpause'
                    ? <i className="fas fa-spinner fa-spin me-1" aria-hidden="true" />
                    : <i className="fas fa-eye me-1" aria-hidden="true" />}
                  {t('market.bulk.relist')}{bulkCounts.unpause ? ` (${fmt.number(bulkCounts.unpause)})` : ''}
                </button>
                <button type="button" className="btn btn-outline-danger btn-sm"
                        disabled={!bulkCounts.delete || !!bulkBusy}
                        onClick={() => setPendingBulkDelete(true)}>
                  <i className="fas fa-trash me-1" aria-hidden="true" />
                  {t('market.bulk.delete')}{bulkCounts.delete ? ` (${fmt.number(bulkCounts.delete)})` : ''}
                </button>
              </div>
              {(() => {
                const reserved = selectedListings.filter(l => l.status === 'reserved').length
                const sold     = selectedListings.filter(l => l.status === 'sold').length
                if (!reserved && !sold) return null
                const bits = []
                if (reserved) bits.push(t('market.bulk.skipReserved', { n: fmt.number(reserved) }))
                if (sold)     bits.push(t('market.bulk.skipSold', { n: fmt.number(sold) }))
                return (
                  <span className="market-bulk-bar__note">
                    <i className="fas fa-info-circle me-1" aria-hidden="true" />
                    {t('market.bulk.note', { bits: bits.join(t('market.bulk.noteSep')) })}
                  </span>
                )
              })()}
            </div>
          )}

          {loading ? (
            <div className="text-center py-5"><HandLoader /></div>
          ) : displayList.length === 0 ? (
            <div className="text-center py-5" style={{ color: 'var(--text-muted)' }}>
              <i className="fas fa-box-open fa-3x mb-3" aria-hidden="true" />
              {tab === 'browse' && hasActiveFilters ? (
                <>
                  <p>{t('market.empty.noMatches')}</p>
                  <button className="btn btn-outline-secondary btn-sm" onClick={clearAllFilters}>
                    {t('market.empty.clearFilters')}
                  </button>
                </>
              ) : (
                <>
                  <p>{tab === 'mylistings'
                    ? t('market.empty.mine')
                    : t('market.empty.browse')}</p>
                  <button className="btn btn-primary" onClick={() => setTab('create')}>
                    {t('market.empty.postListing')}
                  </button>
                </>
              )}
            </div>
          ) : (
            <div className={`row row-cols-2 row-cols-sm-3 row-cols-lg-4 row-cols-xl-5 g-2${selectMode ? ' market-grid--selecting' : ''}`}>
              {displayList.map(l => {
                const mineHere = l.seller_username === user?.username
                return (
                  <div className="col" key={l.id}>
                    {/* h-100 is load-bearing: .market-card sizes itself with
                        height:100% so that .market-card__desc can flex-grow and
                        absorb different description lengths. Without it this
                        wrapper collapses to content height and the cards in a
                        row stop matching. */}
                    <div className="h-100" style={highlightId === l.id
                      ? { outline: '2px solid var(--accent)', outlineOffset: 3, borderRadius: 'var(--radius-lg)' }
                      : undefined}>
                      <ListingCard
                        listing={l}
                        currentUser={user?.username}
                        categoryLabel={categoryLabel}
                        isAdmin={isAdmin}
                        isHorizon={isHorizon}
                        showFunnel={tab === 'mylistings'}
                        dateOnly={tab === 'mylistings'}
                        funnel={myFunnels[l.id]}
                        onSold={handleSold}
                        onRestore={handleRestore}
                        onDelete={setPendingDelete}
                        onEdit={setEditListing}
                        onReachOut={handleReachOut}
                        onSellerClick={openSeller}
                        pendingOffer={pendingBuyerOffers.find(o => o.listing_id === l.id)}
                        onMakeOffer={setOfferListing}
                        onOfferChat={openOfferChat}
                        onDetail={() => openDetail(l.id)}
                        onReserve={mineHere ? reserveListing   : null}
                        onUnreserve={mineHere ? unreserveListing : null}
                        onPause={mineHere ? pauseListing   : null}
                        onUnpause={mineHere ? unpauseListing : null}
                        onShare={mineHere && l.status === 'active' ? () => handleCopyLink(shareUrlFor(l.id)) : null}
                        selectable={tab === 'mylistings' && selectMode}
                        selected={selectedIds.has(l.id)}
                        onToggleSelect={toggleSelected}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          )}

          {/* Browse used to pull the whole active table on every open, which is
              fine today and painful once the catalogue grows. The server now
              hands pages of 100 newest-first; this control pulls the next
              batch and stays silent when no more exist. Client-side filters
              still work against whatever has been loaded. */}
          {tab === 'browse' && !loading && displayList.length > 0 && (
            <div className="text-center py-3">
              {browseHasMore ? (
                <button type="button" className="btn btn-outline-secondary"
                        onClick={loadMoreBrowse} disabled={browseLoadingMore}>
                  {browseLoadingMore
                    ? (<><i className="fas fa-spinner fa-spin me-2" aria-hidden="true" />{t('common.loading')}</>)
                    : (<>{t('market.browse.loadMore')}{browseTotal != null ? ` · ${fmt.number(listings.length)}/${fmt.number(browseTotal)}` : ''}</>)}
                </button>
              ) : (
                listings.length > BROWSE_PAGE_SIZE && (
                  <span className="small" style={{ color: 'var(--text-muted)' }}>
                    {t('market.browse.end')}{browseTotal != null ? t('market.browse.total', { count: browseTotal, n: fmt.number(browseTotal) }) : ''}
                  </span>
                )
              )}
            </div>
          )}
        </>
      )}

      {tab === 'create' && (
        <div className="row justify-content-center">
          <div className="col-lg-7">
            <div className="card">
              <div className="card-body p-4">
                <h5 className="card-title mb-4 fw-semibold">
                  <i className="fas fa-tag me-2 text-primary" aria-hidden="true" />{t('market.form.postTitle')}
                </h5>

                <form onSubmit={handleCreate} noValidate>
                  <div className="mb-3">
                    {autofillHint && (
                      <div className="text-danger small mb-1" role="alert">
                        <i className="fas fa-circle-exclamation me-1" aria-hidden="true" />{autofillHint}
                      </div>
                    )}
                    <div className="d-flex align-items-center justify-content-between gap-2 mb-1">
                      <label className="form-label fw-medium mb-0" htmlFor="new-title">
                        {t('market.form.title')} <span className="text-danger" aria-hidden="true">*</span>
                      </label>
                      {/* Autofill reads the first uploaded photo. Stays enabled
                          without one so the click can explain what is missing. */}
                      <button type="button"
                              className="btn btn-sm btn-outline-primary"
                              onClick={handleAutofill}
                              disabled={autofilling}
                              title={images.length === 0 ? t('market.form.autofillTitleNoPhoto') : t('market.form.autofillTitle')}>
                        {autofilling
                          ? <><span className="spinner-border spinner-border-sm me-1" aria-hidden="true" />{t('market.form.autofillReading')}</>
                          : <><i className="fas fa-wand-magic-sparkles me-1" aria-hidden="true" />{t('market.form.autofill')}</>}
                      </button>
                    </div>
                    <input
                      id="new-title"
                      ref={titleRef}
                      className="form-control"
                      maxLength={100}
                      required
                      aria-required="true"
                      aria-invalid={fieldErrors.title ? 'true' : undefined}
                      aria-describedby={fieldErrors.title ? `${formErrId}-title` : undefined}
                      placeholder={t('market.form.titlePlaceholder')}
                      value={form.title}
                      onChange={e => setForm(f => ({ ...f, title: e.target.value }))}
                    />
                    {fieldErrors.title && (
                      <p className="field-error" id={`${formErrId}-title`}>
                        <i className="fas fa-circle-exclamation" aria-hidden="true" />{fieldErrors.title}
                      </p>
                    )}
                  </div>

                  <div className="mb-3">
                    <label className="form-label fw-medium" htmlFor="new-desc">
                      {t('market.form.description')} <span className="text-danger" aria-hidden="true">*</span>
                    </label>
                    <textarea
                      id="new-desc"
                      ref={descRef}
                      className="form-control"
                      rows={4}
                      required
                      aria-required="true"
                      aria-invalid={fieldErrors.description ? 'true' : undefined}
                      aria-describedby={fieldErrors.description ? `${formErrId}-desc` : undefined}
                      placeholder={t('market.form.descPlaceholder')}
                      value={form.description}
                      onChange={e => setForm(f => ({ ...f, description: e.target.value }))}
                    />
                    {fieldErrors.description && (
                      <p className="field-error" id={`${formErrId}-desc`}>
                        <i className="fas fa-circle-exclamation" aria-hidden="true" />{fieldErrors.description}
                      </p>
                    )}
                  </div>

                  {/* col-12 col-sm-6: bare `col` never stacked, so on a 375px
                      phone these were two ~150px inputs with 3-line labels. */}
                  <div className="row g-2 mb-3">
                    <div className="col-12 col-sm-6">
                      <label className="form-label fw-medium" htmlFor="new-orig">
                        {t('market.form.originalPrice')} <span style={{ color: 'var(--text-muted)' }} className="small">({t('common.optional')})</span>
                      </label>
                      <input
                        id="new-orig"
                        type="number" className="form-control" min={0} step="0.01"
                        aria-invalid={fieldErrors.original_price ? 'true' : undefined}
                        aria-describedby={fieldErrors.original_price ? `${formErrId}-orig` : undefined}
                        placeholder={t('market.form.origPlaceholder')}
                        value={form.original_price}
                        onChange={e => setForm(f => ({ ...f, original_price: e.target.value }))}
                      />
                      {fieldErrors.original_price && (
                        <p className="field-error" id={`${formErrId}-orig`}>
                          <i className="fas fa-circle-exclamation" aria-hidden="true" />{fieldErrors.original_price}
                        </p>
                      )}
                    </div>
                    <div className="col-12 col-sm-6">
                      <label className="form-label fw-medium" htmlFor="new-price">
                        {t('market.form.sellingPrice')} <span className="text-danger" aria-hidden="true">*</span>
                      </label>
                      <input
                        id="new-price"
                        ref={priceRef}
                        type="number" className="form-control" min={0} step="0.01"
                        required
                        aria-required="true"
                        aria-invalid={fieldErrors.price ? 'true' : undefined}
                        aria-describedby={fieldErrors.price ? `${formErrId}-price` : undefined}
                        placeholder="0.00"
                        value={form.price}
                        onChange={e => setForm(f => ({ ...f, price: e.target.value }))}
                      />
                      {fieldErrors.price && (
                        <p className="field-error" id={`${formErrId}-price`}>
                          <i className="fas fa-circle-exclamation" aria-hidden="true" />{fieldErrors.price}
                        </p>
                      )}
                    </div>
                  </div>

                  <div className="mb-3">
                    <label className="form-label fw-medium" id={`${formErrId}-cat-label`}>{t('market.form.category')}</label>
                    <div className="cat-chips" role="radiogroup" aria-labelledby={`${formErrId}-cat-label`}>
                      {categories.map(c => (
                        <button
                          key={c.slug}
                          type="button"
                          role="radio"
                          aria-checked={form.category === c.slug}
                          className={'cat-chip' + (form.category === c.slug ? ' is-on' : '')}
                          onClick={() => setForm(f => ({ ...f, category: c.slug }))}
                        >
                          <i className={`fas ${c.icon || 'fa-tag'}`} aria-hidden="true" />
                          {categoryName(c, lang, t)}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="mb-3">
                    <label className="form-label fw-medium" htmlFor="new-cond">{t('market.form.condition')}</label>
                    <select id="new-cond" className="form-select" value={form.condition}
                      onChange={e => setForm(f => ({ ...f, condition: e.target.value }))}>
                      {CONDITION_CODES.map(code => (
                        <option key={code} value={code}>{enumLabel(t, 'condition', code)}</option>
                      ))}
                    </select>
                  </div>

                  <PriceModeControl value={form.negotiable} onChange={negotiable => setForm(f => ({ ...f, negotiable }))} />
                  <fieldset className="mb-3">
                    <legend className="form-label fw-medium">{t('market.form.deliveryOptions')}</legend>
                    <div className="d-flex gap-3 flex-wrap">
                      <div className="form-check" key="pickup">
                        <input className="form-check-input" type="checkbox"
                          id="dt-pickup"
                          checked={form.pickup_available}
                          onChange={() => setForm(f => ({ ...f, pickup_available: !f.pickup_available }))} />
                        <label className="form-check-label" htmlFor="dt-pickup">
                          <i className="fas fa-walking me-1" aria-hidden="true" />
                          {enumLabel(t, 'delivery', 'pickup')}
                        </label>
                      </div>
                      <div className="form-check" key="delivery">
                        <input className="form-check-input" type="checkbox"
                          id="dt-delivery"
                          checked={form.delivery_available}
                          onChange={() => setForm(f => {
                            const on = !f.delivery_available
                            return { ...f, delivery_available: on,
                                     delivery_fee: on ? f.delivery_fee : '' }
                          })} />
                        <label className="form-check-label" htmlFor="dt-delivery">
                          <i className="fas fa-truck me-1" aria-hidden="true" />
                          {enumLabel(t, 'delivery', 'delivery')}
                        </label>
                      </div>
                    </div>
                    {form.delivery_available && (
                      <div className="mt-2">
                        <label className="form-label small" htmlFor="new-fee">
                          {t('market.form.deliveryFee')}
                        </label>
                        <input id="new-fee" type="number" className="form-control" min={0} step="0.01"
                          placeholder="0.00"
                          value={form.delivery_fee}
                          onChange={e => setForm(f => ({ ...f, delivery_fee: e.target.value }))} />
                      </div>
                    )}
                  </fieldset>

                  <div className="mb-4">
                    <label className="form-label fw-medium" htmlFor="new-photos">{t('market.form.photos')}</label>
                    <p className="small mb-2" style={{ color: 'var(--text-muted)' }}>
                      {t('market.form.photosHint')}
                      {images.length > 0 && images.length < 3 && t('market.form.photosProgress', { added: fmt.number(images.length), left: fmt.number(3 - images.length) })}
                      {images.length >= 3 && t('market.form.photosLimit')}
                    </p>
                    <input
                      id="new-photos"
                      ref={fileRef}
                      type="file"
                      className="form-control"
                      accept=".jpg,.jpeg,.png"
                      multiple
                      disabled={images.length >= 3}
                      onChange={handleFileChange}
                    />
                    {previews.length > 0 && (
                      <div className="d-flex gap-3 mt-3 flex-wrap">
                        {previews.map((src, i) => (
                          <div key={src} className="position-relative">
                            <img
                              src={src}
                              alt={t('market.form.photoAlt', { index: fmt.number(i + 1) })}
                              style={{ width: 90, height: 90, objectFit: 'cover', borderRadius: 'var(--radius-md)' }}
                            />
                            {/* Was ~18x16px sitting on the thumbnail corner. */}
                            <button
                              type="button"
                              className="btn btn-danger position-absolute d-flex align-items-center justify-content-center"
                              style={{ width: 30, height: 30, padding: 0, borderRadius: '50%', top: -10, right: -10 }}
                              onClick={() => removeImage(i)}
                              aria-label={t('market.form.removePhoto', { index: fmt.number(i + 1) })}
                            >
                              <i className="fas fa-times" aria-hidden="true" />
                            </button>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <button type="submit" className="btn btn-primary w-100" disabled={submitting}>
                    {submitting
                      ? <><span className="spinner-border spinner-border-sm me-2" />{t('market.form.posting')}</>
                      : <><i className="fas fa-paper-plane me-2" aria-hidden="true" />{t('market.form.post')}</>
                    }
                  </button>
                </form>
              </div>
            </div>
          </div>
        </div>
      )}
      </ModuleShell>
    </div>
  )
}

