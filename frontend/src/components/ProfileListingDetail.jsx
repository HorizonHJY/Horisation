import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import Modal from './Modal'
import { api } from '../api'
import { useI18n } from '../i18n'
import { CONDITION_CODES, enumLabel } from '../lib/marketEnums'

/**
 * Read-only listing detail opened from a public profile card.
 *
 * Works for a guest: GET /api/market/listings/<id>?track=0 is login-optional
 * and `track=0` keeps a profile browse from inflating the view counter. The
 * sheet shows what the card promised and nothing a member-only action would
 * need — no contact text, no message / reserve / edit buttons — so nobody is
 * bounced to the login page for looking. The server already withholds
 * `contact` on sold rows; this component never renders the field anyway.
 */
export default function ProfileListingDetail({ listing: seed, categoryLabel = (slug) => slug, onClose }) {
  const { t, fmt } = useI18n()
  const [listing, setListing] = useState(seed)
  const [failed, setFailed]   = useState(false)
  const [loading, setLoading] = useState(true)
  const [imgIndex, setImgIndex] = useState(0)

  const load = () => {
    setFailed(false)
    setLoading(true)
    api.get(`/api/market/listings/${seed.id}?track=0`).then(d => {
      if (d.ok && d.listing) setListing(d.listing)
      else setFailed(true)
      setLoading(false)
    })
  }
  // Fetch the fresh row on open; the seed from the list paints the sheet at
  // once so the dialog never opens empty.
  useEffect(() => { load(); setImgIndex(0) }, [seed.id])   // eslint-disable-line react-hooks/exhaustive-deps

  const images     = listing.images || []
  const sold       = listing.status === 'sold'
  const reserved   = listing.status === 'reserved'
  const paused     = listing.status === 'paused'
  const statusKey  = sold ? 'sold' : reserved ? 'reserved' : paused ? 'paused' : 'forSale'
  const hasOriginal = listing.original_price && listing.original_price > listing.price
  const pickupOn   = typeof listing.pickup_available === 'boolean'
    ? listing.pickup_available
    : ['pickup', 'both'].includes(listing.delivery_type)
  const deliveryOn = typeof listing.delivery_available === 'boolean'
    ? listing.delivery_available
    : ['delivery', 'both'].includes(listing.delivery_type)
  const hasFee     = listing.delivery_fee != null && listing.delivery_fee > 0
  const sellerName = listing.seller_display || listing.seller_display_name || listing.seller_username

  const row = (label, value) => (
    <div className="d-flex gap-3 py-1" style={{ fontSize: '.9rem' }} key={label}>
      <span style={{ flex: '0 0 6.5em', color: 'var(--text-muted)' }}>{label}</span>
      <span style={{ minWidth: 0, flex: 1 }}>{value}</span>
    </div>
  )

  return (
    <Modal onClose={onClose} title={listing.title} size="modal-lg">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}
                style={{ fontSize: '1.15rem', fontFamily: 'var(--font-display)' }}>
              {listing.title}
            </h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>

          <div className="modal-body" data-profile-detail data-listing-status={listing.status}>
            {failed && (
              <div className="alert alert-warning py-2 d-flex align-items-center gap-2 small" role="alert">
                <span className="flex-grow-1">{t('profile.detail.loadFailed')}</span>
                <button type="button" className="btn btn-sm btn-outline-secondary" onClick={load}>
                  {t('profile.detail.retry')}
                </button>
              </div>
            )}
            {loading && !failed && (
              <div className="small text-muted mb-2" role="status">{t('profile.detail.loading')}</div>
            )}

            {paused && (
              <div className="alert alert-secondary py-2 small mb-3" role="status" data-profile-paused>
                <i className="fas fa-eye-slash me-1" aria-hidden="true" />
                <span className="fw-semibold me-1">{t('profile.detail.paused')}</span>
                <span className="text-muted">{t('profile.detail.pausedHint')}</span>
              </div>
            )}
            {images.length > 0 && (
              <div className="mb-3">
                <div style={{ position: 'relative' }}>
                  <img
                    src={images[Math.min(imgIndex, images.length - 1)].url}
                    alt={t('market.detail.photoAlt', { title: listing.title, index: fmt.number(imgIndex + 1), total: fmt.number(images.length) })}
                    style={{
                      width: '100%', maxHeight: 380, objectFit: 'contain',
                      background: 'var(--bg-page)',
                      borderRadius: 'var(--radius-md)',
                      border: '1px solid var(--border-soft)',
                      display: 'block',
                    }}
                  />
                  {sold && (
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
                  {paused && (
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
                {images.length > 1 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 8 }} role="group" aria-label={t('market.detail.photos')}>
                    {images.map((img, i) => (
                      <button
                        key={img.id ?? img.url}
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

            <div className="d-flex justify-content-between align-items-start gap-3 flex-wrap mb-2">
              <div className="d-flex gap-2 align-items-center flex-wrap">
                <span className="market-card__category">
                  <span className="market-card__category-label">{categoryLabel(listing.category)}</span>
                </span>
                {CONDITION_CODES.includes(listing.condition) && (
                  <span className={`badge-pill ${listing.condition === 'new' ? 'badge-pill--good' : ''}`}>
                    <i className={`fas ${listing.condition === 'new' ? 'fa-certificate' : 'fa-clock'}`} aria-hidden="true" />
                    {enumLabel(t, 'condition', listing.condition)}
                  </span>
                )}
                {sold && <span className="market-card__sold-badge" data-profile-status>{t('profile.detail.sold')}</span>}
                {paused && <span className="market-card__paused-badge" data-profile-status>{t('profile.detail.paused')}</span>}
                {reserved && !paused && <span className="badge-pill badge-pill--warn" data-profile-status>{t('profile.detail.reserved')}</span>}
                {!sold && !reserved && !paused && <span className="badge-pill badge-pill--good" data-profile-status>{t('profile.detail.forSale')}</span>}
              </div>
              <div className="market-card__price" style={{ textAlign: 'right' }}>
                <span className="tnum" style={{ fontSize: '1.5rem', fontWeight: 700 }}>{fmt.money(listing.price)}</span>
                {hasOriginal && (
                  <div className="tnum" style={{ fontSize: '.85rem', color: 'var(--text-muted)', textDecoration: 'line-through' }}>
                    {fmt.money(listing.original_price)}
                  </div>
                )}
              </div>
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
                  <span className="tnum">{' '}{hasFee ? fmt.money(listing.delivery_fee) : t('common.free')}</span>
                </span>
              )}
            </div>

            <hr className="market-card__divider" />

            <div className="mt-3" data-profile-facts>
              {row(t('profile.detail.status'), t(`profile.detail.${statusKey}`))}
              {row(t('profile.detail.price'), <span className="tnum">{fmt.money(listing.price)}</span>)}
              {hasOriginal && row(t('profile.detail.originalPrice'),
                <span className="tnum" style={{ textDecoration: 'line-through' }}>{fmt.money(listing.original_price)}</span>)}
              {row(t('profile.detail.category'), categoryLabel(listing.category))}
              {CONDITION_CODES.includes(listing.condition) &&
                row(t('profile.detail.condition'), enumLabel(t, 'condition', listing.condition))}
              {(pickupOn || deliveryOn) && row(t('profile.detail.delivery'), [
                pickupOn ? enumLabel(t, 'delivery', 'pickup') : null,
                deliveryOn ? `${enumLabel(t, 'delivery', 'delivery')} ${hasFee ? fmt.money(listing.delivery_fee) : t('common.free')}` : null,
              ].filter(Boolean).join(t('common.listSep')))}
              {row(t('profile.detail.seller'),
                <Link to={`/u/${listing.seller_username}`} onClick={onClose} className="text-decoration-none"
                      aria-label={t('profile.detail.viewSeller')}>
                  {sellerName}
                </Link>)}
            </div>

            {listing.description && (
              <>
                <hr className="market-card__divider" />
                <h6 className="fw-semibold text-muted text-uppercase mt-3 mb-1" style={{ fontSize: '.72rem', letterSpacing: '.08em' }}>
                  {t('profile.detail.description')}
                </h6>
                <p style={{ fontSize: '.9rem', color: 'var(--text-secondary)', lineHeight: 1.7, whiteSpace: 'pre-wrap', margin: 0 }}>
                  {listing.description}
                </p>
              </>
            )}
          </div>

          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={onClose}>{t('common.close')}</button>
          </div>
        </>
      )}
    </Modal>
  )
}
