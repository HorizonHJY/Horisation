import React from 'react'
import { useI18n } from '../i18n'
import FramedPhoto from './FramedPhoto'

/* The listing grid on a public profile (/u/<username>). Pure: it renders the
   rows it is handed — the page splits /api/market/user/<username> into the
   Listings (active + reserved) and Sold groups — with the same market card
   and the same Sold mask Market uses (`.market-card__img--sold` + the
   rotated stamp, defined in index.css), so a sold item reads as a track
   record and never as an offer. No contact text is rendered for any card; a
   sold one has nothing to contact about.

   Image + title are one button (`.market-card__open`, the Market pattern) so
   the grid has a keyboard path into every item; `onOpen(listing)` receives
   the row and the page opens the read-only detail. */

export default function ProfileListings({
  listings = [],
  isMe = false,
  onOpen,
  categoryLabel = (slug) => slug,
  emptyText,
}) {
  const { t, fmt } = useI18n()
  if (listings.length === 0) {
    return (
      <div className="text-center text-muted py-4" data-profile-empty>
        <i className="fas fa-store-slash fa-2x mb-2 d-block" style={{ opacity: 0.2 }} aria-hidden="true" />
        <p className="mb-0 small">{emptyText ?? (isMe ? t('profile.emptyMine') : t('profile.empty'))}</p>
      </div>
    )
  }
  return (
    <div className="row row-cols-2 row-cols-sm-3 row-cols-lg-4 row-cols-xl-5 g-2">
      {listings.map(l => {
        const firstImg    = l.images?.[0]?.url
        const hasOriginal = l.original_price && l.original_price > l.price
        const sold        = l.status === 'sold'
        const reserved    = l.status === 'reserved'
        return (
          <div className="col" key={l.id}>
            <div className="market-card h-100" data-listing-status={l.status}>
              <button
                type="button"
                className="market-card__open"
                onClick={onOpen ? () => onOpen(l) : undefined}
                aria-label={t('profile.openListing', { title: l.title })}
              >
                <div className={`market-card__img${sold ? ' market-card__img--sold' : ''}`}>
                  {firstImg
                    ? <FramedPhoto src={firstImg} alt="" />
                    : <i className="fas fa-image placeholder-icon" aria-hidden="true" />
                  }
                  {sold && (
                    <span className="market-card__sold-overlay" aria-hidden="true">
                      <span className="market-card__sold-mark">Sold<span className="zh">已售出</span></span>
                    </span>
                  )}
                </div>
                <span className="market-card__title" title={l.title}>{l.title}</span>
              </button>
              <div className="market-card__meta">
                <span className="market-card__category">{categoryLabel(l.category)}</span>
                {sold && <span className="market-card__sold-badge">{t('profile.detail.sold')}</span>}
                {reserved && <span className="badge-pill badge-pill--warn">{t('profile.detail.reserved')}</span>}
              </div>
              <p className="market-card__desc">{l.description}</p>
              <hr className="market-card__divider" />
              <div className="market-card__footer">
                <div />
                <div className="market-card__price">
                  <span className="tnum">{fmt.money(l.price)}</span>
                  {hasOriginal && (
                    <span className="tnum" style={{
                      fontSize: '.75rem', color: 'var(--text-muted)',
                      textDecoration: 'line-through', marginLeft: 6,
                    }}>
                      {fmt.money(l.original_price)}
                    </span>
                  )}
                </div>
              </div>
            </div>
          </div>
        )
      })}
    </div>
  )
}
