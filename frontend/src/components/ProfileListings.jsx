import React from 'react'

/* The listing grid on a public profile (/u/<username>). Pure: it renders the
   rows /api/market/user/<username> returns — active and reserved first, sold
   last — with the same market card and the same Sold mask Market uses
   (`.market-card__img--sold` + the rotated stamp, defined in index.css), so
   a sold item reads as a track record and never as an offer. No contact
   text is rendered for any card; a sold one has nothing to contact about. */
export const EMPTY_TEXT = 'No listings yet.'

export default function ProfileListings({ listings = [], isMe = false }) {
  if (listings.length === 0) {
    return (
      <div className="text-center text-muted py-4" data-profile-empty>
        <i className="fas fa-store-slash fa-2x mb-2 d-block" style={{ opacity: 0.2 }} aria-hidden="true" />
        <p className="mb-0 small">{isMe ? 'No listings yet — head to Market to post one!' : EMPTY_TEXT}</p>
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
              <div className={`market-card__img${sold ? ' market-card__img--sold' : ''}`}>
                {firstImg
                  ? <img src={firstImg} alt={l.title} />
                  : <i className="fas fa-image placeholder-icon" aria-hidden="true" />
                }
                {sold && (
                  <span className="market-card__sold-overlay" aria-hidden="true">
                    <span className="market-card__sold-mark">Sold<span className="zh">已售出</span></span>
                  </span>
                )}
              </div>
              <div className="market-card__title" title={l.title}>{l.title}</div>
              <div className="market-card__meta">
                <span className="market-card__category">{l.category}</span>
                {sold && <span className="market-card__sold-badge">Sold</span>}
                {reserved && <span className="badge-pill badge-pill--warn">Reserved</span>}
              </div>
              <p className="market-card__desc">{l.description}</p>
              <hr className="market-card__divider" />
              <div className="market-card__footer">
                <div />
                <div className="market-card__price">
                  <span>¥{l.price}</span>
                  {hasOriginal && (
                    <span style={{
                      fontSize: '.75rem', color: '#999',
                      textDecoration: 'line-through', marginLeft: 6,
                    }}>
                      ¥{l.original_price}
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
