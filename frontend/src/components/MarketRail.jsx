import React, { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useI18n } from '../i18n'
import FramedPhoto from './FramedPhoto'
import { RAIL_SLOT_CODES, enumLabel } from '../lib/marketEnums'

// The placeholder covers both "no photo" and "the photo failed to load"
// (deleted from storage while this page was open, or a network error).
function RailPhoto({ src }) {
  const [failedSrc, setFailedSrc] = useState(null)
  if (!src || failedSrc === src) {
    return <i className="fas fa-image placeholder-icon" aria-hidden="true" />
  }
  return <FramedPhoto src={src} alt="" loading="lazy" onError={() => setFailedSrc(src)} />
}

export default function MarketRail() {
  const { t, fmt } = useI18n()
  const [items, setItems]   = useState(null)   // null = loading, [] = empty, [...] = loaded
  const [seed,  setSeed]    = useState(0)

  const load = useCallback((s) => {
    let cancelled = false
    api.get(`/api/market/rail?seed=${s}`).then(d => {
      if (cancelled) return
      if (d && d.ok && Array.isArray(d.items)) {
        setItems(d.items)
      } else {
        setItems([])
      }
    }).catch(() => { if (!cancelled) setItems([]) })
    return () => { cancelled = true }
  }, [])

  useEffect(() => load(seed), [seed, load])

  if (!items || items.length === 0) return null

  return (
    <section className="market-rail" aria-label={t('market.rail.title')}>
      <div className="market-rail__head">
        {/* h2 under the greeting h1: the shelf is the page's main section, and
            the italic "A fresh pick every day" subtitle said nothing the three
            photos below it do not already say. */}
        <h2 className="market-rail__title">{t('market.rail.title')}</h2>
        <div className="market-rail__actions">
          <button
            type="button"
            className="market-rail__shuffle"
            onClick={() => setSeed(s => s + 1)}
            aria-label={t('market.rail.shuffleAria')}
          >
            {t('market.rail.shuffle')}
          </button>
          <Link to="/market" className="market-rail__all">
            {t('market.rail.all')} <i className="fas fa-arrow-right" aria-hidden="true" />
          </Link>
        </div>
      </div>

      <div className="market-rail__track">
        {items.map(l => {
          const firstImg = l.images?.[0]?.url
          return (
          <Link
            key={l.id}
            to={`/market/l/${l.id}?from=rail`}
            className="market-rail__card"
            aria-label={t('market.rail.cardAria', { title: l.title, price: fmt.money(l.price) })}
          >
            <div className="market-rail__thumb">
              <RailPhoto src={firstImg} />
              {RAIL_SLOT_CODES.includes(l.slot) && (
                <span className={`market-rail__slot market-rail__slot--${l.slot}`}>
                  {enumLabel(t, 'railSlot', l.slot)}
                </span>
              )}
            </div>
            <div className="market-rail__body">
              <div className="market-rail__price tnum">{fmt.money(l.price)}</div>
              <div className="market-rail__name" title={l.title}>{l.title}</div>
              <div className="market-rail__seller">
                {l.seller_display || t('common.member')}
              </div>
            </div>
          </Link>
        )})}
      </div>
    </section>
  )
}
