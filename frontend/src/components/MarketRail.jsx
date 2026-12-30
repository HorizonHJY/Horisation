import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useAuth } from '../App'
import { useI18n } from '../i18n'
import StallStack from './StallStack'
import { chicagoDay, readRound, remaining } from '../lib/swipe'

export default function MarketRail({ onReady }) {
  const { t } = useI18n()
  const { user } = useAuth()
  const [items, setItems] = useState(null)   // null = loading

  useEffect(() => {
    let cancelled = false
    api.get('/api/market/rail/deck').then(d => {
      if (cancelled) return
      setItems(d.ok && Array.isArray(d.items) ? d.items : [])
      onReady()
    })
    return () => { cancelled = true }
  }, [])

  if (!items?.length) return null
  // The top card is the one /market/swipe opens on.
  const left = remaining(items, readRound(chicagoDay(), user?.username))

  return (
    <section className="market-rail" aria-label={t('market.rail.title')}>
      <div className="market-rail__head">
        <h2 className="home-title">{t('market.rail.title')}</h2>
        <Link to="/market" className="market-rail__all">
          {t('market.rail.all')} <i className="fas fa-arrow-right" aria-hidden="true" />
        </Link>
      </div>
      <StallStack items={left.length ? left : items} />
    </section>
  )
}
