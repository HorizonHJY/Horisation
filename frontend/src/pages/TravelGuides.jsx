import React, { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { errText, useI18n } from '../i18n'
import { pageIcon } from '../nav'
import FramedPhoto from '../components/FramedPhoto'
import { PageHead } from '../components/PageShell'
import TravelTabs from '../components/TravelTabs'
import { COVER_ASPECT, COVER_MAX_CROPPED } from '../lib/photoFit'

function GuideCard({ guide: g }) {
  const { t } = useI18n()
  return (
    <Link className="tg-card" to={`/travel/guides/${g.id}`}>
      <div className="tg-card__image">
        {g.cover_url
          ? <FramedPhoto src={g.cover_url} alt="" loading="lazy" frame={COVER_ASPECT} maxCropped={COVER_MAX_CROPPED} />
          : <i className="fas fa-map-marked-alt" aria-hidden="true" />}
        {g.taken_down && <span className="tg-card__down">{t('travel.guides.takenDown')}</span>}
      </div>
      <div className="tg-card__body">
        <h2 className="tg-card__title">{g.title}</h2>
        <p className="tg-card__meta">
          <i className="fas fa-map-marker-alt" aria-hidden="true" /> {g.city} · {t('travel.days', { count: g.num_days, n: g.num_days })}
        </p>
        {g.intro && <p className="tg-card__intro">{g.intro}</p>}
        {g.shared_by && <p className="tg-card__by">{t('travel.guides.by', { name: g.shared_by })}</p>}
      </div>
    </Link>
  )
}

/* /travel/guides: trips people published, newest first. Open to visitors. */
export default function TravelGuides() {
  const { t } = useI18n()
  const [params, setParams] = useSearchParams()
  const city = params.get('city') || ''
  const [text, setText] = useState(city)
  const [data, setData] = useState(null)      // { guides, has_more } | { error }
  const [loadingMore, setLoadingMore] = useState(false)
  const shown = useRef(city)
  shown.current = city
  const url = offset => `/api/travel/guides?city=${encodeURIComponent(city)}&offset=${offset}`

  // The search lives in the URL, so coming back from a guide keeps it.
  useEffect(() => {
    if (text.trim() === city) return undefined
    const id = setTimeout(() => setParams(text.trim() ? { city: text.trim() } : {}, { replace: true }), 300)
    return () => clearTimeout(id)
  }, [text]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    let alive = true
    api.get(url(0)).then(d => { if (alive) setData(d.ok ? d : { error: errText(d, t) }) })
    return () => { alive = false }
  }, [city]) // eslint-disable-line react-hooks/exhaustive-deps

  async function more() {
    setLoadingMore(true)
    const d = await api.get(url(data.guides.length))
    setLoadingMore(false)
    if (shown.current !== city) return   // the search changed meanwhile
    // One published meanwhile shifts the pages; never show a guide twice.
    if (d.ok) setData(p => ({ ...d, guides: [...p.guides, ...d.guides.filter(g => !p.guides.some(x => x.id === g.id))] }))
  }

  return (
    <div className="page-shell">
      <PageHead title={t('nav.travel')} icon={pageIcon('/travel')} />
      <TravelTabs />
      <input type="search" className="form-control tg-search" value={text} onChange={e => setText(e.target.value)}
        aria-label={t('travel.guides.search')} placeholder={t('travel.guides.search')} maxLength={60} />
      {!data ? <p className="text-muted">{t('common.loading')}</p>
        : data.error ? <div className="alert alert-danger" role="alert">{data.error}</div>
        : data.guides.length === 0 ? <p className="tg-empty" role="status">{t(city ? 'travel.guides.noMatch' : 'travel.guides.empty', { city })}</p>
        : <div className="tg-grid">{data.guides.map(g => <GuideCard key={g.id} guide={g} />)}</div>}
      {data?.has_more && (
        <button type="button" className="btn btn-outline-secondary tp-ibtn tg-more" onClick={more} disabled={loadingMore}>
          {t('travel.guides.more')}
        </button>
      )}
    </div>
  )
}
