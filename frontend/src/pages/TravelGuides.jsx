import React, { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { errText, useI18n, usePageTitle } from '../i18n'
import { pageIcon } from '../nav'
import FramedPhoto from '../components/FramedPhoto'
import { PageHead } from '../components/PageShell'
import TravelTabs from '../components/TravelTabs'
import { countryOptions, placeGroups, placeLabel, placeOptions, regionFor } from '../lib/countries'
import { COVER_ASPECT, COVER_MAX_CROPPED } from '../lib/photoFit'

function GuideCard({ guide: g }) {
  const { t, lang } = useI18n()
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
          <i className="fas fa-map-marker-alt" aria-hidden="true" /> {placeLabel(g.country, g.city, lang, t)} · {t('travel.days', { count: g.num_days, n: g.num_days })}
        </p>
        {g.intro && <p className="tg-card__intro">{g.intro}</p>}
        {g.shared_by && <p className="tg-card__by">{t('travel.guides.by', { name: g.shared_by })}</p>}
      </div>
    </Link>
  )
}

/* /travel/guides: trips people published, newest first. Open to visitors. */
export default function TravelGuides() {
  const { t, lang } = useI18n()
  usePageTitle('travel.guides.tab')
  const [params, setParams] = useSearchParams()   // so coming back from a guide keeps the search
  const country = params.get('country') || ''
  const city = country ? params.get('city') || '' : ''
  const [places, setPlaces] = useState(null)    // null: loading
  const [data, setData] = useState(null)      // { guides, has_more } | { error }
  const [loadingMore, setLoadingMore] = useState(false)
  // One entry for a place, whichever way its guides spell it.
  const chosen = regionFor(country, city) || city
  const groups = placeGroups(country, places?.find(p => p.country === country)?.cities || [])
  const spellings = groups.find(g => g.value === chosen)?.cities || (city ? [city] : [])
  const query = new URLSearchParams([...(country ? [['country', country]] : []), ...spellings.map(c => ['city', c])]).toString()
  const ready = !city || places !== null
  const shown = useRef(query)
  shown.current = query
  const url = offset => `/api/travel/guides?${query}&offset=${offset}`
  const search = next => setParams(next, { replace: true })

  useEffect(() => {
    let alive = true
    api.get('/api/travel/guides/places').then(d => { if (alive) setPlaces(d.ok ? d.places : []) })
    return () => { alive = false }
  }, [])

  useEffect(() => {
    if (!ready) return undefined
    let alive = true
    api.get(url(0)).then(d => { if (alive) setData(d.ok ? d : { error: errText(d, t) }) })
    return () => { alive = false }
  }, [query, ready]) // eslint-disable-line react-hooks/exhaustive-deps

  // Only places that have a guide. One that lost its last guide stays while it
  // is chosen, so the box never shows something other than the search.
  const having = (list, value) => (!value || list.includes(value) ? list : [...list, value])
  const countries = countryOptions(having((places || []).map(p => p.country), country), lang)
  const cities = having(groups.map(g => g.value), chosen)

  async function more() {
    setLoadingMore(true)
    const d = await api.get(url(data.guides.length))
    setLoadingMore(false)
    if (shown.current !== query) return   // the search changed meanwhile
    // One published meanwhile shifts the pages; never show a guide twice.
    if (d.ok) setData(p => ({ ...d, guides: [...p.guides, ...d.guides.filter(g => !p.guides.some(x => x.id === g.id))] }))
  }

  return (
    <div className="page-shell">
      <PageHead title={t('nav.travel')} icon={pageIcon('/travel')} />
      <TravelTabs />
      {countries.length > 0 && (
        <div className="tg-search" role="search" aria-label={t('travel.guides.search')}>
          <select className="form-select" aria-label={t('travel.guide.country')} value={country}
            onChange={e => search(e.target.value ? { country: e.target.value } : {})}>
            <option value="">{t('travel.guides.allCountries')}</option>
            {countries.map(c => <option key={c.code} value={c.code}>{c.name}</option>)}
          </select>
          <select className="form-select" aria-label={t(country === 'US' ? 'travel.guide.state' : 'travel.guide.city')} value={chosen} disabled={!country}
            onChange={e => search(e.target.value ? { country, city: e.target.value } : { country })}>
            <option value="">{t(country === 'US' ? 'travel.guides.allStates' : 'travel.guides.allCities')}</option>
            {placeOptions(country, cities, lang, t).map(c => <option key={c.value} value={c.value}>{c.name}</option>)}
          </select>
          {country && (
            <button type="button" className="btn btn-outline-secondary tp-ibtn" onClick={() => search({})}>
              {t('travel.guides.clear')}
            </button>
          )}
        </div>
      )}
      {!data ? <p className="text-muted">{t('common.loading')}</p>
        : data.error ? <div className="alert alert-danger" role="alert">{data.error}</div>
        : data.guides.length === 0 ? <p className="tg-empty" role="status">{t(query ? 'travel.guides.noMatch' : 'travel.guides.empty')}</p>
        : <div className="tg-grid">{data.guides.map(g => <GuideCard key={g.id} guide={g} />)}</div>}
      {data?.has_more && (
        <button type="button" className="btn btn-outline-secondary tp-ibtn tg-more" onClick={more} disabled={loadingMore}>
          {t('travel.guides.more')}
        </button>
      )}
    </div>
  )
}
