import React, { useState } from 'react'
import { useI18n } from '../i18n'
import { countryOptions, placeChoices, placeOptions, regionFor } from '../lib/countries'

const OTHER = '\u0000other'   // no place can be called this

/* Country, then the state, province or the like from a fixed list, one that has
   a guide already, or (not in the US) one to type. A saved place that means a
   listed one, typed in Chinese say, shows as that one and stays as it is stored.
   `where` is /api/travel/guides/places; `kept` is the place already saved,
   offered even when the lists have moved on. */
export default function PlaceFields({ id, value, onChange, where, kept, required = false }) {
  const { t, lang } = useI18n()
  const [typing, setTyping] = useState(false)
  const { country, city } = value
  const withOwn = (list, own) => (!own || list.includes(own) ? list : [...list, own])
  const inUS = country === 'US'
  const known = where.places.find(p => p.country === country)?.cities || []
  const cities = country ? placeChoices(country, known, kept?.country === country && kept.city) : []
  const picked = cities.includes(city) ? city : regionFor(country, city)
  const own = !inUS && (typing || !cities.length || (city !== '' && !picked))
  const star = required ? ' *' : ''
  return (
    <>
      <label className="form-label fw-medium small" htmlFor={`${id}-country`}>{t('travel.guide.country')}{star}</label>
      <select id={`${id}-country`} className="form-select mb-3" required={required} value={country}
        onChange={e => { setTyping(false); onChange({ country: e.target.value, city: '' }) }}>
        <option value="">{t('travel.guide.pickCountry')}</option>
        {countryOptions(withOwn(where.countries, kept?.country), lang).map(c => <option key={c.code} value={c.code}>{c.name}</option>)}
      </select>
      {country && (
        <>
          <label className="form-label fw-medium small" htmlFor={cities.length ? `${id}-city` : `${id}-city-own`}>
            {t(inUS ? 'travel.guide.state' : 'travel.guide.city')}{star}
          </label>
          {cities.length > 0 && (
            <select id={`${id}-city`} className={`form-select ${own ? 'mb-2' : 'mb-3'}`} required={required} value={own ? OTHER : picked}
              onChange={e => {
                const other = e.target.value === OTHER
                setTyping(other)
                onChange({ country, city: other ? '' : e.target.value })
              }}>
              <option value="">{t(inUS ? 'travel.guide.pickState' : 'travel.guide.pickCity')}</option>
              {placeOptions(country, cities, lang, t).map(c => <option key={c.value} value={c.value}>{c.name}</option>)}
              {!inUS && <option value={OTHER}>{t('travel.guide.otherCity')}</option>}
            </select>
          )}
          {own && (
            <input id={`${id}-city-own`} className="form-control mb-3" required={required} maxLength={60} value={city}
              onChange={e => { setTyping(true); onChange({ country, city: e.target.value }) }}
              aria-label={t('travel.guide.city')} placeholder={t('travel.guide.cityPlaceholder')} />
          )}
        </>
      )}
    </>
  )
}
