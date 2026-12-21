import React, { useState, useEffect, useCallback, lazy, Suspense } from 'react'
import { useI18n } from '../i18n'

// Plotly is ~130 kB, so the 30-day chart is still lazy — nothing renders
// unless the user opens it.
const WeatherChart = lazy(() => import('./WeatherChart'))

/* The home page leads with the shelf photos, so the weather is a greeting and
   one line of text — no illustration box, no card frame. The animated SVG
   scenes (and their `.wc-` keyframes) are gone: they owned the first screen
   without saying anything the line does not already say. */

function chicagoHour() {
  return Number(new Date().toLocaleString('en-US',
    { timeZone: 'America/Chicago', hour: 'numeric', hour12: false }))
}

function greetingKey() {
  const h = chicagoHour()
  if (h < 12) return 'weather.greetingMorning'
  if (h < 18) return 'weather.greetingAfternoon'
  return 'weather.greetingEvening'
}

export default function WeatherCard({ name }) {
  const { t, fmt } = useI18n()
  // The weather API returns English condition labels. Map the common WMO
  // families to dictionary keys so a zh switch does not leave "Partly cloudy"
  // in the middle of Chinese copy; unknown labels fall back to the raw value.
  const conditionLabel = (label) => {
    if (!label) return ''
    const s = label.toLowerCase()
    if (s.includes('thunder')) return t('weather.condition.thunderstorm')
    if (s.includes('snow')) return t('weather.condition.snow')
    if (s.includes('rain') || s.includes('drizzle')) return t('weather.condition.rain')
    if (s.includes('fog')) return t('weather.condition.fog')
    if (s.includes('overcast')) return t('weather.condition.overcast')
    if (s.includes('partly')) return t('weather.condition.partlyCloudy')
    if (s.includes('mostly clear')) return t('weather.condition.mostlyClear')
    if (s.includes('clear')) return t('weather.condition.clear')
    return label
  }
  const [weather, setWeather] = useState(null)
  const [failed, setFailed]   = useState(false)
  const [showChart, setShowChart] = useState(false)

  const fetchWeather = useCallback(async () => {
    try {
      const resp = await fetch('/api/weather', { credentials: 'include' })
      const data = await resp.json()
      if (data.ok) { setWeather(data); setFailed(false) }
      else         { setFailed(true) }
    } catch {
      setFailed(true)
    }
  }, [])

  useEffect(() => {
    fetchWeather()
    const interval = setInterval(fetchWeather, 10 * 60 * 1000)
    return () => clearInterval(interval)
  }, [fetchWeather])

  const hasData  = !!weather && weather.temp_f != null
  // Always compute the greeting on the client so language switches pick it
  // up without reloading. The backend still returns one, but we don't rely
  // on its locale.
  const greeting = t(greetingKey(), { name })
  const date     = fmt.weekdayDate(new Date().toISOString())

  // One line, dot-separated. Loading and failure keep the same shape so the
  // first screen never reflows when the fetch settles.
  const parts = [date]
  if (hasData) {
    if (weather.city) parts.push(weather.city)
    parts.push(`${weather.temp_f}°F ${conditionLabel(weather.label)}`.trim())
    const tm = weather.tomorrow
    if (tm && tm.high_f != null) {
      parts.push(tm.low_f != null
        ? t('weather.tomorrowLine', {
            label: conditionLabel(tm.label), hi: tm.high_f, lo: tm.low_f,
          })
        : `${t('weather.tomorrow')} ${conditionLabel(tm.label)} ${tm.high_f}°`.trim())
    }
  } else {
    parts.push(failed ? t('weather.unavailable') : t('weather.loading'))
  }

  return (
    <header className="home-hero">
      {/* First heading on the page, so h1 — the greeting is the page title. */}
      <h1 className="home-hero__greeting">{greeting}</h1>
      <p className="home-hero__line">{parts.join(' · ')}</p>

      <button type="button" className="wg-trend-toggle home-hero__trend"
              onClick={() => setShowChart(v => !v)}
              aria-expanded={showChart}>
        {showChart ? t('weather.trendHide') : t('weather.trendShow')}
        <span className="wg-trend-caret" aria-hidden="true">{showChart ? '⌃' : '⌄'}</span>
      </button>
      {showChart && (
        <Suspense fallback={<div className="small text-muted py-3">{t('weather.trendLoading')}</div>}>
          <WeatherChart />
        </Suspense>
      )}
    </header>
  )
}
