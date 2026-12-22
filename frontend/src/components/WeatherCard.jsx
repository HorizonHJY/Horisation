/*
From Uiverse.io by zanina-yassine - https://uiverse.io/zanina-yassine/neat-starfish-50
MIT License, Copyright (c) zanina-yassine (Yassine Zanina)

From Uiverse.io by sahilxkhadka - https://uiverse.io/sahilxkhadka/rotten-sloth-50
MIT License, Copyright (c) sahilxkhadka (Sahil Khadka)
*/
import React, { useState, useEffect, useCallback, lazy, Suspense } from 'react'
import { useI18n } from '../i18n'

import WeatherScene from './WeatherScene'
import './WeatherCard.css'
import { sceneFor, conditionFromWmo, isNight, condKey } from '../lib/weatherScene'
import { temperature, useTempUnit } from '../lib/weatherUnit'

// Plotly is ~130 kB, so the 30-day chart is still lazy — nothing renders
// unless the user opens it.
const WeatherChart = lazy(() => import('./WeatherChart'))

export function WeatherCardView({ data, scene, night, unit, onToggleUnit, now = new Date() }) {
  const { t, fmt } = useI18n()
  const hi = temperature(data.tomorrow, 'high', unit),
    lo = temperature(data.tomorrow, 'low', unit)
  const summary =
    hi == null ? 'weather.summaryNoTomorrow' : lo == null ? 'weather.summaryNoLow' : 'weather.summary'
  const c = t('weather.unitC'),
    f = t('weather.unitF')
  return (
    <div className="awc-card" data-scene={scene} data-night={night && scene.endsWith('-night')}>
      {scene === 'thunderstorm' && <div className="awc-flash" />}
      <WeatherScene scene={scene} />
      <div className="awc-text">
        <div className="awc-head">
          {fmt.weekdayDate(now.toISOString())} · {t(condKey(scene.replace(/-night$/, '')))}
          <div className="awc-city">{data.city}</div>
          <div className="awc-small">
            {t(summary, {
              hi,
              lo,
              feels: temperature(data, 'feels_like', unit) ?? '—',
              cond: t(condKey(conditionFromWmo(data.tomorrow?.wmo))),
            })}
          </div>
        </div>
        <div className="awc-foot">
          <span className="awc-temp">{temperature(data, 'temp', unit)}°</span>
          <button
            className="awc-unit"
            type="button"
            onClick={onToggleUnit}
            aria-label={t('weather.unitSwitchTo', { unit: unit === 'c' ? f : c })}
          >
            {unit === 'c' ? c : f}
          </button>
        </div>
      </div>
    </div>
  )
}
export default function WeatherCard() {
  const { t } = useI18n()
  const [unit, toggle] = useTempUnit()
  const [now, setNow] = useState(() => new Date())
  useEffect(() => {
    const timer = setInterval(() => setNow(new Date()), 60000)
    return () => clearInterval(timer)
  }, [])
  const [weather, setWeather] = useState(null)
  const [failed, setFailed] = useState(false)
  const [showChart, setShowChart] = useState(false)

  const fetchWeather = useCallback(async () => {
    try {
      const resp = await fetch('/api/weather', { credentials: 'include' })
      const data = await resp.json()
      if (data.ok) {
        setWeather(data)
        setFailed(false)
      } else {
        setFailed(true)
      }
    } catch {
      setFailed(true)
    }
  }, [])

  useEffect(() => {
    fetchWeather()
    const interval = setInterval(fetchWeather, 10 * 60 * 1000)
    return () => clearInterval(interval)
  }, [fetchWeather])

  const night = isNight(now, weather?.sunrise, weather?.sunset)
  return (
    <section className="awc-section">
      {temperature(weather, 'temp', unit) != null ? (
        <WeatherCardView
          data={weather}
          now={now}
          night={night}
          unit={unit}
          onToggleUnit={toggle}
          scene={sceneFor({
            wmo: weather.wmo,
            wind: weather.wind_speed_kmh,
            gust: weather.wind_gusts_kmh,
            night,
          })}
        />
      ) : (
        <div className="awc-card">{t(failed ? 'weather.unavailable' : 'weather.loading')}</div>
      )}
      <button
        type="button"
        className="wg-trend-toggle"
        onClick={() => setShowChart((v) => !v)}
        aria-expanded={showChart}
      >
        {showChart ? t('weather.trendHide') : t('weather.trendShow')}
        <span className="wg-trend-caret" aria-hidden="true">
          {showChart ? '⌃' : '⌄'}
        </span>
      </button>
      {showChart && (
        <Suspense fallback={<div className="small text-muted py-3">{t('weather.trendLoading')}</div>}>
          <WeatherChart />
        </Suspense>
      )}
    </section>
  )
}
