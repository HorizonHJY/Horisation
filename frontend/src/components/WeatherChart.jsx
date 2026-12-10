import React, { useEffect, useRef, useState } from 'react'
import createPlotlyComponent from 'react-plotly.js/factory'
import Plotly from 'plotly.js-basic-dist'
import { useI18n } from '../i18n'

/**
 * 30-day rolling temperature chart for the home page.
 * One API call → double line (hi red, lo blue), dual-unit tooltip, a dotted
 * "today" marker so forecast reads differently from history.
 *
 * basic-dist cuts bundle ~400kB → ~130kB; we don't need maps or heatmaps.
 */

const Plot = createPlotlyComponent(Plotly)

const RED  = '#dc3545'
const BLUE = '#0d6efd'
const MUTED = '#94a3b8'

const UNIT_KEY = 'archbay.weather.unit'

// WMO weather code → symbol + dictionary key for the short label.
function wmoInfo(code) {
  const c = Number(code)
  if (c === 0) return { sym: '☀️', key: 'weather.condition.clear' }
  if (c === 1) return { sym: '⛅', key: 'weather.condition.mostlyClear' }
  if (c === 2 || c === 3) return { sym: '☁️', key: 'weather.condition.overcast' }
  if (c === 45 || c === 48) return { sym: '🌫️', key: 'weather.condition.fog' }
  if (c >= 51 && c <= 57) return { sym: '🌦️', key: 'weather.condition.drizzle' }
  if (c >= 61 && c <= 67) return { sym: '🌧️', key: 'weather.condition.rain' }
  if (c >= 71 && c <= 77) return { sym: '❄️', key: 'weather.condition.snow' }
  if (c >= 80 && c <= 82) return { sym: '🌧️', key: 'weather.condition.showers' }
  if (c === 85 || c === 86) return { sym: '🌨️', key: 'weather.condition.snow' }
  if (c >= 95 && c <= 99) return { sym: '⛈️', key: 'weather.condition.thunderstorm' }
  return { sym: '·', key: null }
}

function readUnit() {
  try {
    const v = localStorage.getItem(UNIT_KEY)
    return v === 'f' ? 'f' : 'c'
  } catch { return 'c' }
}

export default function WeatherChart() {
  const { t } = useI18n()
  const [data, setData] = useState(null)
  const [err, setErr] = useState('')
  const [unit, setUnit] = useState(readUnit)
  const wrapRef = useRef(null)
  const [width, setWidth] = useState(0)

  useEffect(() => {
    fetch('/api/weather/history', { credentials: 'include' })
      .then(r => r.json())
      .then(d => d.ok ? setData(d) : setErr(d.error || 'failed'))
      .catch(() => setErr('failed'))
  }, [])

  useEffect(() => {
    try { localStorage.setItem(UNIT_KEY, unit) } catch {}
  }, [unit])

  // Keep the chart responsive to its wrapper width — Plotly's `autosize` works,
  // but only re-measures on window.resize, not on sidebar toggles.
  useEffect(() => {
    if (!wrapRef.current) return
    const ro = new ResizeObserver(entries => {
      for (const e of entries) setWidth(Math.round(e.contentRect.width))
    })
    ro.observe(wrapRef.current)
    return () => ro.disconnect()
  }, [])

  if (err) return <div className="small text-muted py-3">{t('weather.chartFailed')}</div>
  if (!data) return <div className="small text-muted py-3">{t('weather.trendLoading')}</div>

  const pts = data.points || []
  const dates = pts.map(p => p.date)
  const useC = unit === 'c'
  const hi = pts.map(p => useC ? p.hi_c : p.hi_f)
  const lo = pts.map(p => useC ? p.lo_c : p.lo_f)
  const suffix = useC ? '°C' : '°F'

  // Tooltip text with both units.
  const fcst = ' ' + t('weather.forecastTag')
  const hiText = pts.map(p => `${p.hi_c}°C / ${p.hi_f}°F${p.is_forecast ? fcst : ''}`)
  const loText = pts.map(p => `${p.lo_c}°C / ${p.lo_f}°F${p.is_forecast ? fcst : ''}`)
  const highLabel = t('weather.legendHigh')
  const lowLabel = t('weather.legendLow')

  // Forecast portion gets dashed line; history is solid. Plotly can't dash
  // part of a single trace, so split: solid history + dashed forecast, with
  // today appearing in both so the line joins visually.
  const todayIdx = pts.findIndex(p => p.is_today)
  const splitAt  = todayIdx >= 0 ? todayIdx + 1 : pts.length  // include today in history

  const traces = [
    { // History HIGH
      x: dates.slice(0, splitAt), y: hi.slice(0, splitAt), text: hiText.slice(0, splitAt),
      name: highLabel, type: 'scatter', mode: 'lines+markers',
      line: { color: RED, width: 2 }, marker: { size: 5, color: RED },
      hovertemplate: `%{x}<br>${highLabel}: %{text}<extra></extra>`,
    },
    { // History LOW
      x: dates.slice(0, splitAt), y: lo.slice(0, splitAt), text: loText.slice(0, splitAt),
      name: lowLabel, type: 'scatter', mode: 'lines+markers',
      line: { color: BLUE, width: 2 }, marker: { size: 5, color: BLUE },
      hovertemplate: `%{x}<br>${lowLabel}: %{text}<extra></extra>`,
    },
  ]

  if (splitAt < pts.length) {
    // Overlap the join point so the forecast line connects to today.
    const fStart = Math.max(0, splitAt - 1)
    traces.push(
      { // Forecast HIGH
        x: dates.slice(fStart), y: hi.slice(fStart), text: hiText.slice(fStart),
        name: highLabel, type: 'scatter', mode: 'lines+markers',
        line: { color: RED, width: 2, dash: 'dot' }, marker: { size: 5, color: RED, symbol: 'diamond' },
        showlegend: false,
        hovertemplate: `%{x}<br>${highLabel}: %{text}<extra></extra>`,
      },
      { // Forecast LOW
        x: dates.slice(fStart), y: lo.slice(fStart), text: loText.slice(fStart),
        name: lowLabel, type: 'scatter', mode: 'lines+markers',
        line: { color: BLUE, width: 2, dash: 'dot' }, marker: { size: 5, color: BLUE, symbol: 'diamond' },
        showlegend: false,
        hovertemplate: `%{x}<br>${lowLabel}: %{text}<extra></extra>`,
      },
    )
  }

  const layout = {
    autosize: true,
    height: 260,
    margin: { l: 36, r: 12, t: 8, b: 32 },
    showlegend: true,
    legend: { orientation: 'h', y: 1.12, x: 0, bgcolor: 'rgba(0,0,0,0)' },
    hovermode: 'x unified',
    plot_bgcolor:  'rgba(0,0,0,0)',
    paper_bgcolor: 'rgba(0,0,0,0)',
    xaxis: {
      type: 'date', tickformat: t('weather.tickFormat'),
      gridcolor: 'rgba(0,0,0,.05)', zeroline: false,
      tickfont: { size: 11, color: MUTED },
    },
    yaxis: {
      ticksuffix: suffix,
      title: { text: suffix, font: { size: 11, color: MUTED } },
      gridcolor: 'rgba(0,0,0,.08)', zeroline: false,
      tickfont: { size: 11, color: MUTED },
    },
    shapes: todayIdx >= 0 ? [{
      type: 'line', xref: 'x', yref: 'paper',
      x0: dates[todayIdx], x1: dates[todayIdx], y0: 0, y1: 1,
      line: { color: MUTED, width: 1, dash: 'dot' },
    }] : [],
    annotations: todayIdx >= 0 ? [{
      x: dates[todayIdx], y: 1, xref: 'x', yref: 'paper',
      text: t('weather.today'), showarrow: false, font: { size: 10, color: MUTED },
      yshift: 10,
    }] : [],
  }

  const config = {
    displayModeBar: false,
    responsive: true,
    staticPlot: false,
  }

  return (
    <div ref={wrapRef} className="weather-chart">
      <div className="weather-chart-head">
        <div className="weather-unit-toggle" role="group" aria-label={t('weather.unitAria')}>
          <button type="button"
                  className={`weather-unit-btn${useC ? ' is-active' : ''}`}
                  aria-pressed={useC}
                  onClick={() => setUnit('c')}>°C</button>
          <button type="button"
                  className={`weather-unit-btn${!useC ? ' is-active' : ''}`}
                  aria-pressed={!useC}
                  onClick={() => setUnit('f')}>°F</button>
        </div>
      </div>
      <Plot data={traces} layout={layout} config={config} useResizeHandler
            style={{ width: '100%', height: 260 }} />
      <div className="weather-strip" aria-label={t('weather.dailyAria')} style={{ marginLeft: 36, marginRight: 12 }}>
        {pts.map((p, i) => {
          const info = wmoInfo(p.wmo)
          const label = info.key ? t(info.key) : '—'
          const tip = `${p.date} ${label}${p.is_forecast ? fcst : ''}`
          const cls = [
            'weather-strip-cell',
            p.is_today ? 'is-today' : '',
            p.is_forecast ? 'is-forecast' : '',
            i % 2 === 1 ? 'is-alt' : '',
          ].filter(Boolean).join(' ')
          return (
            <div key={p.date} className={cls} title={tip} aria-label={tip}>
              <span className="weather-strip-sym">{info.sym}</span>
              {p.is_forecast && <span className="weather-strip-dot" aria-hidden="true" />}
            </div>
          )
        })}
      </div>
      {width > 0 && <span className="visually-hidden">{width}px</span>}
    </div>
  )
}
