import React, { useEffect, useRef, useState } from 'react'
import createPlotlyComponent from 'react-plotly.js/factory'
import Plotly from 'plotly.js-basic-dist'
import { useI18n } from '../i18n'

import { temperature, useTempUnit } from '../lib/weatherUnit'
import { conditionFromWmo, condKey } from '../lib/weatherScene'
import { trendInsight, rangeOf } from '../lib/weatherTrend'

const Plot = createPlotlyComponent(Plotly)
const HIGH = '#DD8452',
  LOW = '#4C72B0'
function wmoInfo(code) {
  const c = conditionFromWmo(code)
  const symbols = {
    clear: '☀️',
    'partly-cloudy': '⛅',
    overcast: '☁️',
    fog: '🌫️',
    rain: '🌧️',
    snow: '❄️',
    sleet: '🌨️',
    thunderstorm: '⛈️',
    hail: '🧊',
  }
  return { sym: symbols[c] ?? symbols[c.split('-')[0]], key: condKey(c) }
}
export default function WeatherChart() {
  const { t } = useI18n()
  const [data, setData] = useState(null)
  const [err, setErr] = useState('')
  const [unit] = useTempUnit()
  const wrapRef = useRef(null)
  const [width, setWidth] = useState(0)

  useEffect(() => {
    fetch('/api/weather/history', { credentials: 'include' })
      .then((r) => r.json())
      .then((d) => (d.ok ? setData(d) : setErr(d.error || 'failed')))
      .catch(() => setErr('failed'))
  }, [])

  // Keep the chart responsive to its wrapper width — Plotly's `autosize` works,
  // but only re-measures on window.resize, not on sidebar toggles.
  useEffect(() => {
    if (!wrapRef.current) return
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) setWidth(Math.round(e.contentRect.width))
    })
    ro.observe(wrapRef.current)
    return () => ro.disconnect()
  }, [data])

  if (err) return <div className="small text-muted py-3">{t('weather.chartFailed')}</div>
  if (!data) return <div className="small text-muted py-3">{t('weather.trendLoading')}</div>

  const pts = data.points || []
  const dates = pts.map((p) => p.date)
  const hi = pts.map((p) => temperature(p, 'hi', unit))
  const lo = pts.map((p) => temperature(p, 'lo', unit))
  const suffix = unit === 'c' ? '°C' : '°F'
  const { kind, delta } = trendInsight(pts, unit)
  const titles = {
    warmer: 'weather.chartTitleWarmer',
    colder: 'weather.chartTitleColder',
    flat: 'weather.chartTitleFlat',
  }
  const root = document.documentElement
  const MUTED = getComputedStyle(root).getPropertyValue('--text-muted').trim() || '#94a3b8'
  const compact = width <= 560
  const fcst = ' ' + t('weather.forecastTag')
  const tags = pts.map((p) => (p.is_forecast ? fcst : ''))
  const highLabel = t('weather.legendHigh')
  const lowLabel = t('weather.legendLow')

  // Forecast portion gets dashed line; history is solid. Plotly can't dash
  // part of a single trace, so split: solid history + dashed forecast, with
  // today appearing in both so the line joins visually.
  const todayIdx = pts.findIndex((p) => p.is_today)
  const splitAt = todayIdx >= 0 ? todayIdx + 1 : pts.length // include today in history

  const traces = [
    {
      // History HIGH
      x: dates.slice(0, splitAt),
      y: hi.slice(0, splitAt),
      text: tags.slice(0, splitAt),
      name: highLabel,
      type: 'scatter',
      mode: 'lines+markers',
      line: { color: HIGH, width: 2 },
      marker: { size: 5, color: HIGH },
      hovertemplate: `${highLabel}: %{y:.0f}°%{text}<extra></extra>`,
    },
    {
      // History LOW
      x: dates.slice(0, splitAt),
      y: lo.slice(0, splitAt),
      text: tags.slice(0, splitAt),
      name: lowLabel,
      type: 'scatter',
      mode: 'lines+markers',
      line: { color: LOW, width: 2 },
      marker: { size: 5, color: LOW },
      hovertemplate: `${lowLabel}: %{y:.0f}°%{text}<extra></extra>`,
    },
  ]

  if (splitAt < pts.length) {
    // Overlap the join point so the forecast line connects to today.
    const fStart = Math.max(0, splitAt - 1)
    traces.push(
      {
        // Forecast HIGH
        x: dates.slice(fStart),
        y: hi.slice(fStart),
        text: tags.slice(fStart),
        name: highLabel,
        type: 'scatter',
        mode: 'lines+markers',
        line: { color: HIGH, width: 2, dash: 'dash' },
        marker: { size: 5, color: HIGH, symbol: 'diamond' },
        showlegend: false,
        hovertemplate: `${highLabel}: %{y:.0f}°%{text}<extra></extra>`,
      },
      {
        // Forecast LOW
        x: dates.slice(fStart),
        y: lo.slice(fStart),
        text: tags.slice(fStart),
        name: lowLabel,
        type: 'scatter',
        mode: 'lines+markers',
        line: { color: LOW, width: 2, dash: 'dash' },
        marker: { size: 5, color: LOW, symbol: 'diamond' },
        showlegend: false,
        hovertemplate: `${lowLabel}: %{y:.0f}°%{text}<extra></extra>`,
      },
    )
  }

  const layout = {
    autosize: true,
    height: compact ? 220 : 260,
    dragmode: false,
    font: { color: MUTED },
    margin: { l: 54, r: 16, t: 54, b: 32 },
    showlegend: true,
    legend: { orientation: 'h', y: 1.22, x: 0, bgcolor: 'rgba(0,0,0,0)' },
    hovermode: 'x unified',
    plot_bgcolor: 'rgba(0,0,0,0)',
    paper_bgcolor: 'rgba(0,0,0,0)',
    xaxis: {
      type: 'date',
      tickformat: t('weather.tickFormat'),
      showgrid: false,
      nticks: compact ? 6 : 10,
      zeroline: false,
      tickfont: { size: 11, color: MUTED },
    },
    yaxis: {
      ticksuffix: '°',
      tickformat: '.0f',
      title: { text: suffix, font: { size: 11, color: MUTED } },
      gridcolor: root.dataset.theme === 'dark' ? 'rgba(255,255,255,.15)' : 'rgba(0,0,0,.06)',
      zeroline: false,
      tickfont: { size: 11, color: MUTED },
    },
    shapes:
      todayIdx >= 0
        ? [
            {
              type: 'line',
              xref: 'x',
              yref: 'paper',
              x0: dates[todayIdx],
              x1: dates[todayIdx],
              y0: 0,
              y1: 1,
              line: { color: MUTED, width: 1, dash: 'dot' },
            },
          ]
        : [],
    annotations:
      todayIdx >= 0
        ? [
            {
              x: dates[todayIdx],
              y: 1,
              xref: 'x',
              yref: 'paper',
              text: t('weather.today'),
              showarrow: false,
              font: { size: 10, color: MUTED },
              yshift: 10,
            },
          ]
        : [],
  }

  const config = {
    scrollZoom: false,
    displayModeBar: false,
    responsive: true,
    staticPlot: false,
  }

  return (
    <div ref={wrapRef} className="weather-chart">
      <h3 className="awc-chart-title">{t(titles[kind], { delta })}</h3>
      <p className="awc-chart-sub">{t('weather.chartSub', { city: data.city })}</p>
      <div role="img" aria-label={t('weather.chartAria', rangeOf(pts, unit))}>
        <Plot
          data={traces}
          layout={layout}
          config={config}
          useResizeHandler
          style={{ width: '100%', height: layout.height }}
        />
      </div>
      <table className="visually-hidden">
        <thead>
          <tr>
            <th>{t('weather.tableDate')}</th>
            <th>
              {t('weather.tableHigh')} {suffix}
            </th>
            <th>
              {t('weather.tableLow')} {suffix}
            </th>
          </tr>
        </thead>
        <tbody>
          {pts.map((p, i) => (
            <tr key={p.date}>
              <th>{p.date}</th>
              {[hi[i], lo[i]].map((v, j) => (
                <td key={j}>{v == null ? '—' : Math.round(v) + suffix}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div
        className="weather-strip"
        aria-label={t('weather.dailyAria')}
        style={{ marginLeft: 54, marginRight: 16 }}
      >
        {pts.map((p, i) => {
          const info = wmoInfo(p.wmo)
          const label = info.key ? t(info.key) : '—'
          const tip = `${p.date} ${label}${p.is_forecast ? fcst : ''}`
          const cls = [
            'weather-strip-cell',
            p.is_today ? 'is-today' : '',
            p.is_forecast ? 'is-forecast' : '',
            i % 2 === 1 ? 'is-alt' : '',
          ]
            .filter(Boolean)
            .join(' ')
          return (
            <div key={p.date} className={cls} title={tip} aria-label={tip}>
              <span className="weather-strip-sym">{info.sym}</span>
              {p.is_forecast && <span className="weather-strip-dot" aria-hidden="true" />}
            </div>
          )
        })}
      </div>
    </div>
  )
}
