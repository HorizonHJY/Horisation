import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../api'
import { errText, useI18n } from '../../i18n'
import { chartGeometry, createHistoryStore, priceStats } from '../../lib/farmPrices'

const RANGES = [{ days: 7, key: 'farm.history.week' }, { days: 30, key: 'farm.history.month' }]
const HEIGHT = 190
const store = createHistoryStore(path => api.get(path))

// Inline SVG, not Plotly: one series of 7 or 30 whole numbers does not justify
// pulling the chart library into the farm. Nothing here animates.
function PriceLine({ points, crop }) {
  const { t, fmt } = useI18n()
  const box = useRef(null)
  const [width, setWidth] = useState(0)
  const last = points.length - 1
  const [picked, setPicked] = useState(last)
  useLayoutEffect(() => {
    const node = box.current
    setWidth(node.clientWidth)
    const observer = new ResizeObserver(() => setWidth(node.clientWidth))
    observer.observe(node)
    return () => observer.disconnect()
  }, [])
  const chart = useMemo(() => width ? chartGeometry(points, { width, height: HEIGHT }) : null, [points, width])
  const pick = event => chart && setPicked(chart.indexAt(event.clientX - box.current.getBoundingClientRect().left))
  const onKeyDown = event => {
    const next = { ArrowLeft: picked - 1, ArrowDown: picked - 1, ArrowRight: picked + 1, ArrowUp: picked + 1, Home: 0, End: last }[event.key]
    if (next == null) return
    event.preventDefault()
    setPicked(Math.min(last, Math.max(0, next)))
  }
  const point = points[picked], dot = chart?.dots[picked]
  const reading = t('farm.history.point', { day: fmt.monthDay(point.day), n: point.price })
  return <>
    <p className="farm-history-reading" aria-hidden="true">{reading}</p>
    <div ref={box} className="farm-history-chart" role="slider" tabIndex={0} aria-label={t('farm.history.chart', { crop })} aria-orientation="horizontal"
      aria-valuemin={0} aria-valuemax={last} aria-valuenow={picked} aria-valuetext={reading}
      onKeyDown={onKeyDown} onPointerDown={pick} onPointerMove={pick} onPointerLeave={event => { if (event.pointerType === 'mouse') setPicked(last) }}>
      {chart && <svg width={width} height={HEIGHT} viewBox={`0 0 ${width} ${HEIGHT}`} aria-hidden="true" focusable="false">
        {chart.yTicks.map(tick => <g key={tick.value}><line className="farm-history-grid" x1={chart.left} x2={chart.right} y1={tick.y} y2={tick.y} /><text x={chart.left - 8} y={tick.y + 4} textAnchor="end">{tick.value}</text></g>)}
        {chart.xTicks.map(tick => <text key={tick.index} x={tick.x} y={HEIGHT - 6} textAnchor="middle" data-day-label>{fmt.monthDay(points[tick.index].day)}</text>)}
        <line className="farm-history-guide" x1={dot.x} x2={dot.x} y1={chart.top} y2={chart.bottom} />
        <path className="farm-history-line" d={chart.line} />
        {points.length <= 7 && chart.dots.map((d, i) => <circle key={i} className="farm-history-dot" cx={d.x} cy={d.y} r="3" />)}
        <circle className="farm-history-dot farm-history-dot--picked" cx={dot.x} cy={dot.y} r="5.5" />
      </svg>}
    </div>
  </>
}

export default function PriceHistory({ crop, day, days, onDays }) {
  const { t, fmt } = useI18n()
  const name = t(`farm.crop.${crop}`)
  const key = `${day}|${crop}|${days}`
  const [answer, setAnswer] = useState(null)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    let live = true
    store.load(crop, days, day).then(result => { if (live) setAnswer({ key, result }) })
    return () => { live = false }
  }, [crop, days, day, key, attempt])
  // An answer for another crop, range or day is never drawn under this one.
  const result = store.peek(crop, days, day) || (answer?.key === key ? answer.result : null)
  const stats = result?.ok ? priceStats(result.points) : null
  const direction = stats ? Math.sign(stats.change) : 0
  const shown = result?.ok ? result.points.length : 0
  const n = stats ? Math.abs(stats.change).toFixed(1) : 0
  return <div className="farm-history" role="group" aria-label={t('farm.history.title', { crop: name })}>
    <div className="farm-history-head">
      <strong>{t('farm.history.title', { crop: name })}</strong>
      <div className="farm-history-ranges" role="group" aria-label={t('farm.history.range')}>
        {RANGES.map(range => <button key={range.days} type="button" aria-pressed={range.days === days} data-days={range.days} onClick={() => onDays(range.days)}>{t(range.key)}</button>)}
      </div>
    </div>
    <div className="farm-history-body" aria-busy={!result}>
      {!result && <p role="status">{t('farm.history.loading')}</p>}
      {result && !result.ok && <div><p role="alert">{errText(result, t)}</p><button type="button" onClick={() => { setAnswer(null); setAttempt(a => a + 1) }}>{t('farm.retry')}</button></div>}
      {result?.ok && !shown && <p>{t('farm.history.empty')}</p>}
      {stats && <>
        <dl className="farm-history-stats">
          <div><dt>{t('farm.prices.today')}</dt><dd>{stats.last}</dd></div>
          <div><dt>{t('farm.history.low')}</dt><dd>{stats.min}</dd></div>
          <div><dt>{t('farm.history.high')}</dt><dd>{stats.max}</dd></div>
          {shown > 1 && <div><dt>{t('farm.history.change', { days: shown })}</dt><dd><span aria-hidden="true">{direction ? `${direction > 0 ? '↑' : '↓'} ${n}%` : '—'}</span><span className="visually-hidden">{t(`farm.prices.${direction > 0 ? 'up' : direction < 0 ? 'down' : 'unchanged'}`, { n })}</span></dd></div>}
        </dl>
        <PriceLine key={key} points={result.points} crop={name} />
        {shown < days && <p className="farm-hint farm-history-since">{t('farm.history.since', { day: fmt.monthDay(result.points[0].day) })}</p>}
        <details className="farm-history-table">
          <summary>{t('farm.history.table')}</summary>
          <table>
            <caption className="visually-hidden">{t('farm.history.title', { crop: name })}</caption>
            <thead><tr><th scope="col">{t('farm.history.day')}</th><th scope="col">{t('farm.history.price')}</th></tr></thead>
            <tbody>{[...result.points].reverse().map(p => <tr key={p.day}><th scope="row">{fmt.weekdayDate(p.day)}</th><td>{p.price}</td></tr>)}</tbody>
          </table>
        </details>
      </>}
    </div>
  </div>
}
