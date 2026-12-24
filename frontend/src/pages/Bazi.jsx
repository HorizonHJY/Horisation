import { useCallback, useEffect, useRef, useState } from 'react'
import { PageIcon } from '../components/PageShell'
import { pageIcon } from '../nav'
import { api } from '../api'
import { useI18n } from '../i18n/index.jsx'
import HandLoader from '../components/HandLoader'
import BaziCompat from './BaziCompat'
import BaziAsk from './BaziAsk'

import ReadingFeedback from '../components/ReadingFeedback'

/**
 * Four Pillars (BaZi) — cast a chart, then have it read.
 *
 * The chart is arithmetic and comes from the server (Backend/Service/bazi/
 * chart.py, true solar time included). The reading is the AI layer's, asked
 * for by reading_id only, and it runs in the background: up to two minutes,
 * longer than nginx holds a request, so this page starts it and polls.
 *
 * The page is its own world, as tarot is: rice paper, ink, one cinnabar red.
 * The reading is laid out, not printed — a seal for the verdict, four slips
 * for the gods, a track for the luck pillars, a thread for the years, and a
 * checklist the reader ticks, because the point of the fourth block is to be
 * checked.
 *
 * Stems, branches, elements and star names stay in the server's own
 * characters: they are chart data, not copy. Only the labels around them go
 * through the dictionary.
 */

// Element characters exactly as the server sends them (mu, huo, tu, jin,
// shui) mapped to the CSS/dictionary code. Escaped so this file carries no
// CJK copy of its own.
const EL_CODE = { '\u6728': 'wood', '\u706b': 'fire', '\u571f': 'earth', '\u91d1': 'metal', '\u6c34': 'water' }
const EL_CHARS = Object.keys(EL_CODE)
const ROWS = [
  ['bazi.row.mainStar', p => p.main_star],
  ['bazi.row.hiddenStems', p => p.hidden.map(h => <span key={h.gan} className={`bz-el--${EL_CODE[h.element]}`}>{h.gan}{h.element}</span>)],
  ['bazi.row.subStar', p => p.hidden.map(h => <span key={h.gan}>{h.star}</span>)],
  ['bazi.row.starPhase', p => p.di_shi],
  ['bazi.row.selfSeat', p => p.zi_zuo],
  ['bazi.row.voidKong', p => p.xun_kong],
  ['bazi.row.naYin', p => p.na_yin],
  ['bazi.row.shenSha', p => (p.shen_sha.length ? p.shen_sha.map(s => <span key={s}>{s}</span>) : '—'), 'bz-row--sha'],
]
const POLL_MS = 3000
const POLL_GIVE_UP_MS = 4 * 60 * 1000

function elClass(_ch, el) { return `bz-el--${EL_CODE[el] || ''}` }

// ── Form ───────────────────────────────────────────────────────────
function CastForm({ cities, initial, onCast, busy }) {
  const { t } = useI18n()
  const [f, setF] = useState(initial || { date: '', time: '', place: '', gender: '', longitude: '', utc_offset: '8' })
  const known = cities.some(c => c.name === f.place)
  const set = (k) => (e) => setF(prev => ({ ...prev, [k]: e.target.value }))

  const submit = (e) => {
    e.preventDefault()
    const body = { date: f.date, time: f.time, place: f.place.trim(), gender: f.gender, utc_offset: Number(f.utc_offset || 8) }
    if (!known) body.longitude = Number(f.longitude)
    onCast(body, f)
  }

  return (
    <form className="bz-form" onSubmit={submit}>
      <div className="bz-form__grid">
        <label className="bz-field">
          <span>{t('bazi.form.date')}<small>{t('bazi.form.dateHint')}</small></span>
          <input type="date" required value={f.date} onChange={set('date')} max={new Date().toISOString().slice(0, 10)} />
        </label>
        <label className="bz-field">
          <span>{t('bazi.form.time')}<small>{t('bazi.form.timeHint')}</small></span>
          <input type="time" required value={f.time} onChange={set('time')} />
        </label>
        <label className="bz-field">
          <span>{t('bazi.form.place')}<small>{t('bazi.form.placeHint')}</small></span>
          <input list="bz-cities" required value={f.place} onChange={set('place')} placeholder={t('bazi.form.placePlaceholder')} autoComplete="off" />
          <datalist id="bz-cities">{cities.map(c => <option key={c.name} value={c.name} />)}</datalist>
        </label>
        <fieldset className="bz-field bz-field--gender">
          <legend>{t('bazi.form.gender')}<small>{t('bazi.form.genderHint')}</small></legend>
          <div className="bz-seg" role="radiogroup">
            {[['male', 'bazi.form.male'], ['female', 'bazi.form.female']].map(([v, labelKey]) => (
              <label key={v} className={`bz-seg__opt${f.gender === v ? ' is-on' : ''}`}>
                <input type="radio" name="gender" value={v} checked={f.gender === v} onChange={set('gender')} required />
                {t(labelKey)}
              </label>
            ))}
          </div>
        </fieldset>
      </div>

      {f.place && !known && (
        <div className="bz-form__extra">
          <p>{t('bazi.form.unknownPlace', { place: f.place })}</p>
          <div className="bz-form__grid">
            <label className="bz-field"><span>{t('bazi.form.longitude')}</span>
              <input type="number" step="0.1" min="-180" max="180" required value={f.longitude} onChange={set('longitude')} placeholder={t('bazi.form.longitudePlaceholder')} />
            </label>
            <label className="bz-field"><span>{t('bazi.form.tz')}<small>{t('bazi.form.tzHint')}</small></span>
              <input type="number" step="0.5" min="-12" max="14" value={f.utc_offset} onChange={set('utc_offset')} />
            </label>
          </div>
        </div>
      )}

      <div className="bz-form__foot">
        <button type="submit" className="bz-btn" disabled={busy}>{busy ? t('bazi.form.casting') : t('bazi.form.cast')}</button>
        <p className="bz-fine">{t('bazi.form.privacy')}</p>
      </div>
    </form>
  )
}

// ── Chart ──────────────────────────────────────────────────────────
function Chart({ chart }) {
  const { t } = useI18n()
  const st = chart.solar_time
  return (
    <section className="bz-chart" aria-label={t('bazi.chart.aria')}>
      <header className="bz-chart__head">
        <div className="bz-chart__seal" aria-hidden="true">{chart.gender_label}</div>
        <div>
          <div className="bz-chart__lunar">{t('bazi.chart.lunar')} {chart.lunar}</div>
          <div className="bz-chart__meta">
            {t('bazi.chart.clockAt', { clock: st.clock, place: chart.input.place })} {t('bazi.chart.trueSolar')} <b>{st.true.slice(11)}</b>
            {st.dst_applied && t('bazi.chart.dst')}
          </div>
        </div>
      </header>

      <div className="bz-table" role="table">
        <div className="bz-row bz-row--head" role="row">
          <div role="columnheader" />
          {chart.pillars.map(p => <div role="columnheader" key={p.key}>{t(`bazi.pillar.${p.key}`)}</div>)}
        </div>
        <div className="bz-row bz-row--big" role="row">
          <div role="rowheader">{t('bazi.row.gan')}</div>
          {chart.pillars.map(p => <div key={p.key} className={`bz-glyph ${elClass(p.gan, p.gan_element)}`}>{p.gan}</div>)}
        </div>
        <div className="bz-row bz-row--big" role="row">
          <div role="rowheader">{t('bazi.row.zhi')}</div>
          {chart.pillars.map(p => <div key={p.key} className={`bz-glyph ${elClass(p.zhi, p.zhi_element)}`}>{p.zhi}</div>)}
        </div>
        {ROWS.map(([labelKey, get, cls]) => (
          <div className={`bz-row ${cls || ''}`} role="row" key={labelKey}>
            <div role="rowheader">{t(labelKey)}</div>
            {chart.pillars.map(p => <div key={p.key} className="bz-cell">{get(p)}</div>)}
          </div>
        ))}
      </div>

      <Elements elements={chart.elements} />

      <div className="bz-yun">
        <div className="bz-yun__label">
          {t('bazi.yun.title')} <small>{t('bazi.yun.start', { date: chart.yun.start.date, years: chart.yun.start.years, months: chart.yun.start.months })}</small>
        </div>
        <ol className="bz-yun__track">
          <li className="bz-yun__step">
            <span className="bz-yun__age">{t('bazi.yun.ageRange', { from: chart.yun.xiao_yun.from_age, to: chart.yun.xiao_yun.to_age })}</span>
            <span className="bz-yun__gz">{t('bazi.yun.xiaoYun')}</span>
            <span className="bz-yun__year">{chart.yun.xiao_yun.from_year}</span>
          </li>
          {chart.yun.da_yun.slice(0, 8).map(d => (
            <li key={d.ganzhi} className={`bz-yun__step${d.current ? ' is-now' : ''}`} aria-current={d.current ? 'step' : undefined}>
              <span className="bz-yun__age">{t('bazi.yun.age', { n: d.start_age })}</span>
              <span className="bz-yun__gz">
                <i className={elClass(d.ganzhi[0], d.gan_element)}>{d.ganzhi[0]}</i>
                <i className={elClass(d.ganzhi[1], d.zhi_element)}>{d.ganzhi[1]}</i>
              </span>
              <span className="bz-yun__year">{d.start_year}</span>
            </li>
          ))}
        </ol>
      </div>
    </section>
  )
}

function Elements({ elements }) {
  const { t } = useI18n()
  const total = EL_CHARS.reduce((s, e) => s + elements[e], 0) || 1
  const elName = (e) => t(`bazi.el.${EL_CODE[e]}`)
  return (
    <div className="bz-five" aria-label={t('bazi.chart.fiveAria')}>
      <div className="bz-five__bar">
        {EL_CHARS.map(e => elements[e] > 0 && (
          <span key={e} className={`bz-five__seg bz-bg--${EL_CODE[e]}`} style={{ flexGrow: elements[e] }}
            title={t('bazi.chart.elementCount', { element: elName(e), count: elements[e] })} />
        ))}
      </div>
      <ul className="bz-five__legend">
        {EL_CHARS.map(e => (
          <li key={e}><i className={`bz-bg--${EL_CODE[e]}`} />{elName(e)}<b>{Math.round(elements[e] / total * 100)}%</b></li>
        ))}
      </ul>
    </div>
  )
}

// ── Reading ────────────────────────────────────────────────────────
function firstEl(s) { return [...(s || '')].find(ch => EL_CODE[ch]) }

function Reading({ item, chart }) {
  const { t } = useI18n()
  const r = item.reading
  // Kept on the server, so they follow the reader to another device and the
  // follow-up answers can lean on them.
  const [marks, setMarks] = useState(item.verify || {})
  useEffect(() => { setMarks(item.verify || {}) }, [item.id]) // eslint-disable-line react-hooks/exhaustive-deps
  const mark = (i, v) => {
    const next = { ...marks }
    if (next[i] === v) delete next[i]; else next[i] = v
    setMarks(next)
    api.put(`/api/bazi/readings/${item.id}/verify`, { marks: next })
  }

  if (!r) {
    return <section className="bz-read"><p className="bz-read__raw">{item.reading_text}</p></section>
  }
  const yes = Object.values(marks).filter(v => v === 'yes').length
  const answered = Object.values(marks).filter(Boolean).length
  const themes = Object.fromEntries((r.da_yun || []).map(d => [d.ganzhi, d]))
  const slips = [['use', 'bazi.read.god.use'], ['like', 'bazi.read.god.like'], ['avoid', 'bazi.read.god.avoid'], ['idle', 'bazi.read.god.idle']]
    .filter(([k]) => r.gods[k]?.element)

  return (
    <section className="bz-read" aria-label={t('bazi.read.aria')}>
      {/* The verdict: the whole reading in one line, under a seal. */}
      <div className="bz-verdict">
        <div className="bz-verdict__seal" aria-label={r.strength.level}>
          {[...r.strength.level].map((ch, i) => <span key={i}>{ch}</span>)}
        </div>
        <div>
          <div className="bz-kicker">{t('bazi.read.verdict')}</div>
          <h2 className="bz-verdict__text">{r.verdict}</h2>
          <div className="bz-verdict__pattern"><b>{r.pattern.name}</b>　{r.pattern.explain}</div>
        </div>
      </div>
      <ul className="bz-reasons">
        {r.strength.reasons.map((x, i) => <li key={i}>{x}</li>)}
      </ul>

      {/* The four gods: four slips, the element large. */}
      <div className="bz-kicker bz-kicker--rule">{t('bazi.read.godsKicker')}</div>
      <div className="bz-slips">
        {slips.map(([k, labelKey]) => {
          const g = r.gods[k]
          return (
            <div key={k} className={`bz-slip bz-slip--${k}`}>
              <div className="bz-slip__label">{t(labelKey)}</div>
              <div className={`bz-slip__el bz-el--${EL_CODE[firstEl(g.element)] || ''}`}>{g.element}</div>
              {g.why && <p className="bz-slip__why">{g.why}</p>}
            </div>
          )
        })}
      </div>

      {/* Luck pillars: the track again, now with what each ten years means. */}
      <div className="bz-kicker bz-kicker--rule">{t('bazi.yun.title')}</div>
      <ol className="bz-runs">
        {chart.yun.da_yun.slice(0, 6).map(d => {
          const theme = themes[d.ganzhi]
          return (
            <li key={d.ganzhi} className={`bz-run${d.current ? ' is-now' : ''}`}>
              <div className="bz-run__gz">
                <i className={elClass(d.ganzhi[0], d.gan_element)}>{d.ganzhi[0]}</i>
                <i className={elClass(d.ganzhi[1], d.zhi_element)}>{d.ganzhi[1]}</i>
              </div>
              <div className="bz-run__years">{d.start_year}–{d.end_year}{d.current && <span className="bz-now">{t('bazi.yun.now')}</span>}</div>
              {theme?.theme && <div className="bz-run__theme">{theme.theme}</div>}
              {theme?.reading && <p className="bz-run__text">{theme.reading}</p>}
            </li>
          )
        })}
      </ol>

      {/* Year by year: a thread down the page, one knot per year that mattered. */}
      <div className="bz-kicker bz-kicker--rule">{t('bazi.read.liuNian')}</div>
      <ol className="bz-years">
        {r.liu_nian.map(y => (
          <li key={y.year} className="bz-year">
            <div className="bz-year__when"><b>{y.year}</b><span>{y.ganzhi}</span></div>
            <div className="bz-year__body">
              {y.tag && <span className="bz-tag">{y.tag}</span>}
              <p>{y.event}</p>
            </div>
          </li>
        ))}
      </ol>

      {/* The fourth block is for checking — so it is a checklist. */}
      <div className="bz-kicker bz-kicker--rule">{t('bazi.verify.title')} <small>{answered ? t('bazi.verify.score', { yes, answered }) : t('bazi.verify.hint')}</small></div>
      <p className='bz-fine'>{t('bazi.verify.note')}</p>
      <ul className="bz-verify">
        {r.verify.map((q, i) => (
          <li key={i} className={`bz-check${marks[i] ? ` is-${marks[i]}` : ''}`}>
            <p>{q}</p>
            <div className="bz-check__btns" role="group" aria-label={t('bazi.verify.aria')}>
              <button type="button" aria-pressed={marks[i] === 'yes'} onClick={() => mark(i, 'yes')}>{t('bazi.verify.yes')}</button>
              <button type="button" aria-pressed={marks[i] === 'no'} onClick={() => mark(i, 'no')}>{t('bazi.verify.no')}</button>
            </div>
          </li>
        ))}
      </ul>

      <div className="bz-summary">
        <div className="bz-kicker">{t('bazi.read.summary')}</div>
        <p>{r.summary}</p>
      </div>
      <p className="bz-fine">{t('bazi.read.disclaimer')}</p>

      <ReadingFeedback feature="bazi" readingId={item.id} />
    </section>
  )
}

// ── Past charts ────────────────────────────────────────────────────
function History({ items, currentId, onOpen, onHide }) {
  const { t } = useI18n()
  if (!items.length) return <p className="bz-fine">{t('bazi.hist.empty')}</p>
  return (
    <ul className="bz-hist">
      {items.map(h => (
        <li key={h.id} className={`bz-hist__row${h.id === currentId ? ' is-current' : ''}`}>
          <button type="button" className="bz-hist__open" onClick={() => onOpen(h.id)}>
            <span className="bz-hist__bazi">{h.bazi}</span>
            <span className="bz-hist__meta">{h.gender_label} {h.birth} {h.place}</span>
            {h.verdict && <span className="bz-hist__verdict">{h.verdict}</span>}
          </button>
          <button type="button" className="bz-hist__del" onClick={() => onHide(h.id)} aria-label={t('bazi.hist.deleteAria', { bazi: h.bazi })}>{t('common.delete')}</button>
        </li>
      ))}
    </ul>
  )
}

// ── Page ───────────────────────────────────────────────────────────
const PANELS = { cast: BaziCast, compat: BaziCompat, ask: BaziAsk }

export default function Bazi() {
  const { t } = useI18n()
  const [tab, setTab] = useState('cast')
  const Panel = PANELS[tab] || BaziCast
  return (
    <div className="bazi">
      <div className="bazi__inner">
        <header className="bazi__head">
          <h1 className="bazi__title"><PageIcon icon={pageIcon('/bazi')} inline />{t('nav.bazi')}<span>{t('bazi.titleLatin')}</span></h1>
          <p className="bazi__sub">{t('bazi.subtitle')}</p>
        </header>
        <div className="bz-tabs" role="tablist">
          <button type="button" role="tab" aria-selected={tab === 'cast'}
            className={`bz-tab${tab === 'cast' ? ' is-on' : ''}`} onClick={() => setTab('cast')}>{t('bazi.tab.cast')}</button>
          <button type="button" role="tab" aria-selected={tab === 'compat'}
            className={`bz-tab${tab === 'compat' ? ' is-on' : ''}`} onClick={() => setTab('compat')}>{t('bazi.tab.compat')}</button>
          <button type='button' role='tab' aria-selected={tab === 'ask'}
            className={'bz-tab' + (tab === 'ask' ? ' is-on' : '')} onClick={() => setTab('ask')}>{t('bazi.tab.ask')}</button>
        </div>
        <Panel />
      </div>
    </div>
  )
}

function BaziCast() {
  const { t } = useI18n()
  const [cities, setCities] = useState([])
  const [item, setItem] = useState(null)        // { id, chart, state, reading, error }
  const [loading, setLoading] = useState(true)
  const [casting, setCasting] = useState(false)
  const [editing, setEditing] = useState(false)
  const [formInit, setFormInit] = useState(null)
  const [error, setError] = useState('')
  const [history, setHistory] = useState(null)   // null until first opened
  const [showHistory, setShowHistory] = useState(false)
  const pollRef = useRef(null)
  const pollStart = useRef(0)
  const reading = useRef(false)

  useEffect(() => {
    Promise.all([api.get('/api/bazi/cities'), api.get('/api/bazi/latest')]).then(([c, l]) => {
      if (c.ok) setCities(c.cities)
      if (l.ok && l.item) setItem(l.item)
      setLoading(false)
    })
    return () => clearTimeout(pollRef.current)
  }, [])

  const poll = useCallback((rid) => {
    clearTimeout(pollRef.current)
    pollRef.current = setTimeout(async () => {
      const d = await api.get(`/api/bazi/reading/${rid}`)
      if (d.item) setItem(d.item)
      if (d.item?.state === 'pending' && Date.now() - pollStart.current < POLL_GIVE_UP_MS) poll(rid)
    }, POLL_MS)
  }, [])

  // Coming back to a page whose reading is still running picks the poll up again.
  useEffect(() => {
    if (item?.state === 'pending' && !pollRef.current) { pollStart.current = Date.now(); poll(item.id) }
  }, [item, poll])

  const stopPoll = () => { clearTimeout(pollRef.current); pollRef.current = null }

  const loadHistory = async () => {
    const d = await api.get('/api/bazi/readings')
    if (d.ok) setHistory(d.items)
  }
  const toggleHistory = () => {
    if (!showHistory) loadHistory()
    setShowHistory(v => !v)
  }
  const open = async (rid) => {
    const d = await api.get(`/api/bazi/readings/${rid}`)
    if (!d.item) { setError(d.error || t('common.networkRetry')); return }
    stopPoll()
    setItem(d.item); setEditing(false); setShowHistory(false)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }
  const hide = async (rid) => {
    if (!window.confirm(t('bazi.forget.confirmOne'))) return
    const d = await api.delete(`/api/bazi/readings/${rid}`)
    if (!d.ok) return
    setHistory(h => h.filter(x => x.id !== rid))
    if (item?.id === rid) { stopPoll(); setItem(null) }
  }

  const cast = async (body, raw) => {
    setCasting(true); setError('')
    const d = await api.post('/api/bazi/chart', body)
    setCasting(false)
    if (!d.ok) { setError(d.error || t('common.networkRetry')); return }
    stopPoll()
    setFormInit(raw)
    setItem({ id: d.reading_id, chart: d.chart, state: 'none', reading: null, verify: {}, followups: [] })
    setEditing(false)
    setHistory(null)
  }

  const read = async () => {
    // Blocks the double-click gap before `item.state` flips to 'pending'.
    if (reading.current) return
    reading.current = true
    setError('')
    try {
      const d = await api.post('/api/bazi/reading', { reading_id: item.id })
      if (!d.ok) { setError(d.error || t('common.networkRetry')); return }
      setItem(d.item)
      if (d.item.state === 'pending') { pollStart.current = Date.now(); poll(item.id) }
    } finally {
      reading.current = false
    }
  }

  const forget = async () => {
    if (!window.confirm(t('bazi.forget.confirmAll'))) return
    const d = await api.delete('/api/bazi/mine')
    if (d.ok) { stopPoll(); setItem(null); setFormInit(null); setHistory([]) }
  }

  if (loading) return <div className="text-center py-5"><HandLoader /></div>

  const showForm = !item || editing
  const err = item?.state === 'error' ? item.error : null

  return (
    <>
      {error && <div className="bz-alert" role="alert">{error}</div>}

      <div className="bz-recast">
        <button type="button" className="bz-btn bz-btn--quiet" onClick={toggleHistory} aria-expanded={showHistory}>
          {showHistory ? t('bazi.hist.hide') : t('bazi.hist.show')}
        </button>
        {!showForm && (
          <button type="button" className="bz-btn bz-btn--quiet" onClick={() => setEditing(true)}>{t('bazi.hist.newChart')}</button>
        )}
        {editing && item && (
          <button type="button" className="bz-btn bz-btn--quiet" onClick={() => setEditing(false)}>{t('bazi.hist.backToChart')}</button>
        )}
      </div>
      {showHistory && (
        <section className="bz-histbox" aria-label={t('bazi.hist.aria')}>
          {history ? <History items={history} currentId={item?.id} onOpen={open} onHide={hide} /> : <HandLoader />}
        </section>
      )}

      {showForm && <CastForm cities={cities} initial={formInit} onCast={cast} busy={casting} />}

      {item && !editing && (
        <>
          <Chart chart={item.chart} />

          {item.state === 'none' && (
            <div className="bz-ask">
              <button type="button" className="bz-btn" onClick={read}>{t('bazi.read.cta')}</button>
              <p className="bz-fine">{t('bazi.read.note')}</p>
            </div>
          )}
          {item.state === 'pending' && (
            <div className="bz-wait" role="status">
              <span className="bz-wait__brush" aria-hidden="true" />
              {t('bazi.read.waiting')}
            </div>
          )}
          {err && (
            <div className="bz-alert" role="alert">
              {err.error}
              {err.retryable && <button type="button" className="bz-btn bz-btn--quiet" onClick={read}>{t('bazi.read.retry')}</button>}
            </div>
          )}
          {item.state === 'done' && <Reading item={item} chart={item.chart} />}

          <p className="bz-forget">
            <button type="button" onClick={forget}>{t('bazi.forget.cta')}</button>
            <span className="bz-fine">{t('bazi.forget.note')}</span>
          </p>
        </>
      )}
    </>
  )
}
