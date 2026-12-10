import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n/index.jsx'
import HandLoader from '../components/HandLoader'

/**
 * BaZi compatibility — pick two of your own charts, see how they fit.
 *
 * Left side is you, right side is the partner. The arithmetic — day-pillar
 * harmony and clash, zodiac, element complement, Ten Gods — comes from the
 * server (compat.py). The reading is the AI layer's (feature bazi_compat),
 * run in the background and polled, same shape as the chart reading.
 *
 * Stems, branches, elements, animal signs and star names stay in the
 * server's own characters: they are chart data, not copy. Only the labels
 * around them go through the dictionary.
 */

// Element characters exactly as the server sends them (mu, huo, tu, jin,
// shui) mapped to the CSS/dictionary code. Escaped so this file carries no
// CJK copy of its own.
const EL_CODE = { '\u6728': 'wood', '\u706b': 'fire', '\u571f': 'earth', '\u91d1': 'metal', '\u6c34': 'water' }
const EL_CHARS = Object.keys(EL_CODE)
const POLL_MS = 3000
const POLL_GIVE_UP_MS = 4 * 60 * 1000

// Overall grade as the reading words it (shang-deng … xia-deng) mapped to a
// tint and a dictionary code. Escaped for the same reason as EL_CODE.
const LEVEL = {
  '\u4e0a\u7b49': ['auspicious', 'top'],
  '\u4e2d\u4e0a': ['favorable', 'high'],
  '\u4e2d\u7b49': ['neutral', 'mid'],
  '\u4e2d\u4e0b': ['challenging', 'low'],
  '\u4e0b\u7b49': ['adverse', 'bottom'],
}

// cells come back in pillar order, and only the Chinese label travels with
// them, so the column header is taken from the position.
const PILLAR_KEYS = ['year', 'month', 'day', 'time']

const DAY_LEVELS = ['auspicious_pair', 'favorable', 'neutral', 'challenging', 'adverse_pair']

function fmtBirth(c) {
  return `${c.gender_label} ${c.solar_time.clock}`
}

// ── Chart picker (one side) ───────────────────────────────────────
function PickerCard({ side, label, mine, picked, onPick }) {
  const { t } = useI18n()
  return (
    <div className="bzc-pick">
      <div className="bzc-pick__title">{label}<small>{t(side === 'self' ? 'bazi.compat.sideLeft' : 'bazi.compat.sideRight')}</small></div>
      {!mine.length ? (
        <p className="bz-fine">{t('bazi.compat.pickEmpty')}</p>
      ) : (
        <ul className="bzc-pick__list">
          {mine.map(h => (
            <li key={h.id}>
              <button type="button"
                className={`bzc-pick__item${picked === h.id ? ' is-on' : ''}`}
                onClick={() => onPick(h.id)}>
                <span className="bzc-pick__bazi">{h.bazi}</span>
                <span className="bzc-pick__meta">{h.gender_label} {h.birth}</span>
                <span className="bzc-pick__place">{h.place}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

// ── Compat result ─────────────────────────────────────────────────
function MiniChart({ chart, label }) {
  const { t } = useI18n()
  return (
    <div className="bzc-mini" aria-label={t('bazi.compat.miniAria', { label })}>
      <div className="bzc-mini__label">{label}</div>
      <div className="bzc-mini__pillars">
        {chart.pillars.map(p => (
          <div key={p.key} className="bzc-mini__pillar">
            <div className="bzc-mini__col">{t(`bazi.pillar.${p.key}`)}</div>
            <div className={`bzc-mini__gan bz-el--${EL_CODE[p.gan_element]}`}>{p.gan}</div>
            <div className={`bzc-mini__zhi bz-el--${EL_CODE[p.zhi_element]}`}>{p.zhi}</div>
          </div>
        ))}
      </div>
      <div className="bzc-mini__sub">{fmtBirth(chart)} {chart.input.place}</div>
    </div>
  )
}

function ElementsCompare({ elements }) {
  const { t } = useI18n()
  const total_a = EL_CHARS.reduce((s, e) => s + elements.self[e], 0) || 1
  const total_b = EL_CHARS.reduce((s, e) => s + elements.other[e], 0) || 1
  return (
    <div className="bzc-elcmp">
      {EL_CHARS.map(e => {
        const a = elements.self[e] || 0
        const b = elements.other[e] || 0
        const gift_to_self = (elements.gift_to_self || {})[e]
        const gift_to_other = (elements.gift_to_other || {})[e]
        return (
          <div key={e} className="bzc-elrow">
            <div className="bzc-elrow__label">
              <i className={`bz-bg--${EL_CODE[e]}`} />{t(`bazi.el.${EL_CODE[e]}`)}
            </div>
            <div className="bzc-elrow__bars">
              <div className="bzc-elrow__bar bzc-elrow__bar--self">
                <span className={`bz-bg--${EL_CODE[e]}`} style={{ width: `${a / total_a * 100}%` }} />
                <small>{Math.round(a / total_a * 100)}%</small>
              </div>
              <div className="bzc-elrow__bar bzc-elrow__bar--other">
                <span className={`bz-bg--${EL_CODE[e]}`} style={{ width: `${b / total_b * 100}%` }} />
                <small>{Math.round(b / total_b * 100)}%</small>
              </div>
            </div>
            <div className="bzc-elrow__gift">
              {gift_to_self && <span className="bzc-gift bzc-gift--in">{t('bazi.compat.giftIn', { n: gift_to_self })}</span>}
              {gift_to_other && <span className="bzc-gift bzc-gift--out">{t('bazi.compat.giftOut', { n: gift_to_other })}</span>}
            </div>
          </div>
        )
      })}
    </div>
  )
}

function DayPairCard({ day }) {
  const { t } = useI18n()
  const relClass = { he: 'good', liu_he: 'good', ke: 'bad', chong: 'bad', xing: 'bad', hai: 'bad' }
  const relLabel = (kind) => (relClass[kind] ? t(`bazi.compat.rel.${kind}`) : kind)
  const badge = DAY_LEVELS.includes(day.level) ? t(`bazi.compat.dayLevel.${day.level}`) : t('bazi.compat.dayPair')
  return (
    <div className={`bzc-day bzc-day--${day.level}`}>
      <div className="bzc-day__badge">{badge}</div>
      <div className="bzc-day__cards">
        <div className="bzc-day__card">
          <div className="bzc-day__who">{t('bazi.compat.self')}</div>
          <div className="bzc-day__gz">{day.self.label}</div>
        </div>
        <div className="bzc-day__center">
          {[...day.gan_rel, ...day.zhi_rel].map((r, i) => (
            <span key={i} className={`bzc-day__rel bzc-day__rel--${relClass[r.kind] || 'neutral'}`}>
              {relLabel(r.kind)}
            </span>
          ))}
          {!day.gan_rel.length && !day.zhi_rel.length && <span className="bzc-day__rel">—</span>}
        </div>
        <div className="bzc-day__card">
          <div className="bzc-day__who">{t('bazi.compat.partner')}</div>
          <div className="bzc-day__gz">{day.other.label}</div>
        </div>
      </div>
      <ul className="bzc-day__details">
        {day.gan_rel.map((r, i) => <li key={`g${i}`}>{r.detail}</li>)}
        {day.zhi_rel.map((r, i) => <li key={`z${i}`}>{r.detail}</li>)}
      </ul>
    </div>
  )
}

function CompatReading({ item }) {
  const { t } = useI18n()
  const r = item.reading
  const compat = item.compat
  const [marks, setMarks] = useState(item.verify || {})
  useEffect(() => { setMarks(item.verify || {}) }, [item.id]) // eslint-disable-line
  const mark = (i, v) => {
    const next = { ...marks }
    if (next[i] === v) delete next[i]; else next[i] = v
    setMarks(next)
    api.put(`/api/bazi/compat/readings/${item.id}/verify`, { marks: next })
  }

  if (!r) {
    return <section className="bz-read"><p className="bz-read__raw">{item.reading_text}</p></section>
  }
  const yes = Object.values(marks).filter(v => v === 'yes').length
  const answered = Object.values(marks).filter(Boolean).length
  const [tint, levelCode] = LEVEL[r.level] || ['neutral', null]
  const levelLabel = levelCode ? t(`bazi.compat.level.${levelCode}`) : r.level

  return (
    <section className="bz-read bzc-read" aria-label={t('bazi.compat.readAria')}>
      {/* Verdict + score */}
      <div className={`bz-verdict bzc-verdict bzc-verdict--${tint}`}>
        <div className="bz-verdict__seal" aria-label={levelLabel}>
          <div className="bzc-score">{compat.score}</div>
          <div className="bzc-level">{levelLabel}</div>
        </div>
        <div>
          <div className="bz-kicker">{t('bazi.compat.verdict')}</div>
          <h2 className="bz-verdict__text">{r.verdict}</h2>
          <div className="bz-verdict__pattern">{r.chemistry.summary}</div>
        </div>
      </div>
      <ul className="bz-reasons">
        {r.chemistry.reasons.map((x, i) => <li key={i}>{x}</li>)}
      </ul>

      {/* Day-pillar pairing */}
      <div className="bz-kicker bz-kicker--rule">{t('bazi.compat.dayPairKicker')}<small>{t('bazi.compat.dayPairSub')}</small></div>
      <DayPairCard day={compat.day_pair} />
      <p className="bzc-text">{r.day_pillar}</p>

      {/* Element complement */}
      <div className="bz-kicker bz-kicker--rule">{t('bazi.compat.complement')}</div>
      <ElementsCompare elements={compat.elements} />
      <p className="bzc-text">{r.complement}</p>

      {/* Ten Gods */}
      <div className="bz-kicker bz-kicker--rule">{t('bazi.compat.tenGods')}<small>{t('bazi.compat.tenGodsSub', { me: compat.ten_gods.self_me_label, god: compat.ten_gods.spouse_god })}</small></div>
      <div className="bzc-tengods">
        {compat.ten_gods.cells.map((c, i) => (
          <div key={i} className="bzc-tengod">
            <div className="bzc-tengod__pillar">{PILLAR_KEYS[i] ? t(`bazi.pillar.${PILLAR_KEYS[i]}`) : c.pillar}</div>
            <div className="bzc-tengod__gan">{c.gan}</div>
            <div className="bzc-tengod__god">{c.ten_god}</div>
          </div>
        ))}
      </div>
      <p className="bzc-text">{r.ten_god}</p>

      {/* Zodiac */}
      <div className="bz-kicker bz-kicker--rule">{t('bazi.compat.zodiac')}</div>
      <div className="bzc-zodiac">
        <div className="bzc-zodiac__one"><b>{compat.zodiac.self.animal}</b><small>{compat.zodiac.self.zhi}</small></div>
        <div className="bzc-zodiac__rel">
          {compat.zodiac.rel.length
            ? compat.zodiac.rel.map((z, i) => <span key={i}>{z.detail}</span>)
            : <span className="bz-fine">{t('bazi.compat.zodiacNeutral')}</span>}
        </div>
        <div className="bzc-zodiac__one"><b>{compat.zodiac.other.animal}</b><small>{compat.zodiac.other.zhi}</small></div>
      </div>
      <p className="bzc-text">{r.zodiac}</p>

      {/* Strengths & cautions */}
      <div className="bzc-twocol">
        <div>
          <div className="bz-kicker">{t('bazi.compat.strengths')}</div>
          <ul className="bzc-list bzc-list--up">{r.strengths.map((x, i) => <li key={i}>{x}</li>)}</ul>
        </div>
        <div>
          <div className="bz-kicker">{t('bazi.compat.cautions')}</div>
          <ul className="bzc-list bzc-list--down">{r.cautions.map((x, i) => <li key={i}>{x}</li>)}</ul>
        </div>
      </div>

      {/* Advice */}
      <div className="bzc-advice">
        <div className="bz-kicker">{t('bazi.compat.advice')}</div>
        <p>{r.advice}</p>
      </div>

      {/* Check it */}
      <div className="bz-kicker bz-kicker--rule">{t('bazi.verify.title')} <small>{answered ? t('bazi.verify.score', { yes, answered }) : t('bazi.verify.hint')}</small></div>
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
      <p className="bz-fine">{t('bazi.compat.disclaimer')}</p>

      <AskBox item={item} />
    </section>
  )
}

const MAX_Q = 300

function AskBox({ item }) {
  const { t } = useI18n()
  const [list, setList] = useState(item.followups || [])
  const [q, setQ] = useState('')
  const [err, setErr] = useState('')
  const timers = useRef({})
  const sending = useRef(false)

  useEffect(() => { setList(item.followups || []) }, [item.id]) // eslint-disable-line
  useEffect(() => () => Object.values(timers.current).forEach(clearTimeout), [])

  const watch = useCallback((fid, started = Date.now()) => {
    clearTimeout(timers.current[fid])
    timers.current[fid] = setTimeout(async () => {
      const d = await api.get(`/api/bazi/compat/followups/${fid}`)
      if (!d.ok) return
      setList(prev => prev.map(f => (f.id === fid ? d.followup : f)))
      if (d.followup.state === 'pending' && Date.now() - started < POLL_GIVE_UP_MS) watch(fid, started)
    }, 2500)
  }, [])

  useEffect(() => {
    list.filter(f => f.state === 'pending' && !timers.current[f.id]).forEach(f => watch(f.id))
  }, [list, watch])

  const busy = list.some(f => f.state === 'pending')

  const send = async (e) => {
    e.preventDefault()
    const question = q.trim()
    if (!question || sending.current || busy) return
    sending.current = true
    setErr('')
    try {
      const d = await api.post(`/api/bazi/compat/readings/${item.id}/ask`, { question })
      if (!d.ok) { setErr(d.error || t('readingChat.sendError')); return }
      setQ('')
      setList(prev => [...prev, d.followup])
      watch(d.followup.id)
    } finally {
      sending.current = false
    }
  }

  return (
    <div className="bz-askbox">
      <div className="bz-kicker bz-kicker--rule">{t('readingChat.defaultTitle')} <small>{t('bazi.compat.askSub')}</small></div>
      {list.length > 0 && (
        <ol className="bz-qa" aria-live="polite">
          {list.map(f => (
            <li key={f.id} className="bz-qa__turn">
              <p className="bz-qa__q">{f.question}</p>
              {f.state === 'done' && <p className="bz-qa__a">{f.answer}</p>}
              {f.state === 'pending' && (
                <p className="bz-qa__a bz-qa__a--wait"><span className="bz-wait__brush" aria-hidden="true" />{t('bazi.compat.waitingAnswer')}</p>
              )}
              {f.state === 'error' && <p className="bz-qa__a bz-qa__a--err">{f.error?.error || t('readingChat.answerError')}</p>}
            </li>
          ))}
        </ol>
      )}
      <form className="bz-askbox__form" onSubmit={send}>
        <textarea
          className="bz-askbox__input"
          rows={2}
          maxLength={MAX_Q}
          value={q}
          onChange={e => setQ(e.target.value)}
          placeholder={list.length ? t('readingChat.defaultPlaceholder') : t('bazi.compat.askPlaceholder')}
          aria-label={t('bazi.compat.askAria')}
          onKeyDown={e => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) send(e) }}
        />
        <div className="bz-askbox__row">
          <span className="bz-fine">{q.length}/{MAX_Q}</span>
          <button type="submit" className="bz-btn" disabled={busy || !q.trim()}>{busy ? t('readingChat.sendingLabel') : t('bazi.compat.askSend')}</button>
        </div>
        {err && <p className="bz-qa__a--err" role="alert">{err}</p>}
      </form>
    </div>
  )
}

// ── History ───────────────────────────────────────────────────────
function History({ items, currentId, onOpen, onHide }) {
  const { t } = useI18n()
  if (!items.length) return <p className="bz-fine">{t('bazi.compat.histEmpty')}</p>
  return (
    <ul className="bz-hist bzc-hist">
      {items.map(h => (
        <li key={h.id} className={`bz-hist__row${h.id === currentId ? ' is-current' : ''}`}>
          <button type="button" className="bz-hist__open" onClick={() => onOpen(h.id)}>
            <span className="bzc-hist__score">{h.score ?? '—'}</span>
            <span className="bz-hist__bazi">{h.self_bazi} ⇔ {h.other_bazi}</span>
            <span className="bz-hist__meta">{h.self_birth} {h.other_birth}</span>
            {h.verdict && <span className="bz-hist__verdict">{h.verdict}</span>}
          </button>
          <button type="button" className="bz-hist__del" onClick={() => onHide(h.id)} aria-label={t('bazi.compat.histDeleteAria')}>{t('common.delete')}</button>
        </li>
      ))}
    </ul>
  )
}

// ── Main ──────────────────────────────────────────────────────────
export default function BaziCompat() {
  const { t } = useI18n()
  const [mine, setMine] = useState([])          // the reader's own charts (list_mine)
  const [history, setHistory] = useState(null)  // past pairings (null = not loaded)
  const [showHistory, setShowHistory] = useState(false)
  const [selfId, setSelfId] = useState('')
  const [otherId, setOtherId] = useState('')
  const [item, setItem] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [composing, setComposing] = useState(false)
  const pollRef = useRef(null)
  const pollStart = useRef(0)
  const readingRef = useRef(false)
  const composingRef = useRef(false)

  useEffect(() => {
    api.get('/api/bazi/readings').then(d => {
      if (d.ok) setMine(d.items || [])
      setLoading(false)
    })
    return () => clearTimeout(pollRef.current)
  }, [])

  const poll = useCallback((rid) => {
    clearTimeout(pollRef.current)
    pollRef.current = setTimeout(async () => {
      const d = await api.get(`/api/bazi/compat/reading/${rid}`)
      if (d.item) setItem(d.item)
      if (d.item?.state === 'pending' && Date.now() - pollStart.current < POLL_GIVE_UP_MS) poll(rid)
    }, POLL_MS)
  }, [])

  useEffect(() => {
    if (item?.state === 'pending' && !pollRef.current) { pollStart.current = Date.now(); poll(item.id) }
  }, [item, poll])

  const stopPoll = () => { clearTimeout(pollRef.current); pollRef.current = null }

  const loadHistory = async () => {
    const d = await api.get('/api/bazi/compat/readings')
    if (d.ok) setHistory(d.items)
  }
  const toggleHistory = () => {
    if (!showHistory) loadHistory()
    setShowHistory(v => !v)
  }

  const open = async (rid) => {
    const d = await api.get(`/api/bazi/compat/readings/${rid}`)
    if (!d.item) { setError(d.error || t('common.networkRetry')); return }
    stopPoll()
    setItem(d.item); setShowHistory(false)
    setSelfId(''); setOtherId('')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const hide = async (rid) => {
    if (!window.confirm(t('bazi.compat.confirmOne'))) return
    const d = await api.delete(`/api/bazi/compat/readings/${rid}`)
    if (!d.ok) return
    setHistory(h => h.filter(x => x.id !== rid))
    if (item?.id === rid) { stopPoll(); setItem(null) }
  }

  const compose = async () => {
    if (composingRef.current) return
    if (!selfId || !otherId) { setError(t('bazi.compat.pickBoth')); return }
    if (selfId === otherId) { setError(t('bazi.compat.pickDifferent')); return }
    composingRef.current = true
    setComposing(true); setError('')
    try {
      const d = await api.post('/api/bazi/compat', { chart_a_id: selfId, chart_b_id: otherId })
      if (!d.ok) { setError(d.error || t('common.networkRetry')); return }
      stopPoll()
      setItem(d.item)
      setHistory(null)
    } finally {
      setComposing(false)
      composingRef.current = false
    }
  }

  const read = async () => {
    if (readingRef.current) return
    readingRef.current = true
    setError('')
    try {
      const d = await api.post('/api/bazi/compat/reading', { reading_id: item.id })
      if (!d.ok) { setError(d.error || t('common.networkRetry')); return }
      setItem(d.item)
      if (d.item.state === 'pending') { pollStart.current = Date.now(); poll(item.id) }
    } finally {
      readingRef.current = false
    }
  }

  const forget = async () => {
    if (!window.confirm(t('bazi.compat.confirmAll'))) return
    const d = await api.delete('/api/bazi/compat/mine')
    if (d.ok) { stopPoll(); setItem(null); setHistory([]) }
  }

  const reset = () => { stopPoll(); setItem(null); setSelfId(''); setOtherId('') }

  if (loading) return <div className="bazi__inner text-center py-5"><HandLoader /></div>

  const err = item?.state === 'error' ? item.error : null

  return (
    <div className="bzc">
      {error && <div className="bz-alert" role="alert">{error}</div>}

      <div className="bz-recast">
        <button type="button" className="bz-btn bz-btn--quiet" onClick={toggleHistory} aria-expanded={showHistory}>
          {showHistory ? t('bazi.compat.histHide') : t('bazi.compat.histShow')}
        </button>
        {item && (
          <button type="button" className="bz-btn bz-btn--quiet" onClick={reset}>{t('bazi.compat.pickAgain')}</button>
        )}
      </div>

      {showHistory && (
        <section className="bz-histbox" aria-label={t('bazi.compat.histAria')}>
          {history ? <History items={history} currentId={item?.id} onOpen={open} onHide={hide} /> : <HandLoader />}
        </section>
      )}

      {/* Picking state */}
      {!item && (
        <>
          {mine.length < 2 ? (
            <div className="bzc-empty">
              <p>{t('bazi.compat.needTwo')}</p>
              <p className="bz-fine">{t('bazi.compat.needTwoHint')}</p>
            </div>
          ) : (
            <>
              <div className="bzc-pickers">
                <PickerCard side="self"  label={t('bazi.compat.self')} mine={mine} picked={selfId}  onPick={setSelfId} />
                <PickerCard side="other" label={t('bazi.compat.partner')} mine={mine} picked={otherId} onPick={setOtherId} />
              </div>
              <div className="bzc-compose">
                <button type="button" className="bz-btn" disabled={composing || !selfId || !otherId} onClick={compose}>
                  {composing ? t('bazi.compat.composing') : t('bazi.compat.compose')}
                </button>
                <p className="bz-fine">{t('bazi.compat.composeNote')}</p>
              </div>
            </>
          )}
        </>
      )}

      {/* Result state */}
      {item && (
        <>
          <div className="bzc-pair">
            <MiniChart chart={item.chart_a} label={t('bazi.compat.self')} />
            <div className="bzc-pair__amp">⇔</div>
            <MiniChart chart={item.chart_b} label={t('bazi.compat.partner')} />
          </div>

          {item.state === 'none' && (
            <div className="bz-ask">
              <button type="button" className="bz-btn" onClick={read}>{t('bazi.compat.readCta')}</button>
              <p className="bz-fine">{t('bazi.compat.readNote')}</p>
            </div>
          )}
          {item.state === 'pending' && (
            <div className="bz-wait" role="status">
              <span className="bz-wait__brush" aria-hidden="true" />
              {t('bazi.compat.waiting')}
            </div>
          )}
          {err && (
            <div className="bz-alert" role="alert">
              {err.error}
              {err.retryable && <button type="button" className="bz-btn bz-btn--quiet" onClick={read}>{t('bazi.read.retry')}</button>}
            </div>
          )}
          {item.state === 'done' && <CompatReading item={item} />}

          <p className="bz-forget">
            <button type="button" onClick={forget}>{t('bazi.compat.forget')}</button>
            <span className="bz-fine">{t('bazi.compat.forgetNote')}</span>
          </p>
        </>
      )}
    </div>
  )
}
