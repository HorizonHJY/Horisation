import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { useLoading } from '../components/LoadingOverlay'
import { useAuth } from '../App'
import { useI18n, usePageTitle } from '../i18n'
import Modal, { ConfirmDialog } from '../components/Modal'
import HandLoader from '../components/HandLoader'

/* FX — currency-exchange info board + live USD↔CNY rate.
   The platform does not broker trades — every page surface carries a
   disclaimer. Backend endpoints: /api/fx/{rate,history} and
   /api/market/fx/* for the posts.

   Every UI string comes from fx.* / common.*. Direction and method are
   server codes resolved through fx.direction.<code> / fx.method.<code>;
   a post's area and note are the poster's own words and stay as typed. */

const DIRECTION_CODES = ['usd_to_cny', 'cny_to_usd']
const METHOD_CODES    = ['cash', 'transfer', 'either']

const dirCode    = (code) => (DIRECTION_CODES.includes(code) ? code : 'usd_to_cny')
const dirLabel   = (t, code) => t(`fx.direction.${dirCode(code)}.label`)
const dirShort   = (t, code) => t(`fx.direction.${dirCode(code)}.short`)
const methodLabel = (t, code) => t(`fx.method.${METHOD_CODES.includes(code) ? code : 'either'}`)

const EMPTY_FORM = {
  direction: 'usd_to_cny', amount: '', rate: '',
  method: 'either', area: '', note: '',
}

const fmtMoney = (n, currency) => {
  const v = Number(n) || 0
  const str = currency === 'CNY' ? `¥${v.toFixed(2)}` : `$${v.toFixed(2)}`
  return str
}

const fmtRate = (r) => (r == null || isNaN(Number(r))) ? '—' : Number(r).toFixed(4)

// ISO currency codes shown next to the inputs; the same in every language.
const USD = 'USD'
const CNY = 'CNY'

/* Owner avatar — same shape as Sublets. */
function OwnerAvatar({ username, displayName, avatarUrl, size = 28 }) {
  const style = { width: size, height: size, borderRadius: '50%', flexShrink: 0 }
  const name = displayName || username || '?'
  if (avatarUrl) return <img src={avatarUrl} alt="" style={{ ...style, objectFit: 'cover' }} />
  return (
    <span aria-hidden="true" style={{
      ...style, background: 'var(--accent-text, #6b9cdb)', color: '#fff',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
      fontWeight: 700, fontSize: size * 0.42,
    }}>{name[0]?.toUpperCase() || '?'}</span>
  )
}

/* ── Rate card + converter ──────────────────────────────────────── */
function RateCard({ rate, history, loading, onRefresh }) {
  const { t, fmt } = useI18n()
  const [side, setSide] = useState('usd')      // which input the user drives
  const [usd, setUsd]   = useState('100')
  const [cny, setCny]   = useState('')

  const current = rate?.rate
  const stale   = Boolean(rate?.stale)

  useEffect(() => {
    if (!current) return
    if (side === 'usd') {
      const u = Number(usd); setCny(isNaN(u) ? '' : (u * current).toFixed(2))
    } else {
      const c = Number(cny); setUsd(isNaN(c) ? '' : (c / current).toFixed(2))
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [current])

  const onUsd = (v) => {
    setSide('usd'); setUsd(v)
    const n = Number(v)
    if (current && !isNaN(n)) setCny((n * current).toFixed(2))
    if (v === '') setCny('')
  }
  const onCny = (v) => {
    setSide('cny'); setCny(v)
    const n = Number(v)
    if (current && !isNaN(n)) setUsd((n / current).toFixed(2))
    if (v === '') setUsd('')
  }

  return (
    <section className="fx-card" aria-label={t('fx.rate.aria')}>
      <header className="fx-card__head">
        <div>
          <div className="fx-card__label">{t('fx.rate.label')}</div>
          <div className="fx-card__rate">
            {current ? current.toFixed(4) : (loading ? '…' : '—')}
            <small className="fx-card__unit"> {t('fx.rate.unit')}</small>
          </div>
          <div className="fx-card__meta">
            {rate?.ok ? (
              <>
                {t('fx.rate.source')}
                {rate.date && <> · {t('fx.rate.quoteDate', { date: rate.date })}</>}
                {rate.updated_at && <> · {t('fx.rate.fetchedAt', { time: fmt.dayTime(rate.updated_at) })}</>}
                {stale && <span className="fx-card__stale"> · {t('fx.rate.stale')}</span>}
              </>
            ) : (loading ? t('common.loading') : t('fx.rate.unavailable'))}
          </div>
        </div>
        <button
          type="button"
          className="btn btn-outline-secondary btn-sm fx-card__refresh"
          onClick={onRefresh} disabled={loading}
          aria-label={t('fx.rate.refreshAria')}
        >
          <i className="fas fa-rotate" aria-hidden="true" /> {t('fx.rate.refresh')}
        </button>
      </header>

      <div className="fx-converter" role="group" aria-label={t('fx.converter.aria')}>
        <div className="fx-converter__box">
          <label className="fx-converter__lab" htmlFor="fx-usd">{t('fx.converter.usd')}</label>
          <div className="fx-converter__input">
            <span className="fx-converter__sym">$</span>
            <input id="fx-usd" type="number" inputMode="decimal" min="0"
                   value={usd} onChange={e => onUsd(e.target.value)}
                   placeholder="0.00" disabled={!current} />
            <span className="fx-converter__cur">{USD}</span>
          </div>
        </div>
        <div className="fx-converter__sep" aria-hidden="true">
          <i className="fas fa-right-left" />
        </div>
        <div className="fx-converter__box">
          <label className="fx-converter__lab" htmlFor="fx-cny">{t('fx.converter.cny')}</label>
          <div className="fx-converter__input">
            <span className="fx-converter__sym">¥</span>
            <input id="fx-cny" type="number" inputMode="decimal" min="0"
                   value={cny} onChange={e => onCny(e.target.value)}
                   placeholder="0.00" disabled={!current} />
            <span className="fx-converter__cur">{CNY}</span>
          </div>
        </div>
      </div>

      <TrendSpark points={history?.points} loading={loading} />
    </section>
  )
}

/* Tiny inline SVG spark-line for the last ~7 days — no deps.
   Y axis uses a "nice" padded range so the min/mid/max ticks stay stable
   when rates jitter by a few basis points. The SVG uses preserveAspectRatio
   via width:100% so it fits any container down to ~300px wide. */
function TrendSpark({ points, loading }) {
  const { t } = useI18n()
  if (!points || points.length < 2) {
    return (
      <div className="fx-spark fx-spark--empty" aria-hidden="true">
        {loading ? t('fx.spark.loading') : t('fx.spark.empty')}
      </div>
    )
  }

  // Viewbox and padding. Left padding leaves room for Y tick labels (e.g. "7.12").
  const W = 360, H = 90
  const PAD_T = 14, PAD_B = 18, PAD_L = 36, PAD_R = 10
  const plotW = W - PAD_L - PAD_R
  const plotH = H - PAD_T - PAD_B

  // Build a padded, two-decimal axis. If min==max we invent a small band so the
  // line sits on the mid-tick instead of the bottom edge.
  const values = points.map(p => p.rate)
  const rawMin = Math.min(...values), rawMax = Math.max(...values)
  let lo, hi
  if (rawMin === rawMax) {
    lo = +(rawMin - 0.02).toFixed(2)
    hi = +(rawMax + 0.02).toFixed(2)
  } else {
    const span = rawMax - rawMin
    const pad  = Math.max(span * 0.15, 0.01)
    // Round down/up to 2 decimals so tick labels align with the grid.
    lo = Math.floor((rawMin - pad) * 100) / 100
    hi = Math.ceil((rawMax + pad) * 100) / 100
    if (hi === lo) hi = lo + 0.01
  }
  const mid = +((lo + hi) / 2).toFixed(2)
  const ticks = [hi, mid, lo]  // top -> bottom

  const yFor = (v) => PAD_T + (1 - (v - lo) / (hi - lo)) * plotH
  const xStep = plotW / (points.length - 1)
  const coords = points.map((p, i) => [PAD_L + i * xStep, yFor(p.rate)])
  const d = coords.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ')
  const area = `${d} L${(PAD_L + plotW).toFixed(1)},${(PAD_T + plotH).toFixed(1)} L${PAD_L.toFixed(1)},${(PAD_T + plotH).toFixed(1)} Z`

  const first = points[0], last = points[points.length - 1]
  const trendUp = last.rate >= first.rate
  const strokeC = trendUp ? 'var(--fx-up, #d26e5a)' : 'var(--fx-down, #4f8f5b)'

  return (
    <div className="fx-spark" aria-label={t('fx.spark.aria')}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-hidden="true"
           style={{ width: '100%', height: 'auto', display: 'block' }}>
        {/* Unit label, top-right */}
        <text x={W - PAD_R} y="10" textAnchor="end"
              fontSize="9" fill="currentColor" opacity="0.55">{t('fx.rate.unit')}</text>

        {/* Grid + Y ticks */}
        {ticks.map((t) => {
          const y = yFor(t)
          return (
            <g key={t}>
              <line x1={PAD_L} x2={W - PAD_R} y1={y} y2={y}
                    stroke="currentColor" strokeWidth="0.5" opacity="0.12" />
              <text x={PAD_L - 4} y={y + 3} textAnchor="end"
                    fontSize="9" fill="currentColor" opacity="0.7">
                {t.toFixed(2)}
              </text>
            </g>
          )
        })}

        {/* Line + fill */}
        <path d={area} fill={strokeC} opacity="0.08" />
        <path d={d} fill="none" stroke={strokeC} strokeWidth="1.8"
              strokeLinecap="round" strokeLinejoin="round" />
        {coords.map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r={i === coords.length - 1 ? 2.8 : 1.6}
                  fill={strokeC} />
        ))}
      </svg>
      <div className="fx-spark__legend">
        <span>{t('fx.spark.point', { date: first.date, rate: first.rate.toFixed(4) })}</span>
        <span>{t('fx.spark.point', { date: last.date, rate: last.rate.toFixed(4) })}</span>
      </div>
    </div>
  )
}

/* ── Disclaimer ────────────────────────────────────────────────── */
function Disclaimer({ compact = false }) {
  const { t } = useI18n()
  if (compact) {
    return (
      <p className="fx-disclaimer fx-disclaimer--compact small">
        <i className="fas fa-triangle-exclamation" aria-hidden="true" />
        {' '}{t('fx.disclaimer.compact')}
      </p>
    )
  }
  return (
    <div className="fx-disclaimer" role="note">
      <i className="fas fa-triangle-exclamation" aria-hidden="true" />
      <div>
        <strong>{t('fx.disclaimer.strong')}</strong>
        {' '}{t('fx.disclaimer.rest')}
      </div>
    </div>
  )
}

/* ── Post card ─────────────────────────────────────────────────── */
function FxCard({ p, onOpen }) {
  const { t, fmt } = useI18n()
  const amountCurrency = p.direction === 'usd_to_cny' ? 'USD' : 'CNY'
  const isDone = p.status === 'done'
  return (
    <button
      type="button"
      className={`fx-post${isDone ? ' fx-post--done' : ''}`}
      onClick={() => onOpen(p)}
      aria-label={t('fx.card.open', { direction: dirLabel(t, p.direction), amount: fmtMoney(p.amount, amountCurrency) })}
    >
      <span className="fx-post__dir">
        <i className={`fas ${p.direction === 'usd_to_cny' ? 'fa-arrow-right' : 'fa-arrow-left'}`} aria-hidden="true" />
        {dirShort(t, p.direction)}
      </span>
      <span className="fx-post__amount">{fmtMoney(p.amount, amountCurrency)}</span>
      <span className="fx-post__rate">
        {p.rate != null ? <>{t('fx.card.rate')} <strong>{fmtRate(p.rate)}</strong></> : <em>{t('fx.liveRate')}</em>}
      </span>
      <span className="fx-post__meta">
        <span className="fx-pill">{methodLabel(t, p.method)}</span>
        {p.area && <span className="fx-pill fx-pill--soft">{p.area}</span>}
        {isDone && <span className="fx-pill fx-pill--warn">{t('fx.done')}</span>}
      </span>
      <span className="fx-post__foot">
        <OwnerAvatar
          username={p.owner_username}
          displayName={p.owner_display}
          avatarUrl={p.owner_avatar}
          size={22}
        />
        <span className="fx-post__name">{p.owner_display || t('common.member')}</span>
        <span className="fx-post__time">{fmt.dayTime(p.created_at)}</span>
      </span>
    </button>
  )
}

/* ── Detail modal ──────────────────────────────────────────────── */
function FxDetailModal({ post, me, onClose, onEdit, onDone, onReopen, onDelete }) {
  const navigate = useNavigate()
  const { t, fmt } = useI18n()
  const amountCurrency = post.direction === 'usd_to_cny' ? 'USD' : 'CNY'
  const isMine = me && me === post.owner_username
  const isDone = post.status === 'done'
  const dm = () => {
    onClose()
    navigate('/friends', { state: { openChat: post.owner_username } })
  }
  return (
    <Modal onClose={onClose} title={t('fx.detail.title')} size="modal-lg">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}>{t('fx.detail.title')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body">
            <div className="fx-detail__head">
              <span className="fx-detail__dir">{dirLabel(t, post.direction)}</span>
              <span className="fx-detail__amount">{fmtMoney(post.amount, amountCurrency)}</span>
              {isDone && <span className="fx-pill fx-pill--warn">{t('fx.done')}</span>}
            </div>
            <div className="fx-detail__grid">
              <div><strong>{t('fx.detail.direction')}</strong><span>{dirShort(t, post.direction)}</span></div>
              <div><strong>{t('fx.detail.amount')}</strong><span>{fmtMoney(post.amount, amountCurrency)}</span></div>
              <div><strong>{t('fx.detail.rate')}</strong><span>{post.rate != null ? fmtRate(post.rate) : t('fx.liveRate')}</span></div>
              <div><strong>{t('fx.detail.method')}</strong><span>{methodLabel(t, post.method)}</span></div>
              <div><strong>{t('fx.detail.area')}</strong><span>{post.area || '—'}</span></div>
              <div><strong>{t('fx.detail.postedAt')}</strong><span>{fmt.dayTime(post.created_at)}</span></div>
            </div>
            {post.note && (
              <>
                <hr />
                <p className="fx-detail__note">{post.note}</p>
              </>
            )}
            <hr />
            <div className="d-flex align-items-center gap-2">
              <OwnerAvatar
                username={post.owner_username}
                displayName={post.owner_display}
                avatarUrl={post.owner_avatar} size={34}
              />
              <div>
                <div style={{ fontWeight: 600 }}>{post.owner_display || t('common.member')}</div>
                <Link to={`/u/${post.owner_username}`} style={{ fontSize: '.8rem' }}>
                  {t('friends.menu.viewProfile')}
                </Link>
              </div>
            </div>
            <p className="fx-disclaimer fx-disclaimer--inline small mt-3">
              <i className="fas fa-circle-info" aria-hidden="true" />
              {' '}{t('fx.disclaimer.inline')}
            </p>
          </div>
          <div className="modal-footer" style={{ gap: 8 }}>
            {isMine ? (
              <>
                {!isDone && (
                  <>
                    <button className="btn btn-outline-primary btn-sm"
                            onClick={() => { onEdit(post); onClose() }}>
                      <i className="fas fa-pen me-1" aria-hidden="true" />{t('common.edit')}
                    </button>
                    <button className="btn btn-outline-success btn-sm"
                            onClick={() => { onDone(post); onClose() }}>
                      <i className="fas fa-check me-1" aria-hidden="true" />{t('fx.detail.markDone')}
                    </button>
                  </>
                )}
                {isDone && (
                  <button className="btn btn-outline-secondary btn-sm"
                          onClick={() => { onReopen(post); onClose() }}>
                    <i className="fas fa-rotate-left me-1" aria-hidden="true" />{t('fx.detail.reopen')}
                  </button>
                )}
                <button className="btn btn-outline-danger btn-sm" onClick={() => onDelete(post)}>
                  <i className="fas fa-trash me-1" aria-hidden="true" />{t('common.delete')}
                </button>
              </>
            ) : (
              me ? (
                <button className="btn btn-primary btn-sm" onClick={dm}>
                  <i className="fas fa-message me-1" aria-hidden="true" />{t('fx.detail.dm')}
                </button>
              ) : (
                <Link to="/login" className="btn btn-sm btn-primary">{t('fx.detail.signInDm')}</Link>
              )
            )}
          </div>
        </>
      )}
    </Modal>
  )
}

/* ── Post / Edit form ──────────────────────────────────────────── */
function FxForm({ initial, onSubmit, onCancel, busy }) {
  const { t } = useI18n()
  const [f, setF] = useState(initial || EMPTY_FORM)
  // Dictionary key + vars so a language switch re-translates the message.
  const [err, setErr] = useState(null)
  const set = (k) => (e) => setF(p => ({ ...p, [k]: e.target.value }))

  const submit = (e) => {
    e.preventDefault(); setErr(null)
    const amount = Number(f.amount)
    if (!(amount > 0)) return setErr({ key: 'fx.form.errAmount' })
    if (f.rate !== '' && f.rate != null) {
      const r = Number(f.rate)
      if (!(r > 0)) return setErr({ key: 'fx.form.errRate' })
    }
    if ((f.note || '').length > 200) return setErr({ key: 'fx.form.errNote', vars: { max: 200 } })

    onSubmit({
      direction: f.direction,
      amount,
      rate: (f.rate === '' || f.rate == null) ? null : Number(f.rate),
      method: f.method,
      area: (f.area || '').trim(),
      note: (f.note || '').trim(),
    })
  }

  const amountCurrency = f.direction === 'usd_to_cny' ? 'USD' : 'CNY'
  const amountSym      = f.direction === 'usd_to_cny' ? '$' : '¥'

  return (
    <form className="fx-form" onSubmit={submit}>
      {err && <div className="alert alert-danger py-2 small" role="alert">{t(err.key, err.vars)}</div>}
      <div className="mb-3">
        <label className="form-label">{t('fx.form.direction')}</label>
        <div className="fx-form__dir">
          {DIRECTION_CODES.map(code => (
            <label className={`fx-form__dirbtn${f.direction === code ? ' is-active' : ''}`} key={code}>
              <input type="radio" name="fx-dir" value={code}
                     checked={f.direction === code}
                     onChange={() => setF(p => ({ ...p, direction: code }))} />
              <span>{dirLabel(t, code)}</span>
              <small>{dirShort(t, code)}</small>
            </label>
          ))}
        </div>
      </div>
      <div className="row g-3">
        <div className="col-6">
          <label className="form-label">{t('fx.form.amount', { currency: amountCurrency })}</label>
          <div className="fx-converter__input">
            <span className="fx-converter__sym">{amountSym}</span>
            <input className="form-control" type="number" min="0" step="0.01" required
                   value={f.amount} onChange={set('amount')} placeholder={t('fx.form.amountPlaceholder')} />
            <span className="fx-converter__cur">{amountCurrency}</span>
          </div>
        </div>
        <div className="col-6">
          <label className="form-label">{t('fx.form.rate')} <small className="text-muted">{t('fx.form.rateHint')}</small></label>
          <input className="form-control" type="number" min="0" step="0.0001"
                 value={f.rate} onChange={set('rate')} placeholder={t('fx.form.ratePlaceholder')} />
        </div>
      </div>
      <div className="row g-3 mt-1">
        <div className="col-6">
          <label className="form-label">{t('fx.form.method')}</label>
          <select className="form-select" value={f.method} onChange={set('method')}>
            {METHOD_CODES.map(code => <option key={code} value={code}>{methodLabel(t, code)}</option>)}
          </select>
        </div>
        <div className="col-6">
          <label className="form-label">{t('fx.form.area')} <small className="text-muted">{t('fx.form.optionalHint')}</small></label>
          <input className="form-control" maxLength={100}
                 value={f.area} onChange={set('area')} placeholder={t('fx.form.areaPlaceholder')} />
        </div>
      </div>
      <div className="mb-3 mt-3">
        <label className="form-label">{t('fx.form.note')} <small className="text-muted">{t('fx.form.noteHint', { max: 200 })}</small></label>
        <textarea className="form-control" rows={3} maxLength={200}
                  value={f.note} onChange={set('note')}
                  placeholder={t('fx.form.notePlaceholder')} />
      </div>
      <Disclaimer compact />
      <div className="d-flex gap-2 justify-content-end mt-3">
        {onCancel && (
          <button type="button" className="btn btn-outline-secondary" onClick={onCancel} disabled={busy}>
            {t('common.cancel')}
          </button>
        )}
        <button type="submit" className="btn btn-primary" disabled={busy}>
          {busy ? t('common.saving') : t('fx.form.submit')}
        </button>
      </div>
    </form>
  )
}

/* ── Apply card (shown to signed-in users without FX qualification) ── */
function FxApplyCard() {
  const navigate = useNavigate()
  const { t } = useI18n()
  const apply = () => {
    try {
      navigate('/friends', { state: { openChat: 'horizon' } })
    } catch {
      navigate('/feedback')
    }
  }
  return (
    <div className="fx-apply card p-4 text-center" role="note">
      <div className="mb-3" aria-hidden="true">
        <i className="fas fa-user-shield fa-2x text-muted" />
      </div>
      <h5 className="fw-semibold mb-2">{t('fx.apply.title')}</h5>
      <p className="text-muted mb-3" style={{ maxWidth: 480, margin: '0 auto' }}>
        {t('fx.apply.body')}
      </p>
      <div>
        <button type="button" className="btn btn-primary" onClick={apply}>
          <i className="fas fa-paper-plane me-1" aria-hidden="true" />
          {t('fx.apply.contactAdmin')}
        </button>
      </div>
    </div>
  )
}

/* ── Page ──────────────────────────────────────────────────────── */
export default function Fx() {
  const { withLoading } = useLoading()
  const { user, requireAuth } = useAuth()
  const { t } = useI18n()
  usePageTitle('nav.fx')
  const me = user?.username
  // Level 3 posts without the admin's stamp. Mirrors
  // FX_POST_MIN_LEVEL in fx_controller.py; the server is the one that decides.
  const [level, setLevel] = useState(0)
  useEffect(() => {
    if (!user) { setLevel(0); return }
    let cancelled = false
    api.get('/api/auth/xp').then(d => { if (!cancelled && d.ok) setLevel(d.level || 0) })
    return () => { cancelled = true }
  }, [user])
  const canPost = Boolean(user && (
    user.role === 'horizon' || user.role === 'admin' || user.fx_qualified || level >= 3
  ))

  const SUB_TABS = useMemo(() => [
    { key: 'browse', label: t('fx.tabs.browse') },
    user && canPost && { key: 'mine',   label: t('fx.tabs.mine') },
    user && { key: 'create', label: t('fx.tabs.post') },
  ].filter(Boolean), [user, canPost, t])

  const [subTab, setSubTab]       = useState('browse')
  const [rate, setRate]           = useState(null)
  const [history, setHistory]     = useState(null)
  const [rateLoading, setRL]      = useState(true)
  const [items, setItems]         = useState([])
  const [myItems, setMyItems]     = useState([])
  const [loading, setLoading]     = useState(true)
  const [posting, setPosting]     = useState(false)
  const [error, setError]         = useState('')
  const [detail, setDetail]       = useState(null)
  const [editing, setEditing]     = useState(null)
  const [confirmDel, setConfirmDel] = useState(null)

  const loadRate = useCallback(async () => {
    setRL(true)
    const [r, h] = await Promise.all([
      api.get('/api/fx/rate'),
      api.get('/api/fx/history'),
    ])
    setRate(r); setHistory(h); setRL(false)
  }, [])

  const loadBrowse = useCallback(async () => {
    setLoading(true); setError('')
    const d = await api.get('/api/market/fx')
    if (d.ok) setItems(d.items || []); else setError(d.error || t('fx.loadFailed'))
    setLoading(false)
  }, [t])

  const loadMine = useCallback(async () => {
    if (!user) return
    setLoading(true); setError('')
    const d = await api.get('/api/market/fx/mine')
    if (d.ok) setMyItems(d.items || []); else setError(d.error || t('fx.loadFailed'))
    setLoading(false)
  }, [user, t])

  useEffect(() => { loadRate() }, [loadRate])
  useEffect(() => {
    if (subTab === 'browse') loadBrowse()
    if (subTab === 'mine')   loadMine()
  }, [subTab, loadBrowse, loadMine])

  const submitNew = async (payload) => {
    if (posting) return
    if (!requireAuth(t('fx.postAction'))) return
    setPosting(true); setError('')
    const d = await withLoading(api.post('/api/market/fx', payload), { label: t('fx.postingLabel') })
    setPosting(false)
    if (!d.ok) { setError(d.error || t('fx.postFailed')); return }
    setSubTab('mine'); loadMine()
  }

  const saveEdit = async (payload) => {
    if (!editing) return
    setPosting(true); setError('')
    const d = await api.put(`/api/market/fx/${editing.id}`, payload)
    setPosting(false)
    if (!d.ok) { setError(d.error || t('fx.saveFailed')); return }
    setEditing(null); loadMine(); if (subTab === 'browse') loadBrowse()
  }

  const markDone = async (p) => {
    const d = await api.post(`/api/market/fx/${p.id}/done`)
    if (!d.ok) { setError(d.error); return }
    loadMine(); if (subTab === 'browse') loadBrowse()
  }
  const reopen = async (p) => {
    const d = await api.post(`/api/market/fx/${p.id}/reopen`)
    if (!d.ok) { setError(d.error); return }
    loadMine(); if (subTab === 'browse') loadBrowse()
  }
  const askDelete = (p) => { setDetail(null); setConfirmDel(p) }
  const doDelete = async () => {
    const p = confirmDel; setConfirmDel(null)
    if (!p) return
    const d = await api.delete(`/api/market/fx/${p.id}`)
    if (!d.ok) { setError(d.error); return }
    loadMine(); if (subTab === 'browse') loadBrowse()
  }

  const list = subTab === 'mine' ? myItems : items

  return (
    <div className="fx-page container py-4">
      <header className="fx-header mb-3">
        <h2 className="fx-title">{t('fx.title')}</h2>
        <p className="fx-sub text-muted">{t('fx.subtitle')}</p>
      </header>

      <RateCard rate={rate} history={history} loading={rateLoading} onRefresh={loadRate} />

      <Disclaimer />

      <div className="radio-inputs my-4">
        {SUB_TABS.map(tab => (
          <label className="radio" key={tab.key}>
            <input type="radio" name="fx-subtab"
                   checked={subTab === tab.key}
                   onChange={() => setSubTab(tab.key)} />
            <span className="name">{tab.label}</span>
          </label>
        ))}
      </div>

      {error && <div className="alert alert-danger py-2" role="alert">{error}</div>}

      {subTab === 'create' ? (
        canPost ? (
          <FxForm onSubmit={submitNew} busy={posting} onCancel={() => setSubTab('browse')} />
        ) : (
          <FxApplyCard />
        )
      ) : loading ? (
        <div className="text-center py-5"><HandLoader /></div>
      ) : list.length === 0 ? (
        <div className="fx-empty text-center py-5">
          <i className="fas fa-money-bill-transfer fa-2x mb-3 text-muted" aria-hidden="true" />
          <p className="text-muted mb-3">
            {t(subTab === 'mine' ? 'fx.empty.mine' : 'fx.empty.browse')}
          </p>
          {user && (
            <button className="btn btn-primary" onClick={() => setSubTab('create')}>
              {t('fx.empty.post')}
            </button>
          )}
          {!user && <Link to="/login" className="btn btn-primary">{t('fx.empty.signInPost')}</Link>}
        </div>
      ) : (
        <div className="fx-grid">
          {list.map(p => <FxCard key={p.id} p={p} onOpen={setDetail} />)}
        </div>
      )}

      {detail && (
        <FxDetailModal
          post={detail} me={me}
          onClose={() => setDetail(null)}
          onEdit={(p) => { setDetail(null); setEditing(p) }}
          onDone={markDone} onReopen={reopen} onDelete={askDelete}
        />
      )}

      {editing && (
        <Modal onClose={() => setEditing(null)} title={t('fx.editTitle')} size="modal-lg">
          {({ titleId }) => (
            <>
              <div className="modal-header">
                <h5 className="modal-title fw-semibold" id={titleId}>{t('fx.editTitle')}</h5>
                <button type="button" className="btn-close" aria-label={t('common.close')} onClick={() => setEditing(null)} />
              </div>
              <div className="modal-body">
                <FxForm
                  initial={{
                    direction: editing.direction,
                    amount: String(editing.amount ?? ''),
                    rate:   editing.rate == null ? '' : String(editing.rate),
                    method: editing.method,
                    area:   editing.area || '',
                    note:   editing.note || '',
                  }}
                  onSubmit={saveEdit} busy={posting}
                  onCancel={() => setEditing(null)}
                />
              </div>
            </>
          )}
        </Modal>
      )}

      {confirmDel && (
        <ConfirmDialog
          title={t('fx.deleteTitle')}
          itemName={`${dirShort(t, confirmDel.direction)} ${fmtMoney(confirmDel.amount, confirmDel.direction === 'usd_to_cny' ? 'USD' : 'CNY')}`}
          message={t('common.cannotUndo')}
          confirmLabel={t('common.delete')}
          destructive
          onConfirm={doDelete}
          onClose={() => setConfirmDel(null)}
        />
      )}
    </div>
  )
}
