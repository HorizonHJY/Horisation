import { useCallback, useEffect, useState } from 'react'
import { PageIcon } from '../components/PageShell'
import { pageIcon } from '../nav'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useI18n, pick } from '../i18n'
import ReadingFeedback from '../components/ReadingFeedback'
import LoadState, { useLoad } from '../components/LoadState'

/**
 * Past spreads — every reading of yours that was interpreted, newest first.
 *
 * Draws that were never read are not here (GET /api/tarot/readings skips
 * them): three cards with no words is nothing to look back at. Each row is a
 * <details>, so the list stays scannable and a reading opens in place; the
 * point of the page is "what did I draw last month, and did it fit".
 */

const PAGE = 20
const KEYS = ['past', 'present', 'future']

/** read_at is naive UTC from the server; mark it so before formatting. */
function when(iso, fmt) {
  if (!iso) return ''
  return fmt.datetime(iso.endsWith('Z') ? iso : `${iso}Z`)
}

function Stars({ value }) {
  const { t } = useI18n()
  if (!value) return <span className="tarot-hist__unrated">{t('tarot.hist.notRated')}</span>
  return (
    <span className="tarot-hist__stars" aria-label={t('tarot.hist.ratedAria', { n: value })}>
      {[1, 2, 3, 4, 5].map(n => (
        <i key={n} className={`fas fa-star${n <= value ? ' is-on' : ''}`} aria-hidden="true" />
      ))}
    </span>
  )
}

function RateRow({ id, value, onChange }) {
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [hover, setHover] = useState(0)

  const rate = async (n) => {
    if (busy || n === value) return
    setBusy(true); setErr('')
    const d = await api.post(`/api/tarot/readings/${id}/rating`, { rating: n })
    setBusy(false)
    if (!d.ok) { setErr(d.error || t('tarot.hist.rateFailed')); return }
    onChange(n)
  }

  return (
    <div className="tarot-hist__rate">
      <span className="tarot-hist__rate-label">{t('tarot.hist.rateLabel')}</span>
      <span className="tarot-hist__rate-stars" onMouseLeave={() => setHover(0)}>
        {[1, 2, 3, 4, 5].map(n => {
          const on = hover ? n <= hover : n <= (value || 0)
          return (
            <button
              key={n}
              type="button"
              className={`tarot-hist__rate-star${on ? ' is-on' : ''}`}
              onClick={() => rate(n)}
              onMouseEnter={() => setHover(n)}
              onFocus={() => setHover(n)}
              onBlur={() => setHover(0)}
              disabled={busy}
              aria-label={t('tarot.hist.rateStarAria', { n })}
            >
              <i className="fas fa-star" aria-hidden="true" />
            </button>
          )
        })}
      </span>
      {err && <span className="tarot-hist__rate-err" role="alert" onAnimationEnd={() => setErr('')}>{err}</span>}
    </div>
  )
}

function Row({ item: initial }) {
  const { t, lang, fmt } = useI18n()
  const [item, setItem] = useState(initial)
  const r = item.reading
  const spread = item.spread || []
  const label = (key) => spread.find(e => e.position.key === key)?.position || { label: key, label_zh: '' }
  const teaser = item.question || r?.summary || item.reading_text || ''

  return (
    <details className="tarot-hist__item">
      <summary className="tarot-hist__summary">
        <div className="tarot-hist__cards" aria-hidden="true">
          {spread.map(e => (
            <img key={e.position.key} src={`/tarot/${e.card.img}`} alt="" loading="lazy" draggable="false" />
          ))}
        </div>
        <div className="tarot-hist__meta">
          <div className="tarot-hist__top">
            <time dateTime={item.read_at}>{when(item.read_at, fmt)}</time>
            <Stars value={item.rating} />
          </div>
          <div className="tarot-hist__names">
            {spread.map(e => pick(e.card, lang, 'name')).join(' ')}
          </div>
          {teaser && (
            <p className="tarot-hist__teaser">
              {item.question && <span className="tarot-read__q-label">{t('tarot.read.youAsked')}</span>}
              {teaser}
            </p>
          )}
        </div>
        <i className="fas fa-chevron-down tarot-hist__chev" aria-hidden="true" />
      </summary>

      <div className="tarot-hist__body">
        {r ? (
          <>
            <p className="tarot-read__summary">{r.summary}</p>
            <div className="tarot-read__positions">
              {KEYS.map(key => {
                const p = label(key)
                const card = spread.find(e => e.position.key === key)?.card
                return (
                  <div className="tarot-read__pos" key={key}>
                    <div className="tarot-read__pos-label">
                      {pick(p, lang)}
                      {card && <span className="tarot-hist__pos-card"> {pick(card, lang, 'name')}</span>}
                    </div>
                    <p className="mb-0">{r[key]}</p>
                  </div>
                )
              })}
            </div>
            {r.next_step && (
              <div className="tarot-read__next">
                <div className="tarot-read__pos-label">{t('tarot.hist.oneSmallThing')}</div>
                <p className="mb-0">{r.next_step}</p>
              </div>
            )}
          </>
        ) : (
          <p className="tarot-read__summary" style={{ whiteSpace: 'pre-wrap' }}>{item.reading_text}</p>
        )}
        {item.rating_note && <p className="tarot-hist__note">“{item.rating_note}”</p>}

        <RateRow id={item.id} value={item.rating} onChange={(n) => setItem(prev => ({ ...prev, rating: n }))} />

        <ReadingFeedback feature="tarot" readingId={item.id} />
      </div>
    </details>
  )
}

export default function TarotHistory() {
  const { t } = useI18n()
  const list = useLoad(d => d.readings)
  const { data: items, setData, load } = list
  const [busy, setBusy] = useState(false)
  const [more, setMore] = useState(false)
  const [error, setError] = useState('')

  const page = useCallback(async (before) => {
    const d = await api.get(`/api/tarot/readings?${new URLSearchParams({ limit: PAGE, ...(before && { before }) })}`)
    // A full page might have more behind it; a short one is the end.
    if (d.ok) setMore(d.readings.length === PAGE)
    return d
  }, [])
  const older = async () => {
    setBusy(true); setError('')
    const d = await page(items.at(-1).read_at)
    setBusy(false)
    if (d.ok) setData(rows => [...rows, ...d.readings])
    else setError(t('common.loadFailed'))
  }

  useEffect(() => { load('readings', page) }, [load, page])

  return (
    <div className="tarot">
      <div className="tarot__inner tarot-hist">
        <div className="tarot__head">
          <div>
            <h1 className="tarot__title"><PageIcon icon={pageIcon('/tarot/history')} inline />{t('tarot.hist.title')}</h1>
            <p className="tarot__subtitle">{t('tarot.hist.subtitle')}</p>
          </div>
          <Link to="/tarot" className="tarot__head-link back-on-desktop">
            <i className="fas fa-arrow-left" aria-hidden="true" /> {t('tarot.hist.newReading')}
          </Link>
        </div>

        {!items && <LoadState of={list} />}
        {items?.length === 0 && (
          <div className="tarot-hist__empty">
            <p>{t('tarot.hist.empty')}</p>
            <Link to="/tarot" className="tarot__btn">{t('tarot.page.start')}</Link>
          </div>
        )}

        <div className="tarot-hist__list">
          {items?.map(item => <Row key={item.id} item={item} />)}
        </div>

        {error && <p className="text-center" role="alert">{error}</p>}
        {more && (
          <div className="tarot__actions">
            <button
              type="button"
              className="tarot__btn tarot__btn--quiet"
              onClick={older}
              disabled={busy}
            >
              {t('tarot.hist.older')}
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
