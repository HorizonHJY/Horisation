import React, { useState, useEffect, useRef } from 'react'
import { pageIcon } from '../nav'
import { PageHead } from '../components/PageShell'
import { api } from '../api'
import HandLoader from '../components/HandLoader'
import { useI18n } from '../i18n'
import { translate } from '../i18n/dict.js'

/* Truth or Dare — pick a level, get two face-down cards, flip left for a
   truth or right for a dare. A flip records the draw server-side; only a
   drawn prompt can be rated, and the first rating pays +2 XP (capped 5/day
   by xp_db). Prompt text comes from the server; every other string is a
   games.truthOrDare.* key. Level and tag values are codes, not copy. */

const LEVELS = ['ice', 'normal', 'adult', 'random']

/* A rating tag is both a chip on screen and a value in tod_db, where ratings
   are tallied per tag. The label is translated, but the stored value stays
   the Chinese wording the table already holds, whatever the UI language, so
   a language switch cannot split one tag into two tallies. */
const TAG_CODES = ['plain', 'awkward', 'fun']
const tagWire = (code) => translate('zh', `games.truthOrDare.tag.${code}`)

function pickOne(pool, used, kind) {
  const free = pool.filter(p => p.kind === kind && !used.has(p.id))
  const list = free.length ? free : pool.filter(p => p.kind === kind)
  if (!list.length) return null
  return list[Math.floor(Math.random() * list.length)]
}

export default function TruthOrDare() {
  const { t } = useI18n()
  const [level, setLevel]       = useState(null)
  const [pool, setPool]         = useState([])
  const [myRatings, setMyRatings] = useState({})
  const [loading, setLoading]   = useState(false)
  const [cards, setCards]       = useState({ truth: null, dare: null })
  const [flipped, setFlipped]   = useState({ truth: false, dare: false })
  const [used, setUsed]         = useState(() => new Set())
  const [ratingFor, setRatingFor] = useState(null)
  const [stars, setStars]       = useState(0)
  const [tags, setTags]         = useState([])
  const [toast, setToast]       = useState(null)
  const [left, setLeft]         = useState(null)
  const tickRef = useRef(null)

  useEffect(() => () => clearInterval(tickRef.current), [])
  useEffect(() => {
    if (!toast) return
    const id = setTimeout(() => setToast(null), 2600)
    return () => clearTimeout(id)
  }, [toast])

  const deal = (src) => {
    const u = new Set()
    const truth = pickOne(src, u, 'truth'); if (truth) u.add(truth.id)
    const d = pickOne(src, u, 'dare');  if (d) u.add(d.id)
    setCards({ truth, dare: d })
    setFlipped({ truth: false, dare: false })
    setUsed(u)
    setRatingFor(null); setStars(0); setTags([]); setLeft(null)
    clearInterval(tickRef.current)
  }

  const chooseLevel = async (key) => {
    setLevel(key); setLoading(true)
    const q = key === 'random' ? 'random' : key
    const d = await api.get(`/api/tod/prompts?level=${q}`)
    setLoading(false)
    if (!d.ok) { setToast(d.error || t('games.truthOrDare.loadFailed')); return }
    setPool(d.prompts || [])
    setMyRatings(d.my_ratings || {})
    deal(d.prompts || [])
  }

  const startTimer = (prompt) => {
    clearInterval(tickRef.current)
    if (!prompt?.timer) { setLeft(null); return }
    setLeft(prompt.timer)
    tickRef.current = setInterval(() => {
      setLeft(s => {
        if (s === null) return null
        if (s <= 1) { clearInterval(tickRef.current); return 0 }
        return s - 1
      })
    }, 1000)
  }

  const flip = async (kind) => {
    if (flipped[kind] || !cards[kind]) return
    const prompt = cards[kind]
    setFlipped(f => ({ ...f, [kind]: true }))
    if (kind === 'dare') startTimer(prompt)
    // Record the draw so this card may be rated.
    api.post('/api/tod/draw', { prompt_id: prompt.id })
  }

  const swap = (kind) => {
    const next = pickOne(pool, used, kind)
    if (!next) { setToast(t('games.truthOrDare.noneLeft')); return }
    setCards(c => ({ ...c, [kind]: next }))
    setFlipped(f => ({ ...f, [kind]: false }))
    setUsed(u => new Set([...u, next.id]))
    setRatingFor(null); setStars(0); setTags([])
    if (kind === 'dare') { setLeft(null); clearInterval(tickRef.current) }
  }

  const openRating = (kind) => {
    setRatingFor(kind)
    setStars(myRatings[cards[kind].id] || 0)
    setTags([])
  }

  const submitRating = async () => {
    if (!ratingFor || !stars) return
    const prompt = cards[ratingFor]
    const d = await api.post('/api/tod/rate', { prompt_id: prompt.id, rating: stars, tags })
    if (!d.ok) { setToast(d.error || t('games.truthOrDare.rateFailed')); return }
    setMyRatings(m => ({ ...m, [prompt.id]: stars }))
    setRatingFor(null)
    setToast(t(d.xp_awarded ? 'games.truthOrDare.recorded' : 'games.truthOrDare.ratingUpdated'))
  }

  if (!level) {
    return (
      <div className="tod-page page-shell page-shell--narrow">
        <PageHead title={t('games.truthOrDare.title')} icon={pageIcon('/fun/truth-or-dare')} />
        <div className="tod-levels">
          {LEVELS.map(key => (
            <button key={key} className="tod-level" onClick={() => chooseLevel(key)}>
              <span className="tod-level__name">{t(`games.truthOrDare.level.${key}`)}</span>
            </button>
          ))}
        </div>
      </div>
    )
  }

  if (loading) return <HandLoader fullPage />

  return (
    <div className="tod-page page-shell page-shell--narrow">
      <PageHead
        title={t('games.truthOrDare.title')} icon={pageIcon('/fun/truth-or-dare')}
        sub={t(`games.truthOrDare.level.${level}`)}
        actions={(
          <button className="tod-back" onClick={() => { setLevel(null); clearInterval(tickRef.current) }}>
            {`← ${t('games.truthOrDare.changeLevel')}`}
          </button>
        )}
      />

      <div className="tod-table">
        {['truth', 'dare'].map(kind => {
          const p = cards[kind]
          const isFlipped = flipped[kind]
          return (
            <div className={'tod-card' + (isFlipped ? ' is-flipped' : '') + (kind === 'dare' ? ' tod-card--dare' : '')}
                 key={kind}>
              <button className="tod-card__inner" onClick={() => flip(kind)} disabled={!p}
                      aria-label={t(kind === 'truth' ? 'games.truthOrDare.flipTruth' : 'games.truthOrDare.flipDare')}>
                <span className="tod-card__face tod-card__back">
                  <span className="tod-card__mark">{t(kind === 'truth' ? 'games.truthOrDare.truthMark' : 'games.truthOrDare.dareMark')}</span>
                  <span className="tod-card__label">{t(`games.truthOrDare.${kind}`)}</span>
                  <span className="tod-card__tap">{t('games.truthOrDare.tapToFlip')}</span>
                </span>
                <span className="tod-card__face tod-card__front">
                  <span className="tod-card__kind">{t(`games.truthOrDare.${kind}`)}</span>
                  <span className="tod-card__text">{p?.text}</span>
                  {kind === 'dare' && left !== null && (
                    <span className={'tod-timer' + (left === 0 ? ' is-done' : '')}>
                      {left === 0 ? t('games.truthOrDare.timeUp') : t('games.truthOrDare.seconds', { n: left })}
                    </span>
                  )}
                </span>
              </button>

              {isFlipped && (
                <div className="tod-card__actions">
                  <button className="tod-mini" onClick={() => swap(kind)}>{t('games.truthOrDare.swap')}</button>
                  <button className="tod-mini tod-mini--done" onClick={() => openRating(kind)}>{t('common.done')}</button>
                </div>
              )}

              {ratingFor === kind && (
                <div className="tod-rate">
                  <div className="tod-rate__q">{t('games.truthOrDare.rateQ')}</div>
                  <div className="tod-rate__stars">
                    {[1, 2, 3, 4, 5].map(n => (
                      <button key={n} className={'tod-star' + (n <= stars ? ' is-on' : '')}
                              onClick={() => setStars(n)} aria-label={t('games.truthOrDare.starLabel', { count: n, n })}>★</button>
                    ))}
                  </div>
                  <div className="tod-rate__tags">
                    {TAG_CODES.map(code => {
                      const value = tagWire(code)
                      return (
                      <button key={code}
                              className={'tod-tag' + (tags.includes(value) ? ' is-on' : '')}
                              onClick={() => setTags(v => v.includes(value) ? v.filter(x => x !== value) : [...v, value])}>
                        {t(`games.truthOrDare.tag.${code}`)}
                      </button>
                      )
                    })}
                  </div>
                  <button className="tod-submit" disabled={!stars} onClick={submitRating}>{t('games.truthOrDare.submit')}</button>
                </div>
              )}
            </div>
          )
        })}
      </div>

      <div className="tod-foot">
        <button className="tod-reset" onClick={() => deal(pool)}>{t('games.truthOrDare.redeal')}</button>
        <span className="tod-count">{t('games.truthOrDare.usedCount', { n: used.size })}</span>
      </div>

      {toast && <div className="tod-toast">{toast}</div>}
    </div>
  )
}
