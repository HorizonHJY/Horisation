import React, { useState, useEffect, useRef } from 'react'
import { pageIcon } from '../nav'
import { ConfirmDialog } from '../components/Modal'
import { PageHead } from '../components/PageShell'
import { api } from '../api'
import { Stage, Weather } from './tod/Scenes'
import './tod/game.css'
import { useI18n } from '../i18n'
import { translate } from '../i18n/dict.js'
import { deal, markSeen, newGame, swapCard } from '../lib/todDeal'

/* Truth or Dare — pick a level, get two face-down cards, flip left for a
   truth or right for a dare. A flip records the draw server-side; only a
   drawn prompt can be rated, and the first rating pays +2 XP (capped 5/day
   by xp_db). Prompt text comes from the server; every other string is a
   games.truthOrDare.* key. What has already been used, and when a pile is
   shuffled again, is decided in lib/todDeal.js. Level and tag values are codes, not copy. */

const LEVELS = ['ice', 'normal', 'adult', 'random']

/* These two deal 18+ cards. The first tap on either asks, once per device;
   without storage it asks every time. */
const HAS_ADULT = ['adult', 'random']
const ADULT_KEY = 'archbay.tod.adult_ok'
const adultOk = () => { try { return localStorage.getItem(ADULT_KEY) === '1' } catch { return false } }
const saveAdultOk = () => { try { localStorage.setItem(ADULT_KEY, '1') } catch { /* asks again next time */ } }

/* A rating tag is both a chip on screen and a value in tod_db, where ratings
   are tallied per tag. The label is translated, but the stored value stays
   the Chinese wording the table already holds, whatever the UI language, so
   a language switch cannot split one tag into two tallies. */
const TAG_CODES = ['plain', 'awkward', 'fun']
const tagWire = (code) => translate('zh', `games.truthOrDare.tag.${code}`)

export default function TruthOrDare() {
  const { t } = useI18n()
  const [level, setLevel]       = useState(null)
  const [pool, setPool]         = useState([])
  const [myRatings, setMyRatings] = useState({})
  const [loading, setLoading]   = useState(false)
  const [asking, setAsking]     = useState(null)   // level waiting for the 18+ yes
  const [game, setGame]         = useState(newGame)
  const [drawn, setDrawn]       = useState(0)
  const [flipped, setFlipped]   = useState({ truth: false, dare: false })
  const [ratingFor, setRatingFor] = useState(null)
  const [stars, setStars]       = useState(0)
  const [tags, setTags]         = useState([])
  const [toast, setToast]       = useState(null)
  const [left, setLeft]         = useState(null)
  const [reaction, setReaction] = useState(null)
  const [hidden, setHidden] = useState(document.hidden)
  const [offscreen, setOffscreen] = useState(false)
  const [reduced, setReduced] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const paused = hidden || offscreen || reduced
  const page = useRef(null)
  const tickRef = useRef(null)
  const { cards } = game

  useEffect(() => {
    const visibility = () => setHidden(document.hidden)
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)')
    const change = () => setReduced(motion.matches)
    motion.addEventListener('change', change)
    document.addEventListener('visibilitychange', visibility)
    const observer = new IntersectionObserver(([item]) => {
      setOffscreen(!item.isIntersecting)
    })
    observer.observe(page.current)
    return () => {
      document.removeEventListener('visibilitychange', visibility)
      motion.removeEventListener('change', change)
      observer.disconnect()
      clearInterval(tickRef.current)
    }
  }, [])

  const react = (kind, name) => setReaction(prev => ({ kind, name, id: (prev?.id || 0) + 1 }))
  useEffect(() => {
    if (!toast) return
    const id = setTimeout(() => setToast(null), 2600)
    return () => clearTimeout(id)
  }, [toast])

  // Put the next cards on the table, and say so when a pile was shuffled again.
  const place = ({ game: next, reshuffled }) => {
    setGame(next)
    if (reshuffled.length === 2) setToast(t('games.truthOrDare.reshuffledBoth'))
    else if (reshuffled.length) setToast(t('games.truthOrDare.reshuffled', { kind: t(`games.truthOrDare.${reshuffled[0]}`) }))
  }

  const dealFrom = (src) => {
    setReaction(null)
    place(deal(game, src))
    setFlipped({ truth: false, dare: false })
    setRatingFor(null); setStars(0); setTags([]); setLeft(null)
    clearInterval(tickRef.current)
  }

  const chooseLevel = async (key) => {
    if (loading) return
    setLoading(true)
    const d = await api.get(`/api/tod/prompts?level=${key}`)
    setLoading(false)
    if (!d.ok || !d.prompts?.length) {
      setToast(t('games.truthOrDare.loadFailed'))
      return
    }
    setLevel(key)
    setPool(d.prompts || [])
    setMyRatings(d.my_ratings || {})
    dealFrom(d.prompts || [])
  }

  const startTimer = (prompt) => {
    clearInterval(tickRef.current)
    if (!prompt?.timer) { setLeft(null); return }
    setLeft(prompt.timer)
    const end = Date.now() + prompt.timer * 1000
    tickRef.current = setInterval(() => {
      const remaining = Math.max(0, Math.ceil((end - Date.now()) / 1000))
      setLeft(remaining)
      if (!remaining) clearInterval(tickRef.current)
    }, 1000)
  }

  const flip = async (kind) => {
    if (flipped[kind] || !cards[kind]) return
    const prompt = cards[kind]
    setReaction(null)
    setFlipped(f => ({ ...f, [kind]: true }))
    setGame(g => markSeen(g, prompt))
    setDrawn(n => n + 1)
    if (kind === 'dare') startTimer(prompt)
    // Record the draw so this card may be rated.
    api.post('/api/tod/draw', { prompt_id: prompt.id })
  }

  const swap = (kind) => {
    react(kind, 'tod-relief')
    place(swapCard(game, pool, kind))
    setFlipped(f => ({ ...f, [kind]: false }))
    setRatingFor(null); setStars(0); setTags([])
    if (kind === 'dare') { setLeft(null); clearInterval(tickRef.current) }
  }

  const openRating = (kind) => {
    react(kind, 'tod-cheer')
    setRatingFor(kind)
    setStars(myRatings[cards[kind].id] || 0)
    setTags([])
  }

  useEffect(() => {
    if (ratingFor) page.current?.querySelector('.tod-rate')?.scrollIntoView({ block: 'nearest' })
  }, [ratingFor])

  const submitRating = async () => {
    if (!ratingFor || !stars) return
    const prompt = cards[ratingFor]
    const d = await api.post('/api/tod/rate', { prompt_id: prompt.id, rating: stars, tags })
    if (!d.ok) { setToast(d.error || t('games.truthOrDare.rateFailed')); return }
    setMyRatings(m => ({ ...m, [prompt.id]: stars }))
    setRatingFor(null)
    setToast(t(d.xp_awarded ? 'games.truthOrDare.recorded' : 'games.truthOrDare.ratingUpdated'))
  }

  const shell = {
    ref: page, className: 'tod-page page-shell page-shell--narrow',
    'data-paused': paused,
  }
  const notice = toast && <div className="tod-toast" role="status">{toast}</div>

  if (!level) {
    return (
      <>
        <div {...shell}>
          <PageHead title={t('games.truthOrDare.title')} icon={pageIcon('/fun/truth-or-dare')} />
          <div className="tod-levels" aria-busy={loading}>
            {LEVELS.map(key => (
              <button key={key} className={'tod-level tod-' + key}
                      disabled={loading}
                      onClick={() => (HAS_ADULT.includes(key) && !adultOk() ? setAsking(key) : chooseLevel(key))}>
                <Weather level={key} />
                <span className="tod-level__name">{t(`games.truthOrDare.level.${key}`)}</span>
              </button>
            ))}
          </div>
          {notice}
        </div>
        {/* Outside .tod-page, whose button reset would strip the dialog's own buttons. */}
        {asking && (
          <ConfirmDialog
            title={t('games.truthOrDare.adultTitle')}
            message={t('games.truthOrDare.adultMsg')}
            confirmLabel={t('games.truthOrDare.adultYes')}
            destructive={false}
            onClose={() => setAsking(null)}
            onConfirm={() => { saveAdultOk(); setAsking(null); chooseLevel(asking) }}
          />
        )}
      </>
    )
  }

  return (
    <div {...shell}>
      <PageHead
        title={t('games.truthOrDare.title')} icon={pageIcon('/fun/truth-or-dare')}
        actions={(
          <button className="tod-back" onClick={() => { setLevel(null); clearInterval(tickRef.current) }}>
            {`← ${t(`games.truthOrDare.level.${level}`)} · ${t('games.truthOrDare.changeLevel')}`}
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
                      aria-disabled={isFlipped}
                      aria-label={isFlipped ? undefined : t(kind === 'truth' ? 'games.truthOrDare.flipTruth' : 'games.truthOrDare.flipDare')}>
                <Stage kind={kind} prompt={p} flipped={isFlipped} left={left} t={t}
                       reaction={reaction?.kind === kind ? reaction : null} />
              </button>

              {isFlipped && (
                <div className="tod-card__actions">
                  <button className="tod-mini" onClick={() => swap(kind)}>{t('games.truthOrDare.swap')}</button>
                  <button className="tod-mini tod-mini--done" onClick={() => openRating(kind)}>{t('common.done')}</button>
                </div>
              )}
            </div>
          )
        })}
      </div>

      {ratingFor && (
        <div className="tod-rate" role="group" aria-label={t(`games.truthOrDare.${ratingFor}`)}>
          <div className="tod-rate__q">{t('games.truthOrDare.rateQ')}</div>
          <div className="tod-rate__stars">
            {[1, 2, 3, 4, 5].map(n => (
              <button key={n} className={'tod-star' + (n <= stars ? ' is-on' : '')}
                      aria-pressed={n === stars} onClick={() => setStars(n)} aria-label={t('games.truthOrDare.starLabel', { count: n, n })}>★</button>
            ))}
          </div>
          <div className="tod-rate__tags">
            {TAG_CODES.map(code => {
              const value = tagWire(code)
              return (
              <button key={code}
                      className={'tod-tag' + (tags.includes(value) ? ' is-on' : '')}
                      aria-pressed={tags.includes(value)} onClick={() => setTags(v => v.includes(value) ? v.filter(x => x !== value) : [...v, value])}>
                {t(`games.truthOrDare.tag.${code}`)}
              </button>
              )
            })}
          </div>
          <button className="tod-submit" disabled={!stars} onClick={submitRating}>{t('games.truthOrDare.submit')}</button>
        </div>
      )}
      <div className="tod-foot">
        <button className="tod-reset" onClick={() => dealFrom(pool)}>{t('games.truthOrDare.redeal')}</button>
        <span className="tod-count">{t('games.truthOrDare.usedCount', { n: drawn })}</span>
      </div>

      {notice}
    </div>
  )
}
