import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useAuth } from '../App'
import { useI18n } from '../i18n'
import { pendingKey, readPending, writePending, clearPending, resolveRevealed } from '../lib/dailyReveal'
import FaceReward from './FaceReward'
import StreakDays from './StreakDays'
import ReadingChat from './ReadingChat'
import { useSocketEvent } from './SocketProvider'

/**
 * Today's one card — a single card the server picked for this user today,
 * with two short sentences, linking into the full three-card spread.
 *
 * Once it is face up: the seven-day streak strip of /tarot/deck, then an
 * inline follow-up chat that opens on request: three questions per day, same
 * screen/quota/background path as the bazi follow-up. The daily card itself
 * is already gated behind login, so a guest never sees the chat — the whole
 * card returns null on auth/API/AI failure, and the home page still works.
 *
 * All UI copy comes from the i18n dictionary. Card names and the AI reading
 * body stay in the language the server chose.
 */

const DAILY_FOLLOWUP_LIMIT = 3

export default function DailyCard() {
  const { t } = useI18n()
  const { user } = useAuth()
  const username = user?.username || ''
  const [state, setState] = useState({ loading: true, daily: null, error: false })
  // Face up or down lives on the server (tarot_daily.revealed_at), so the
  // phone, the laptop and the home-screen app all show the same side. Once
  // turned over it stays over for the rest of the day; tomorrow is a new row.
  // localStorage keeps only a flip the server has not confirmed yet (offline,
  // or the POST failed), keyed by person + day + card so a shared browser
  // cannot carry one account's flip into another's; lib/dailyReveal.js
  // decides who wins on load.
  const [revealed, setRevealed] = useState(false)
  const [won, setWon] = useState(null)   // upgraded faces this flip earned
  const storage = typeof window !== 'undefined' ? window.localStorage : null
  const revealSent = useRef(false)
  // Fire-and-forget: the animation never waits on this. Sent once per flip;
  // a failure leaves the pending marker so the next load re-sends it.
  const sendReveal = useCallback(() => {
    if (revealSent.current) return
    revealSent.current = true
    Promise.resolve(api.post('/api/tarot/daily/reveal')).then((r) => {
      if (!r || !r.ok) { revealSent.current = false; return }
      clearPending(storage)
      if (!r.won?.length) return
      r.won.forEach(c => { new Image().src = `/tarot/${c.upgraded_img}` })
      // Today's card finishes turning (.55s) before the gift comes up.
      setTimeout(() => {
        setWon(r.won)
        setState({ loading: false, daily: r.daily, error: false })   // its face may have changed
      }, 900)
    }).catch(() => { revealSent.current = false })
  }, [storage])
  const markRevealedByServer = useCallback(() => {
    setRevealed(true)
    clearPending(storage)
  }, [storage])
  const reveal = () => {
    if (revealed) return
    setRevealed(true)   // turn now; the server call only records it
    writePending(storage, pendingKey({ username, day: state.daily?.day, card: state.daily?.card?.id }))
    sendReveal()
  }

  // Inline follow-up chat state.
  const [turns, setTurns] = useState([])
  const [remaining, setRemaining] = useState(DAILY_FOLLOWUP_LIMIT)
  const [turnsLoaded, setTurnsLoaded] = useState(false)
  const [chatOpen, setChatOpen] = useState(false)   // opt-in on every page load
  const chatId = useId()
  const timers = useRef({})
  const chatBusy = turns.some(t => t.state === 'pending')

  const starters = useMemo(
    () => [t('tarot.daily.starter1'), t('tarot.daily.starter2')],
    [t],
  )

  useEffect(() => {
    let cancelled = false
    api.get('/api/tarot/daily').then((res) => {
      if (cancelled) return
      if (res && res.ok && res.daily) {
        setState({ loading: false, daily: res.daily, error: false })
        const side = resolveRevealed({
          server: typeof res.daily.revealed === 'boolean' ? res.daily.revealed : null,
          local: readPending(storage),
          key: pendingKey({ username, day: res.daily.day, card: res.daily.card?.id }),
        })
        if (side.revealed) setRevealed(true)
        if (!side.keepLocal) clearPending(storage)
        if (side.resync) sendReveal()
      } else {
        setState({ loading: false, daily: null, error: true })
      }
    })
    return () => { cancelled = true }
  }, [])

  // Turned over on another device while this one is open: the socket says so
  // at once; a phone app coming back from the background re-asks, in case the
  // socket slept through it.
  useSocketEvent('tarot_daily_revealed', (d) => {
    if (!d || !state.daily || d.day === state.daily.day) markRevealedByServer()
  })
  useEffect(() => {
    if (revealed || !state.daily) return undefined
    const recheck = () => {
      if (document.visibilityState !== 'visible') return
      api.get('/api/tarot/daily').then((res) => {
        if (res && res.ok && res.daily && res.daily.revealed) markRevealedByServer()
      })
    }
    document.addEventListener('visibilitychange', recheck)
    return () => document.removeEventListener('visibilitychange', recheck)
  }, [revealed, state.daily, markRevealedByServer])

  // Poll one pending follow-up until it lands or times out.
  const watchTurn = useCallback((fid, started = Date.now()) => {
    clearTimeout(timers.current[fid])
    timers.current[fid] = setTimeout(async () => {
      const d = await api.get(`/api/tarot/daily/followups/${fid}`)
      if (!d || !d.ok) return
      setTurns(prev => prev.map(t => (t.id === fid ? d.followup : t)))
      if (d.followup.state === 'pending' && Date.now() - started < 4 * 60 * 1000) watchTurn(fid, started)
    }, 2500)
  }, [])

  useEffect(() => () => Object.values(timers.current).forEach(clearTimeout), [])

  // Once the daily card is in hand, pull any follow-ups already asked today.
  useEffect(() => {
    if (!state.daily || turnsLoaded) return undefined
    let alive = true
    api.get('/api/tarot/daily/followups').then(d => {
      if (!alive || !d || !d.ok) return
      setTurns(d.followups || [])
      setTurnsLoaded(true)
      if (d.quota) setRemaining(d.quota.remaining ?? Math.max(0, DAILY_FOLLOWUP_LIMIT - (d.followups?.length || 0)))
      ;(d.followups || []).filter(f => f.state === 'pending').forEach(f => watchTurn(f.id))
    })
    return () => { alive = false }
  }, [state.daily, turnsLoaded, watchTurn])

  const sendQuestion = async (question) => {
    const d = await api.post('/api/tarot/daily/ask', { question })
    if (!d.ok) {
      if (d.quota) setRemaining(d.quota.remaining ?? 0)
      throw new Error(d.error || t('tarot.daily.sendError'))
    }
    setTurns(prev => [...prev, d.followup])
    if (d.quota) setRemaining(d.quota.remaining ?? Math.max(0, remaining - 1))
    if (d.followup.state === 'pending') watchTurn(d.followup.id)
  }

  if (state.error) return null                    // never block the home page
  if (state.loading) return <DailyCardSkeleton />
  if (!state.daily) return null

  const { card, upright, text, faces } = state.daily
  const nameZh = card.name_zh || ''
  const orient = upright ? t('tarot.daily.upright') : t('tarot.daily.reversed')

  const exhausted = remaining <= 0 && !chatBusy
  const chatLocked = chatOpen && chatBusy   // an answer on its way stays in view

  return (
    <div
      className="card"
      style={{
        background: 'var(--bg-surface)',
        border: '1px solid var(--border-soft)',
        borderRadius: 18,
        overflow: 'hidden',
      }}
    >
      <div className="card-body p-3 p-sm-4 tarot-night daily-night daily-night--long">
        <div className="daily-night__scene" aria-hidden="true" />
        <div
          className="d-flex align-items-center gap-2 mb-3"
          style={{ color: 'var(--text-muted)' }}
        >
          <img src="/home/tarot.webp" alt="" width="28" height="28" draggable="false" />
          <span style={{
            fontFamily: "'Playfair Display', serif",
            fontWeight: 700,
            fontSize: '.95rem',
            letterSpacing: '.02em',
            color: 'var(--text-primary)',
          }}>
            {t('tarot.daily.titleEn')}
          </span>
          <span style={{
            fontFamily: "'Noto Serif SC', serif",
            fontStyle: 'italic',
            fontSize: '.82rem',
          }}>
            {t('tarot.daily.titleZh')}
          </span>
        </div>

        <div className="d-flex gap-3 gap-sm-4 align-items-center">
          <button
            type="button"
            className={`tarot-flip${revealed ? ' is-revealed' : ''}`}
            onClick={reveal}
            aria-pressed={revealed ? undefined : false}
            aria-label={revealed ? undefined : t('tarot.daily.revealAria')}
            tabIndex={revealed ? -1 : 0}
            style={{
              flex: '0 0 auto',
              width: 'clamp(76px, 22vw, 108px)',
              aspectRatio: '350 / 600',
              padding: 0,
              border: 0,
              background: 'transparent',
              borderRadius: 8,
              cursor: revealed ? 'default' : 'pointer',
            }}
          >
            <span className="tarot-flip__inner">
              <span className="tarot-flip__face tarot-flip__back" aria-hidden="true" />
              <span className="tarot-flip__face tarot-flip__front" aria-hidden={revealed ? undefined : true}>
                {card.img && (
                  <img
                    src={`/tarot/${card.img}`}
                    alt={card.name}
                    draggable="false"
                    style={{
                      width: '100%',
                      height: '100%',
                      objectFit: 'cover',
                      display: 'block',
                      transform: upright ? 'none' : 'rotate(180deg)',
                    }}
                  />
                )}
              </span>
            </span>
          </button>

          <div className="d-flex flex-column" style={{ flex: '1 1 auto', minWidth: 0 }}>
            {!revealed ? (
              <>
                <div style={{
                  fontFamily: "'Playfair Display', serif",
                  fontWeight: 700,
                  fontSize: 'clamp(1rem, 3.6vw, 1.15rem)',
                  color: 'var(--text-primary)',
                  lineHeight: 1.25,
                  marginBottom: 2,
                }}>
                  {t('tarot.daily.hiddenTitle')}
                </div>
                <p style={{
                  fontFamily: "'Noto Serif SC', serif",
                  fontSize: 'clamp(.88rem, 3.4vw, .95rem)',
                  lineHeight: 1.7,
                  color: 'var(--text-secondary, var(--text-primary))',
                  margin: '4px 0 12px',
                }}>
                  {t('tarot.daily.hiddenHint')}
                  {faces?.due && (
                    <strong className="daily-gift"><i className="fas fa-gift" aria-hidden="true" /> {t('tarot.faces.dueToday')}</strong>
                  )}
                </p>
                <button
                  type="button"
                  onClick={reveal}
                  className="btn btn-sm align-self-start"
                  style={{
                    fontFamily: "'Noto Serif SC', serif",
                    fontSize: '.86rem',
                    color: 'var(--t-night)',
                    background: 'var(--t-gilt)',
                    minHeight: 44,
                    border: 0,
                    borderRadius: 999,
                    padding: '8px 20px',
                  }}
                >
                  {t('tarot.daily.revealCta')}
                </button>
              </>
            ) : (
              <>
                <div style={{
                  fontFamily: "'Playfair Display', serif",
                  fontWeight: 700,
                  fontSize: 'clamp(1rem, 3.6vw, 1.15rem)',
                  color: 'var(--text-primary)',
                  lineHeight: 1.25,
                  marginBottom: 2,
                }}>
                  {card.name}
                </div>
                <div style={{
                  fontFamily: "'Noto Serif SC', serif",
                  fontSize: '.85rem',
                  color: 'var(--text-muted)',
                  marginBottom: 10,
                }}>
                  {nameZh ? `${nameZh} · ` : ''}{orient}
                </div>

                <p style={{
                  fontFamily: "'Noto Serif SC', serif",
                  fontSize: 'clamp(.88rem, 3.4vw, .95rem)',
                  lineHeight: 1.7,
                  color: 'var(--text-secondary, var(--text-primary))',
                  margin: 0,
                  flex: '1 1 auto',
                }}>
                  {text}
                </p>

                <div style={{ marginTop: 12 }}>
                  <Link
                    to="/tarot"
                    style={{
                      fontFamily: "'Noto Serif SC', serif",
                      fontSize: '.86rem',
                      color: 'var(--t-gilt)',
                      textDecoration: 'none',
                      fontWeight: 500,
                    }}
                  >
                    {t('tarot.daily.fullCta')}
                  </Link>
                </div>
              </>
            )}
          </div>
        </div>

        {revealed && (
          <>
            {faces?.reward_days && (   // an answer from before the strip has none
              <Link to="/tarot/deck" className="daily-streak">
                <StreakDays step={faces.step} rewardDays={faces.reward_days} />
              </Link>
            )}
            <div className="daily-ask">
              <button
                type="button"
                className="daily-ask__toggle"
                aria-expanded={chatOpen}
                aria-controls={chatId}
                aria-disabled={chatLocked || undefined}
                onClick={() => { if (!chatLocked) setChatOpen(v => !v) }}
              >
                {t('tarot.daily.chatCollapsedLabel')}
                <i className={`fas fa-chevron-${chatOpen ? 'up' : 'down'}`} aria-hidden="true" />
              </button>
              {chatOpen && (
                <div id={chatId}>
                  <ReadingChat
                    inline
                    plain
                    turns={turns}
                    onSend={sendQuestion}
                    busy={chatBusy || exhausted}
                    starterQuestions={exhausted || turns.length ? [] : starters}
                    placeholder={exhausted ? t('tarot.daily.placeholderExhausted') : t('tarot.daily.placeholder')}
                  />
                </div>
              )}
            </div>
          </>
        )}
      </div>
      {won && <FaceReward cards={won} onClose={() => setWon(null)} />}
    </div>
  )
}


function DailyCardSkeleton() {
  // Same layout as the real card so the home page does not reflow once the
  // real data lands.
  const shimmer = {
    background: 'linear-gradient(90deg, var(--bg-subtle) 0%, var(--bg-surface) 50%, var(--bg-subtle) 100%)',
    backgroundSize: '200% 100%',
    animation: 'daily-shimmer 1.4s ease-in-out infinite',
    borderRadius: 6,
  }
  return (
    <div
      className="card"
      style={{
        background: 'var(--bg-surface)',
        border: '1px solid var(--border-soft)',
        borderRadius: 12,
        overflow: 'hidden',
      }}
    >
      <style>{`
        @keyframes daily-shimmer { 0% { background-position: 200% 0 } 100% { background-position: -200% 0 } }
      `}</style>
      <div className="card-body p-3 p-sm-4">
        <div style={{ height: 18, width: 160, marginBottom: 14, ...shimmer }} />
        <div className="d-flex gap-3 gap-sm-4">
          <div style={{
            flex: '0 0 auto',
            width: 'clamp(76px, 22vw, 108px)',
            aspectRatio: '350 / 600',
            ...shimmer,
          }} />
          <div style={{ flex: '1 1 auto', minWidth: 0 }}>
            <div style={{ height: 16, width: '55%', marginBottom: 8, ...shimmer }} />
            <div style={{ height: 12, width: '35%', marginBottom: 16, ...shimmer }} />
            <div style={{ height: 12, width: '95%', marginBottom: 8, ...shimmer }} />
            <div style={{ height: 12, width: '80%', ...shimmer }} />
          </div>
        </div>
      </div>
    </div>
  )
}
