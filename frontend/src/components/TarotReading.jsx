import React, { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useI18n, pick } from '../i18n'
import ReadingChat from './ReadingChat'
import ReadingFeedback from './ReadingFeedback'

/**
 * The reading of the three cards as one thing — asked for, not automatic.
 *
 * The cards are already face up and their meanings already shown. This is
 * the optional second step: write your question if you want the reading to
 * speak to it, or leave it blank and it reads the moment. The server
 * interprets the spread IT drew, addressed by reading_id; nothing about the
 * cards travels up from here.
 *
 * States: idle (the invitation) → asking (waiting on the model) → done (the
 * reading, then a chance to say how well it fit) → or an error that says
 * whether trying again will cost a turn.
 */

const MAX_QUESTION = 200

export default function TarotReading({ readingId, positions, slots = [] }) {
  const { t, lang } = useI18n()
  const [question, setQuestion] = useState('')
  const [state, setState] = useState('idle')          // idle | asking | done | error
  const [reading, setReading] = useState(null)         // { reading: {...} | null, reading_text, question, rating }
  const [quota, setQuota] = useState(null)
  const [err, setErr] = useState(null)                 // { message, retryable }
  const topRef = useRef(null)

  // The questions now live right under the reading, in document flow.
  const [turns, setTurns] = useState([])
  const [turnsLoaded, setTurnsLoaded] = useState(false)
  const timers = useRef({})
  const chatBusy = turns.some(t => t.state === 'pending')


  // A fresh spread is a fresh reading.
  useEffect(() => {
    setQuestion(''); setState('idle'); setReading(null); setQuota(null)
    setErr(null)
    setTurns([]); setTurnsLoaded(false)
  }, [readingId])

  async function ask() {
    if (state === 'asking' || !readingId) return
    setState('asking')
    setErr(null)
    const q = question.trim()
    const d = await api.post('/api/tarot/reading', { reading_id: readingId, question: q || undefined })
    if (!d.ok) {
      setErr({ message: d.error || t('tarot.read.askFailed'), retryable: Boolean(d.retryable), kind: d.error_kind })
      if (d.quota) setQuota(d.quota)
      setState('error')
      return
    }
    setReading(d.reading)
    if (d.quota) setQuota(d.quota)
    setState('done')
    // The reading lands below the fold on a phone; bring it into view.
    requestAnimationFrame(() => topRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
  }

  useEffect(() => () => Object.values(timers.current).forEach(clearTimeout), [])

  const watchTurn = useCallback((fid, started = Date.now()) => {
    clearTimeout(timers.current[fid])
    timers.current[fid] = setTimeout(async () => {
      const d = await api.get(`/api/tarot/followups/${fid}`)
      if (!d.ok) return
      setTurns(prev => prev.map(t => (t.id === fid ? d.followup : t)))
      if (d.followup.state === 'pending' && Date.now() - started < 4 * 60 * 1000) watchTurn(fid, started)
    }, 2500)
  }, [])

  // Once the reading is done, pull whatever was already asked for this spread
  // so the inline chat shows history straight away.
  useEffect(() => {
    if (state !== 'done' || turnsLoaded || !readingId) return undefined
    let alive = true
    api.get(`/api/tarot/readings/${readingId}/followups`).then(d => {
      if (!alive || !d.ok) return
      setTurns(d.followups || [])
      setTurnsLoaded(true)
      ;(d.followups || []).filter(f => f.state === 'pending').forEach(f => watchTurn(f.id))
    })
    return () => { alive = false }
  }, [state, turnsLoaded, readingId, watchTurn])

  // Three starter questions, built locally from the three cards. No model
  // call, no cost: fixed sentence shapes with the first card's name dropped
  // in. The user can edit or discard before sending.
  const firstCardName = (() => {
    const c = slots[0]?.card
    return (c && pick(c, lang, 'name')) || t('tarot.read.firstCardFallback')
  })()
  const starters = [
    t('tarot.read.starter1', { card: firstCardName }),
    t('tarot.read.starter2'),
    t('tarot.read.starter3'),
  ]

  const sendQuestion = async (question) => {
    const d = await api.post(`/api/tarot/readings/${readingId}/ask`, { question })
    if (!d.ok) throw new Error(d.error || t('readingChat.sendError'))
    setTurns(prev => [...prev, d.followup])
    watchTurn(d.followup.id)
  }

  const r = reading?.reading      // parsed structure, or null when the model wandered off the schema
  const posLabel = (key) => positions.find(p => p.key === key) || { label: key, label_zh: '' }

  return (
    <section className="tarot-read" ref={topRef} aria-label={t('tarot.read.sectionAria')}>
      <h2 className="tarot-read__title">
        {t('tarot.read.title')}
      </h2>

      {state !== 'done' && (
        <div className="tarot-read__ask">
          <label className="tarot-read__label" htmlFor="tarot-question">
            {t('tarot.read.questionLabel')}
          </label>
          <textarea
            id="tarot-question"
            className="tarot-read__input"
            rows={2}
            maxLength={MAX_QUESTION}
            value={question}
            onChange={e => setQuestion(e.target.value)}
            disabled={state === 'asking'}
            placeholder={t('tarot.read.placeholder')}
          />
          <div className="tarot-read__row">
            <span className="tarot-read__hint">
              {question.length}/{MAX_QUESTION}
              {quota?.limit != null && (
                <> {t('tarot.read.quotaLeft', { remaining: quota.remaining, limit: quota.limit })}</>
              )}
            </span>
            <button
              type="button"
              className="tarot__btn"
              onClick={ask}
              disabled={state === 'asking'}
            >
              {state === 'asking' ? t('tarot.read.reading') : t('tarot.read.readIt')}
            </button>
          </div>
          {/* Honest about where the words go, in one line. */}
          <p className="tarot-read__privacy">
            {t('tarot.read.privacy')}
          </p>
        </div>
      )}

      {state === 'asking' && (
        <p className="tarot-read__wait" role="status">
          {t('tarot.read.waiting')}
        </p>
      )}

      {state === 'error' && err && (
        <div className="tarot-read__error" role="alert">
          <p className="mb-2">{err.message}</p>
          {err.retryable && (
            <button type="button" className="tarot__btn tarot__btn--quiet" onClick={ask}>{t('tarot.read.tryAgain')}</button>
          )}
        </div>
      )}

      {state === 'done' && reading && (
        <div className="tarot-read__result">
          {reading.question && (
            <p className="tarot-read__q">
              <span className="tarot-read__q-label">{t('tarot.read.youAsked')}</span> {reading.question}
            </p>
          )}

          {r ? (
            <>
              <p className="tarot-read__summary">{r.summary}</p>
              <div className="tarot-read__positions">
                {['past', 'present', 'future'].map(key => {
                  const p = posLabel(key)
                  return (
                    <div className="tarot-read__pos" key={key}>
                      <div className="tarot-read__pos-label">
                        {pick(p, lang)}
                      </div>
                      <p className="mb-0">{r[key]}</p>
                    </div>
                  )
                })}
              </div>
              <div className="tarot-read__next">
                <div className="tarot-read__pos-label">{t('tarot.read.oneSmallThing')}</div>
                <p className="mb-0">{r.next_step}</p>
              </div>
            </>
          ) : (
            // Off-schema reply: show the model's text as it came, whole.
            <p className="tarot-read__summary" style={{ whiteSpace: 'pre-wrap' }}>{reading.reading_text}</p>
          )}

          <p className="tarot-read__ai-note">
            {t('tarot.read.aiNote')}
          </p>

          <ReadingFeedback feature="tarot" readingId={reading.id} />

          <ReadingChat
            inline
            title={t('tarot.read.chatTitle')}
            subtitle={t('tarot.read.chatSubtitle')}
            turns={turns}
            onSend={sendQuestion}
            busy={chatBusy}
            starterQuestions={starters}
            placeholder={t('tarot.read.chatPlaceholder')}
          />
        </div>
      )}
    </section>
  )
}
