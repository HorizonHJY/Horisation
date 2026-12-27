import React, { useEffect, useId, useRef, useState } from 'react'
import { api } from '../api'
import { useI18n, errText } from '../i18n'
import { fmtCountdown } from '../lib/countdown'

/**
 * Home feature voting — the one active poll, for signed-in members.
 *
 * Before voting the card is open: the question, the fixed options (2–6),
 * any option another member wrote in, and an "Other" line to write your own.
 * On a multiple-choice poll (`poll.multiple`) the options are checkboxes and
 * "Other" can be ticked together with them; it is still one ballot, sent once.
 * Totals and percentages count people, so there they can pass 100% together.
 * Counts stay hidden until the reader has voted (the server withholds them;
 * horizon always gets them). After voting the card folds to the question
 * alone; "View results" opens my choice, the total and the list
 * (Horizon 2026-12-12: no choice or count on the folded line).
 *
 * The head says the vote is anonymous and counts down to the poll's deadline
 * (H:MM:SS, hours may pass 24). The countdown runs from the server's
 * `remaining_seconds`, not from `ends_at`, so a phone with a wrong clock
 * still shows the right time. At zero the form locks and says it ended; the
 * server closes the poll on its next read, so the card is gone on reload.
 *
 * The card renders nothing while loading, when there is no active poll, or
 * when the API fails. `onReady` tells the home page the first answer is in.
 */
export default function PollCard({ onReady }) {
  const { t } = useI18n()
  const [poll, setPoll]     = useState(undefined)   // undefined = loading, null = none
  const [picks, setPicks]   = useState([])          // option ids and/or 'other'
  const [custom, setCustom] = useState('')
  const [busy, setBusy]     = useState(false)
  const [error, setError]   = useState('')
  const [open, setOpen]     = useState(false)       // results visible after voting
  const inputId = useId()
  const left = useCountdown(poll ? poll.remaining_seconds : null)

  useEffect(() => {
    let cancelled = false
    api.get('/api/polls/current').then(d => {
      if (cancelled) return
      setPoll(d.ok && d.poll ? d.poll : null)
      onReady()
    })
    return () => { cancelled = true }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  if (!poll) return null

  const ended = left === 0
  const multiple = Boolean(poll.multiple)
  const voted = Boolean(poll.my_vote)
  const total = poll.total_votes || 0               // people, not ticks
  const myVotes = poll.my_votes || (voted ? [poll.my_vote] : [])
  const myText = poll.options.filter(o => myVotes.includes(o.id)).map(o => o.text).join(t('polls.choiceSep'))
  const other = picks.includes('other')
  const optRole = multiple ? 'checkbox' : 'radio'
  const dotClass = 'poll-opt__dot' + (multiple ? ' poll-opt__dot--check' : '')

  function pick(id) {
    setError('')
    if (!multiple) setPicks([id])
    else setPicks(p => (p.includes(id) ? p.filter(x => x !== id) : [...p, id]))
  }

  async function submit(e) {
    e.preventDefault()
    if (busy || !picks.length || ended) return
    const body = { option_ids: picks.filter(id => id !== 'other') }
    if (other) body.text = custom.trim()
    if (other && !body.text) { setError(t('errors.CUSTOM_REQUIRED')); return }
    setBusy(true); setError('')
    try {
      const d = await api.post(`/api/polls/${poll.id}/vote`, body)
      if (d && d.ok && d.poll) {
        setPoll(d.poll)
        setOpen(false)
        return
      }
      // A closed or vanished poll: refresh so the card reflects the server.
      if (d && (d.code === 'POLL_CLOSED' || d.code === 'POLL_NOT_FOUND' || d.code === 'ALREADY_VOTED')) {
        const cur = await api.get('/api/polls/current')
        const next = cur && cur.ok ? cur.poll : null
        if (next) {
          setPoll(next)
          // Another poll took its place: the old ticks mean nothing there.
          if (next.id !== poll.id) { setPicks([]); setCustom('') }
        }
        setError(errText(d, t, 'polls.errorGeneric'))
        return
      }
      setError(errText(d, t, 'polls.errorGeneric'))
    } catch (_) {
      setError(t('polls.errorGeneric'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="card poll-card" aria-label={t('polls.title')}>
      <div className="card-body p-3 p-sm-4">
        <div className="poll-card__head">
          <i className="fas fa-check-to-slot poll-card__icon" aria-hidden="true" />
          <span className="poll-card__title">{t('polls.title')}</span>
          <span className="poll-card__sub">{t('polls.subtitle')}</span>
          <span className="poll-card__meta">
            <span className="poll-anon">
              <i className="fas fa-user-secret me-1" aria-hidden="true" />
              {t('polls.anonymous')}
            </span>
            {left !== null && (
              <span className={'poll-timer' + (ended ? ' poll-timer--ended' : '')} role="timer" aria-live="off">
                <i className="far fa-clock me-1" aria-hidden="true" />
                {ended ? t('polls.ended') : t('polls.endsIn', { time: fmtCountdown(left) })}
              </span>
            )}
          </span>
        </div>

        {voted ? (
          <>
            <button
              type="button"
              className="poll-summary"
              aria-expanded={open}
              onClick={() => setOpen(v => !v)}
            >
              <span className="poll-summary__q">{poll.question}</span>
              <span className="poll-summary__toggle">
                {open ? t('polls.hideResults') : t('polls.showResults')}
                <i className={`fas ${open ? 'fa-chevron-up' : 'fa-chevron-down'} ms-1`} aria-hidden="true" />
              </span>
            </button>
            {open && (
              <>
                <div className="poll-summary__meta">
                  <span className="poll-summary__mine">
                    {t('polls.votedLine', { choice: myText })}
                  </span>
                  <span className="poll-summary__total">
                    {t(multiple ? 'polls.totalVoters' : 'polls.totalVotes', { count: total })}
                  </span>
                </div>
                {multiple && <p className="poll-multi-note">{t('polls.multiResultsNote')}</p>}
                <ul className="poll-results" aria-label={t('polls.resultsAria')}>
                  {poll.options.map(o => (
                    <ResultRow key={o.id} option={o} total={total} mine={myVotes.includes(o.id)} t={t} />
                  ))}
                </ul>
              </>
            )}
          </>
        ) : (
          <form onSubmit={submit} className="poll-form">
            <p className="poll-card__q">{poll.question}</p>
            {multiple && <p className="poll-multi-note">{t('polls.multiHint')}</p>}
            <div className="poll-opts" role={multiple ? 'group' : 'radiogroup'} aria-label={t('polls.optionsAria')}>
              {poll.options.map(o => (
                <button
                  key={o.id}
                  type="button"
                  role={optRole}
                  aria-checked={picks.includes(o.id)}
                  className={'poll-opt' + (picks.includes(o.id) ? ' poll-opt--on' : '')}
                  onClick={() => pick(o.id)}
                  disabled={busy || ended}
                >
                  <span className={dotClass} aria-hidden="true" />
                  <span className="poll-opt__text">{o.text}</span>
                  {o.is_custom && <span className="poll-opt__tag">{t('polls.customTag')}</span>}
                  {poll.counts_visible && typeof o.votes === 'number' && (
                    <span className="poll-opt__count">{t('polls.votes', { count: o.votes })}</span>
                  )}
                </button>
              ))}
              <button
                type="button"
                role={optRole}
                aria-checked={other}
                className={'poll-opt' + (other ? ' poll-opt--on' : '')}
                onClick={() => pick('other')}
                disabled={busy || ended || poll.my_custom_submitted}
              >
                <span className={dotClass} aria-hidden="true" />
                <span className="poll-opt__text">{t('polls.other')}</span>
              </button>
            </div>

            {other && !ended && (
              <div className="poll-other">
                <label htmlFor={inputId} className="visually-hidden">{t('polls.other')}</label>
                <input
                  id={inputId}
                  className="form-control"
                  maxLength={80}
                  value={custom}
                  placeholder={t('polls.otherPlaceholder')}
                  onChange={e => { setCustom(e.target.value); setError('') }}
                  autoFocus
                />
                <div className="poll-other__hint">{t('polls.otherHint')}</div>
              </div>
            )}

            {error && <div className="poll-error" role="alert">{error}</div>}

            <div className="poll-actions">
              <span className="poll-actions__note">{t(multiple ? 'polls.oneBallot' : 'polls.oneVote')}</span>
              <button
                type="submit"
                className="btn btn-primary btn-sm poll-submit"
                disabled={busy || ended || !picks.length || (other && !custom.trim())}
              >
                {busy ? t('polls.voting') : t('polls.vote')}
              </button>
            </div>
          </form>
        )}
      </div>
    </section>
  )
}


/** Seconds left, ticking once a second; null when the poll has no deadline.
 *  Counts from a monotonic start (performance.now), so a clock change on
 *  the device mid-countdown does not jump it. */
function useCountdown(remainingSeconds) {
  const base = useRef(null)
  const [left, setLeft] = useState(null)
  useEffect(() => {
    if (typeof remainingSeconds !== 'number') { setLeft(null); return undefined }
    base.current = { at: performance.now(), secs: remainingSeconds }
    const tick = () => {
      const gone = (performance.now() - base.current.at) / 1000
      setLeft(Math.max(0, Math.ceil(base.current.secs - gone)))
    }
    tick()
    const id = setInterval(tick, 1000)
    return () => clearInterval(id)
  }, [remainingSeconds])
  return left
}

function ResultRow({ option, total, mine, t }) {
  const votes = typeof option.votes === 'number' ? option.votes : 0
  const pct = total > 0 ? Math.round((votes / total) * 100) : 0
  return (
    <li className={'poll-result' + (mine ? ' poll-result--mine' : '')}>
      <div className="poll-result__row">
        <span className="poll-result__text">
          {option.text}
          {option.is_custom && <span className="poll-opt__tag">{t('polls.customTag')}</span>}
          {mine && <span className="poll-opt__tag poll-opt__tag--mine">{t('polls.mineTag')}</span>}
        </span>
        <span className="poll-result__count">{t('polls.votesPct', { count: votes, pct })}</span>
      </div>
      <div className="poll-bar" aria-hidden="true">
        <div className="poll-bar__fill" style={{ width: `${pct}%` }} />
      </div>
    </li>
  )
}
