import React, { useEffect, useId, useState } from 'react'
import { api } from '../api'
import { useI18n, errText } from '../i18n'

/**
 * Home feature voting — the one active poll, for signed-in members.
 *
 * Before voting the card is open: the question, the three fixed options,
 * any option another member wrote in, and an "Other" line to write your own.
 * Counts stay hidden until the reader has voted (the server withholds them;
 * horizon always gets them). After voting the card folds to one line —
 * question, my choice, total — and "View results" opens the list.
 *
 * The card renders nothing while loading, when there is no active poll, or
 * when the API fails, so the home page never waits on it.
 */
export default function PollCard() {
  const { t } = useI18n()
  const [poll, setPoll]     = useState(undefined)   // undefined = loading, null = none
  const [choice, setChoice] = useState(null)        // option id | 'other'
  const [custom, setCustom] = useState('')
  const [busy, setBusy]     = useState(false)
  const [error, setError]   = useState('')
  const [open, setOpen]     = useState(false)       // results visible after voting
  const inputId = useId()

  useEffect(() => {
    let cancelled = false
    api.get('/api/polls/current').then(d => {
      if (cancelled) return
      setPoll(d && d.ok && d.poll ? d.poll : null)
    }).catch(() => { if (!cancelled) setPoll(null) })
    return () => { cancelled = true }
  }, [])

  if (!poll) return null

  const voted = Boolean(poll.my_vote)
  const total = poll.total_votes || 0
  const myOption = voted ? poll.options.find(o => o.id === poll.my_vote) : null

  async function submit(e) {
    e.preventDefault()
    if (busy || !choice) return
    const body = choice === 'other' ? { text: custom.trim() } : { option_id: choice }
    if (choice === 'other' && !body.text) { setError(t('errors.CUSTOM_REQUIRED')); return }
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
        if (next) setPoll(next)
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
    <section className="card mb-4 poll-card" aria-label={t('polls.title')}>
      <div className="card-body p-3 p-sm-4">
        <div className="poll-card__head">
          <i className="fas fa-check-to-slot poll-card__icon" aria-hidden="true" />
          <span className="poll-card__title">{t('polls.title')}</span>
          <span className="poll-card__sub">{t('polls.subtitle')}</span>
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
              <span className="poll-summary__meta">
                <span className="poll-summary__mine">
                  {t('polls.votedLine', { choice: myOption ? myOption.text : '' })}
                </span>
                <span className="poll-summary__total">{t('polls.totalVotes', { count: total })}</span>
              </span>
              <span className="poll-summary__toggle">
                {open ? t('polls.hideResults') : t('polls.showResults')}
                <i className={`fas ${open ? 'fa-chevron-up' : 'fa-chevron-down'} ms-1`} aria-hidden="true" />
              </span>
            </button>
            {open && (
              <ul className="poll-results" aria-label={t('polls.resultsAria')}>
                {poll.options.map(o => (
                  <ResultRow key={o.id} option={o} total={total} mine={o.id === poll.my_vote} t={t} />
                ))}
              </ul>
            )}
          </>
        ) : (
          <form onSubmit={submit} className="poll-form">
            <p className="poll-card__q">{poll.question}</p>
            <div className="poll-opts" role="radiogroup" aria-label={t('polls.optionsAria')}>
              {poll.options.map(o => (
                <button
                  key={o.id}
                  type="button"
                  role="radio"
                  aria-checked={choice === o.id}
                  className={'poll-opt' + (choice === o.id ? ' poll-opt--on' : '')}
                  onClick={() => { setChoice(o.id); setError('') }}
                  disabled={busy}
                >
                  <span className="poll-opt__dot" aria-hidden="true" />
                  <span className="poll-opt__text">{o.text}</span>
                  {o.is_custom && <span className="poll-opt__tag">{t('polls.customTag')}</span>}
                  {poll.counts_visible && typeof o.votes === 'number' && (
                    <span className="poll-opt__count">{t('polls.votes', { count: o.votes })}</span>
                  )}
                </button>
              ))}
              <button
                type="button"
                role="radio"
                aria-checked={choice === 'other'}
                className={'poll-opt' + (choice === 'other' ? ' poll-opt--on' : '')}
                onClick={() => { setChoice('other'); setError('') }}
                disabled={busy || poll.my_custom_submitted}
              >
                <span className="poll-opt__dot" aria-hidden="true" />
                <span className="poll-opt__text">{t('polls.other')}</span>
              </button>
            </div>

            {choice === 'other' && (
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
              <span className="poll-actions__note">{t('polls.oneVote')}</span>
              <button
                type="submit"
                className="btn btn-primary btn-sm poll-submit"
                disabled={busy || !choice || (choice === 'other' && !custom.trim())}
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
        <span className="poll-result__count">{t('polls.votes', { count: votes })}</span>
      </div>
      <div className="poll-bar" aria-hidden="true">
        <div className="poll-bar__fill" style={{ width: `${pct}%` }} />
      </div>
    </li>
  )
}
