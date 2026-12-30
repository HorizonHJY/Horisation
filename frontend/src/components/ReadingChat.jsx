import React, { useEffect, useRef, useState } from 'react'
import { isImeEnter } from '../lib/enterSubmit'
import { useI18n } from '../i18n'

/**
 * The questions, kept off the reading.
 *
 * Two shapes, one body:
 *   • drawer  — fixed sheet with scrim and close button (bazi still opens
 *     the questions from a button)
 *   • inline  — rendered straight into the document flow, no overlay, no
 *     close, no slide; sits under the reading so the input is already there.
 *     `plain` leaves out the empty line and the character count (home card)
 *
 * Turn shape, identical for tarot and bazi:
 *   { id, question, answer, state: 'pending' | 'done' | 'error', error }
 */

const MAX_Q = 300

export default function ReadingChat({
  open, onClose, title, subtitle, turns = [],
  onSend, busy = false, placeholder, footnote,
  inline = false, plain = false, starterQuestions = [],
}) {
  const { t } = useI18n()
  const resolvedTitle = title ?? t('readingChat.defaultTitle')
  const resolvedPlaceholder = placeholder ?? t('readingChat.defaultPlaceholder')
  const [q, setQ] = useState('')
  const [err, setErr] = useState('')
  const sending = useRef(false)
  const listRef = useRef(null)
  const inputRef = useRef(null)

  // Drawer: lock the page under the sheet. Inline: never touch body scroll.
  useEffect(() => {
    if (inline || !open) return undefined
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { document.body.style.overflow = prev }
  }, [open, inline])

  useEffect(() => {
    if (inline || !open) return undefined
    const onKey = (e) => { if (e.key === 'Escape') onClose?.() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose, inline])

  // New answer landed: keep the newest turn in view.
  const lastState = turns[turns.length - 1]?.state
  useEffect(() => {
    const el = listRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [turns.length, lastState])

  useEffect(() => {
    if (!inline && open) requestAnimationFrame(() => inputRef.current?.focus())
  }, [open, inline])

  if (!inline && !open) return null

  async function send(e) {
    e?.preventDefault?.()
    const question = q.trim()
    // The ref closes the double-click gap before `busy` is re-rendered.
    if (!question || sending.current || busy) return
    sending.current = true
    setErr('')
    try {
      await onSend(question)
      setQ('')
    } catch (e2) {
      setErr(e2?.message || t('readingChat.sendError'))
    } finally {
      sending.current = false
    }
  }

  const body = (
    <>
      <div className="rc__list" ref={listRef} aria-live="polite">
        {turns.length === 0 && !plain && (
          <p className="rc__empty">
            {inline ? t('readingChat.emptyInline') : t('readingChat.emptyDrawer')}
          </p>
        )}
        {turns.map(turn => (
          <div className="rc__turn" key={turn.id}>
            <p className="rc__q">{turn.question}</p>
            {turn.state === 'done' && <p className="rc__a">{turn.answer}</p>}
            {turn.state === 'pending' && (
              <p className="rc__a rc__a--wait">
                <span className="rc__dots" aria-hidden="true"><i /><i /><i /></span>
                {t('readingChat.loading')}
              </p>
            )}
            {turn.state === 'error' && (
              <p className="rc__a rc__a--err">{turn.error?.error || t('readingChat.answerError')}</p>
            )}
          </div>
        ))}
      </div>

      <form className="rc__form" onSubmit={send}>
        {starterQuestions.length > 0 && (
          <div className="rc__starters" aria-label={t('readingChat.startersAria')}>
            {starterQuestions.map((s, i) => (
              <button
                key={i}
                type="button"
                className="rc__starter"
                disabled={busy}
                onClick={() => {
                  setQ(s)
                  requestAnimationFrame(() => inputRef.current?.focus())
                }}
              >
                {s}
              </button>
            ))}
          </div>
        )}
        <textarea
          ref={inputRef}
          className="rc__input"
          rows={2}
          maxLength={MAX_Q}
          value={q}
          onChange={e => setQ(e.target.value)}
          placeholder={resolvedPlaceholder}
          aria-label={t('readingChat.inputAria')}
          disabled={busy}
          onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !isImeEnter(e)) send(e) }}
        />
        <div className="rc__row">
          {!plain && <span className="rc__hint">{q.length}/{MAX_Q}</span>}
          <button type="submit" className="rc__send" disabled={busy || !q.trim()}>
            {lastState === 'pending' ? t('readingChat.sendingLabel') : t('readingChat.send')}
          </button>
        </div>
        {err && <p className="rc__a--err" role="alert">{err}</p>}
        {footnote && <p className="rc__foot">{footnote}</p>}
      </form>
    </>
  )

  if (inline) {
    return (
      <section className="rc rc--inline" aria-label={resolvedTitle}>
        {(title || subtitle) && (
          <header className="rc__head rc__head--inline">
            <div>
              {title && <h3 className="rc__title">{title}</h3>}
              {subtitle && <p className="rc__subtitle">{subtitle}</p>}
            </div>
          </header>
        )}
        {body}
      </section>
    )
  }

  return (
    <div className="rc" role="dialog" aria-modal="true" aria-label={resolvedTitle}>
      <button type="button" className="rc__scrim" aria-label={t('readingChat.closeAria')} onClick={onClose} />
      <section className="rc__panel">
        <header className="rc__head">
          <div>
            <h2 className="rc__title">{resolvedTitle}</h2>
            {subtitle && <p className="rc__subtitle">{subtitle}</p>}
          </div>
          <button type="button" className="rc__close" onClick={onClose} aria-label={t('readingChat.closeAria')}>
            <i className="fas fa-xmark" aria-hidden="true" />
          </button>
        </header>
        {body}
      </section>
    </div>
  )
}
