import React, { useEffect, useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import { translate } from '../i18n/dict.js'

/**
 * Was it right?
 *
 * One tap for "right", one tap plus a reason for "not right". The chips are what
 * steer the next reading (Backend/Service/ai/feedback.py reads the tallies);
 * the free-text note stays in the table for the owner, and never reaches a
 * prompt — a note can name someone's family, job or illness, and the lesson is
 * shown to the model while it writes for a different person.
 */

/* The reason a reader picks is both a chip on screen and a value in the
   feedback table, where Backend/Service/ai/feedback.py tallies it and quotes
   it verbatim into a Chinese system prompt. So the label is translated and
   the stored value is always the Chinese one, whatever the UI language:
   switching language must not split one complaint into two tallies, and old
   rows must keep matching new ones. */
const REASON_KEYS = [
  'tarot.feedback.reason.vague',
  'tarot.feedback.reason.timing',
  'tarot.feedback.reason.mismatch',
  'tarot.feedback.reason.tone',
  'tarot.feedback.reason.other',
]
const wireValue = (key) => translate('zh', key)
const MAX_NOTE = 200

export default function ReadingFeedback({ feature, readingId, initial = null }) {
  const { t } = useI18n()
  const [verdict, setVerdict] = useState(initial?.verdict || null)
  const [reasons, setReasons] = useState(initial?.reasons || [])
  const [note, setNote] = useState(initial?.note || '')
  const [saved, setSaved] = useState(Boolean(initial?.verdict))
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')

  function adopt(f) {
    setVerdict(f?.verdict || null)
    setReasons(f?.reasons || [])
    setNote(f?.note || '')
    setSaved(Boolean(f?.verdict))
  }

  // The reading payload does not carry the vote; ask for it. Reopening a
  // reading should show what you said, not a blank question again.
  useEffect(() => {
    adopt(initial)
    if (!feature || !readingId || initial?.verdict) return undefined
    let alive = true
    api.get('/api/reading-feedback?feature=' + encodeURIComponent(feature)
            + '&reading_id=' + encodeURIComponent(readingId))
      .then(d => { if (alive && d.ok && d.feedback) adopt(d.feedback) })
      .catch(() => {})
    return () => { alive = false }
  }, [feature, readingId]) // eslint-disable-line react-hooks/exhaustive-deps

  async function save(nextVerdict, nextReasons = reasons, nextNote = note) {
    if (!feature || !readingId || busy) return
    setBusy(true)
    setErr('')
    const d = await api.post('/api/reading-feedback', {
      feature, reading_id: readingId, verdict: nextVerdict,
      reasons: nextVerdict === 'down' ? nextReasons : [],
      note: nextNote.trim() || undefined,
    })
    setBusy(false)
    if (d.ok) {
      setVerdict(nextVerdict)
      setSaved(true)
    } else {
      setErr(d.error || t('tarot.feedback.saveFailed'))
    }
  }

  function toggleReason(reason) {
    setReasons(prev => prev.includes(reason) ? prev.filter(r => r !== reason) : [...prev, reason])
  }

  function pickNo() {
    setVerdict('down')
    setSaved(false)   // the chips are the answer; nothing is stored until submit
  }

  return (
    <section className="rf" aria-label={t('tarot.feedback.ask')}>
      <div className="rf__ask">
        <span className="rf__label">{t('tarot.feedback.ask')}</span>
        <div className="rf__verdict">
          <button
            type="button"
            className={'rf__btn' + (verdict === 'up' ? ' is-on' : '')}
            aria-pressed={verdict === 'up'}
            disabled={busy}
            onClick={() => save('up', [], note)}
          >
            <i className="fas fa-check" aria-hidden="true" /> {t('tarot.feedback.yes')}
          </button>
          <button
            type="button"
            className={'rf__btn rf__btn--no' + (verdict === 'down' ? ' is-on' : '')}
            aria-pressed={verdict === 'down'}
            disabled={busy}
            onClick={pickNo}
          >
            <i className="fas fa-xmark" aria-hidden="true" /> {t('tarot.feedback.no')}
          </button>
        </div>
      </div>

      {verdict === 'down' && (
        <div className="rf__why">
          <p className="rf__why-label">{t('tarot.feedback.whyLabel')}</p>
          <div className="rf__chips">
            {REASON_KEYS.map(key => {
              const value = wireValue(key)
              return (
                <button
                  key={key}
                  type="button"
                  className={'rf__chip' + (reasons.includes(value) ? ' is-on' : '')}
                  aria-pressed={reasons.includes(value)}
                  onClick={() => toggleReason(value)}
                >
                  {t(key)}
                </button>
              )
            })}
          </div>
          <input
            type="text"
            className="rf__note"
            maxLength={MAX_NOTE}
            value={note}
            onChange={e => setNote(e.target.value)}
            placeholder={t('tarot.feedback.notePlaceholder')}
            aria-label={t('tarot.feedback.noteAria')}
          />
          <div className="rf__row">
            <span className="rf__hint">{note.length}/{MAX_NOTE}</span>
            <button
              type="button"
              className="rf__submit"
              onClick={() => save('down')}
              disabled={busy}
            >
              {busy ? t('common.saving') : saved ? t('tarot.feedback.update') : t('tarot.feedback.submit')}
            </button>
          </div>
        </div>
      )}

      {saved && verdict && (
        <p className="rf__done" role="status">
          {t('tarot.feedback.doneTitle')}<span className="rf__done-zh">
            {verdict === 'down' ? t('tarot.feedback.doneDown') : t('tarot.feedback.doneUp')}
          </span>
        </p>
      )}
      {err && <p className="rf__err" role="alert">{err}</p>}
    </section>
  )
}
