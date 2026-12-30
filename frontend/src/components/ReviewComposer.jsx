import React, { useState } from 'react'
import { useI18n } from '../i18n'
import { reviewTagLabel } from '../lib/marketEnums'

/**
 * `tags` are review tag codes (REVIEW_TAG_CODES); the chips show the
 * dictionary text and the form submits the codes. The counterpart's name and
 * the listing title are user content and are never translated.
 */
export default function ReviewComposer({ deal, tags, onCancel, onSubmit }) {
  const { t } = useI18n()
  const [rating, setRating] = useState(5)
  const [picked, setPicked] = useState([])
  const [note,   setNote]   = useState('')
  const [busy,   setBusy]   = useState(false)
  const [err,    setErr]    = useState('')

  function toggleTag(code) {
    setPicked(p => p.includes(code) ? p.filter(x => x !== code) : [...p, code])
  }

  async function handleSubmit(e) {
    e.preventDefault()
    setBusy(true); setErr('')
    const res = await onSubmit({
      rating,
      tags: picked,
      note: note.trim() || undefined,
    })
    setBusy(false)
    if (res !== true) setErr(typeof res === 'string' ? res : t('market.review.submitFailed'))
  }

  // Never fall back to the account name; show the neutral member label.
  const counterpart = deal.counterpart?.display_name || t('common.member')

  return (
    <form
      className="mb-3 p-3"
      style={{ background: 'var(--bg-surface)', border: '1px solid var(--border-soft)', borderRadius: 10 }}
      onSubmit={handleSubmit}
    >
      <div className="fw-semibold small mb-2">
        {t('market.review.title', { name: counterpart })}
        {deal.listing_title && (
          <span className="text-muted">{t('market.review.forListing', { title: deal.listing_title })}</span>
        )}
      </div>

      <div className="d-flex align-items-center gap-1 mb-2">
        {[1,2,3,4,5].map(n => (
          <button
            key={n}
            type="button"
            className="btn btn-link p-0"
            style={{ fontSize: '1.4rem', lineHeight: 1, color: n <= rating ? '#d6a73a' : '#ddd', textDecoration: 'none' }}
            onClick={() => setRating(n)}
            aria-label={t('market.review.star', { count: n })}
          >★</button>
        ))}
        <span className="small text-muted ms-2">{rating}/5</span>
      </div>

      <div className="d-flex gap-1 flex-wrap mb-2">
        {tags.map(code => {
          const active = picked.includes(code)
          return (
            <button
              key={code}
              type="button"
              className={`btn btn-sm ${active ? 'btn-primary' : 'btn-outline-secondary'}`}
              style={{ fontSize: '.78rem', padding: '.2rem .55rem' }}
              onClick={() => toggleTag(code)}
            >{reviewTagLabel(t, code)}</button>
          )
        })}
      </div>

      <textarea
        className="form-control"
        rows={2}
        maxLength={200}
        placeholder={t('market.review.notePlaceholder')}
        value={note}
        onChange={e => setNote(e.target.value)}
      />
      <div className="small text-muted mt-1">{note.length}/200</div>

      {err && <div className="small text-danger mt-2">{err}</div>}

      <div className="d-flex justify-content-end gap-2 mt-2">
        <button type="button" className="btn btn-outline-secondary btn-sm" onClick={onCancel} disabled={busy}>
          {t('common.cancel')}
        </button>
        <button type="submit" className="btn btn-primary btn-sm" disabled={busy}>
          {busy ? t('market.review.submitting') : t('market.review.submit')}
        </button>
      </div>
    </form>
  )
}
