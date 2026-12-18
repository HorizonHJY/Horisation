import React, { useId, useRef, useState } from 'react'
import Modal from './Modal'
import { api } from '../api'
import { useI18n, errText } from '../i18n'
import { offerBounds, offerDelta, validateOfferAmount } from '../lib/offers'

export default function OfferSheet({ listing, onClose, onSent, showToast }) {
  const { t, fmt } = useI18n()
  const id = useId()
  const amountRef = useRef(null)
  const submittingRef = useRef(false)
  const [amount, setAmount] = useState('')
  const [message, setMessage] = useState('')
  const [saving, setSaving] = useState(false)
  const [amountError, setAmountError] = useState(null)
  const [error, setError] = useState('')
  const bounds = offerBounds(listing.price)
  const invalid = validateOfferAmount(amount, listing.price)
  const delta = amount !== '' && !invalid ? offerDelta(amount, listing.price) : null
  const shownError = invalid === 'OFFER_EQUALS_PRICE' ? invalid : amountError
  const amountErrorText = shownError ? errText({ code: shownError, params: { max: fmt.money(bounds.max) } }, t) : ''
  const close = () => { if (!submittingRef.current) onClose() }

  async function submit(e) {
    e.preventDefault()
    if (submittingRef.current) return
    if (invalid) {
      setAmountError(invalid)
      amountRef.current?.focus()
      return
    }
    if (message.length > 200) return setError(errText({ code: 'OFFER_MESSAGE_TOO_LONG' }, t))
    submittingRef.current = true
    setSaving(true)
    setError('')
    const d = await api.post(`/api/market/listings/${listing.id}/offers`, { amount: Number(amount), message: message.trim() })
    submittingRef.current = false
    setSaving(false)
    if (!d.ok) return setError(errText(d, t))
    showToast?.(t('market.offer.sent'))
    onClose()
    onSent?.(d.offer)
  }

  return (
    <Modal onClose={close} title={t('market.offer.sheetTitle')} className="filter-sheet" dismissOnBackdrop={!saving}>
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}>{t('market.offer.sheetTitle')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={close} disabled={saving} />
          </div>
          <div className="modal-body">
            <form id={id} aria-labelledby={titleId} method="post" action={`/api/market/listings/${listing.id}/offers`} onSubmit={submit} noValidate>
              <p className="fw-semibold mb-1">{listing.title}</p>
              <p className="small" id={`${id}-price`} style={{ color: 'var(--text-secondary)' }}>
                {t('market.offer.listPrice', { amount: fmt.money(listing.price) })}
              </p>
              <div className="mb-3">
                <label className="form-label" htmlFor={`${id}-amount`}>{t('market.offer.amount')} <span aria-hidden="true">*</span></label>
                <input id={`${id}-amount`} ref={amountRef} name="amount" type="number" inputMode="decimal" enterKeyHint="next"
                  className="form-control" {...bounds} required value={amount} disabled={saving}
                  aria-invalid={Boolean(shownError)} aria-describedby={`${id}-price${shownError ? ` ${id}-amount-error` : ''}`}
                  onChange={e => { setAmount(e.target.value); setAmountError(null); setError('') }}
                  onBlur={() => { if (amount !== '') setAmountError(invalid) }} />
                {amountErrorText && <p id={`${id}-amount-error`} className="field-error mb-0">{amountErrorText}</p>}
                {delta != null && <p className="small mb-0 mt-1" style={{ color: 'var(--text-secondary)' }}>
                  {t(Number(amount) <= Number(listing.price) ? 'market.offer.deltaBelow' : 'market.offer.deltaAbove', { pct: fmt.number(Math.abs(delta)) })}
                </p>}
              </div>
              <div className="mb-2">
                <label className="form-label" htmlFor={`${id}-message`}>{t('market.offer.message')} ({t('common.optional')})</label>
                <textarea id={`${id}-message`} name="message" className="form-control" rows={3} maxLength={200} value={message}
                  disabled={saving} aria-describedby={`${id}-counter`} onChange={e => setMessage(e.target.value)} />
                <div id={`${id}-counter`} className="small text-end mt-1" style={{ color: 'var(--text-muted)' }}>{t('market.offer.messageCount', { n: fmt.number(message.length) })}</div>
              </div>
              {error && <p className="field-error mb-0" role="alert">{error}</p>}
            </form>
          </div>
          <div className="modal-footer filter-sheet__footer">
            <button type="button" className="btn btn-secondary" onClick={close} disabled={saving}>{t('common.cancel')}</button>
            <button type="submit" form={id} className="btn btn-primary filter-sheet__apply" disabled={saving || Boolean(invalid)} aria-busy={saving}>
              {saving && <span className="spinner-border spinner-border-sm me-1" aria-hidden="true" />}{t('market.offer.send')}
            </button>
          </div>
        </>
      )}
    </Modal>
  )
}
