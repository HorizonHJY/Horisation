import React, { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import Modal from './Modal'
import { LegalDialog } from './LegalText'
import { api, setAiConsentHandler } from '../api'
import { useAuth } from '../App'
import { errText, useI18n } from '../i18n'

/* Asked once, the first time something of the member's is about to go to the
   AI provider (a tarot question, BaZi birth details, a listing photo). api.js
   calls in when a route answers 428 AI_CONSENT_REQUIRED and sends the same
   request again after a yes, so the pages themselves do nothing. Several
   requests waiting at once share the one question. */
export default function AiConsent() {
  const { t } = useI18n()
  const { login } = useAuth()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [reading, setReading] = useState(false)
  const waiting = useRef([])

  const settle = useCallback((agreed) => {
    const list = waiting.current
    waiting.current = []
    setOpen(false)
    setError('')
    list.forEach(resolve => resolve(agreed))
  }, [])

  useEffect(() => {
    setAiConsentHandler(() => new Promise((resolve) => {
      waiting.current.push(resolve)
      setOpen(true)
    }))
    return () => { setAiConsentHandler(null); settle(false) }
  }, [settle])

  if (!open) return null
  if (reading) return <LegalDialog doc="privacy" onClose={() => setReading(false)} />

  const agree = async () => {
    setBusy(true)
    setError('')
    const data = await api.put('/api/auth/ai-consent')
    setBusy(false)
    if (!data.ok) return setError(errText(data, t, 'legal.ai.failed'))
    if (data.user) login(data.user)
    settle(true)
  }
  const decline = () => settle(false)

  return createPortal(
    <Modal onClose={busy ? () => {} : decline} title={t('legal.ai.title')} dismissOnBackdrop={false} className="ai-consent" backdropClassName="modal-over">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{t('legal.ai.title')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={decline} disabled={busy} />
          </div>
          <div className="modal-body">
            <p>{t('legal.ai.body')}</p>
            <ul className="ai-consent__list">
              <li>{t('legal.ai.sent')}</li>
              <li>{t('legal.ai.notSent')}</li>
              <li>{t('legal.ai.once')}</li>
            </ul>
            <button type="button" className="legal-inline" onClick={() => setReading(true)}>{t('legal.ai.readPrivacy')}</button>
            {error && <p className="small mt-3 mb-0" style={{ color: 'var(--danger-text)' }} role="alert">{error}</p>}
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={decline} disabled={busy}>{t('legal.ai.decline')}</button>
            <button type="button" className="btn btn-primary" data-ai-consent-agree onClick={agree} disabled={busy}>
              {t('legal.ai.agree')}
            </button>
          </div>
        </>
      )}
    </Modal>,
    document.body,
  )
}
