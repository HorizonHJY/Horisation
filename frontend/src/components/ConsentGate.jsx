import React, { useState } from 'react'
import { createPortal } from 'react-dom'
import { useLocation } from 'react-router-dom'
import Modal from './Modal'
import { AgreeSentence, LegalDialog } from './LegalText'
import { api } from '../api'
import { useAuth } from '../App'
import { errText, useI18n } from '../i18n'
import { showConsentGate } from '../lib/legal'

/* An account from before the Terms (or one an admin made) agrees once before
   going on. Nothing closes it but agreeing or signing out; the two documents
   open in its place. New accounts agree on the sign-up form and never see this. */
export default function ConsentGate() {
  const { t } = useI18n()
  const { user, login, logout } = useAuth()
  const { pathname } = useLocation()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [reading, setReading] = useState(null)
  if (!showConsentGate(user, pathname)) return null
  if (reading) return <LegalDialog doc={reading} onClose={() => setReading(null)} />

  const agree = async () => {
    setBusy(true)
    setError('')
    const data = await api.put('/api/auth/accept-terms')
    setBusy(false)
    if (data.ok && data.user) login(data.user)
    else setError(errText(data, t, 'legal.gate.failed'))
  }

  return createPortal(
    <Modal onClose={() => {}} title={t('legal.gate.title')} dismissOnBackdrop={false} className="consent-gate" backdropClassName="modal-over">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{t('legal.gate.title')}</h5>
          </div>
          <div className="modal-body">
            <p>{t('legal.gate.body')}</p>
            <p className="mb-0"><AgreeSentence onOpen={setReading} /></p>
            {error && <p className="small mt-3 mb-0" style={{ color: 'var(--danger-text)' }} role="alert">{error}</p>}
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={logout} disabled={busy}>{t('shell.logout')}</button>
            <button type="button" className="btn btn-primary" data-consent-agree onClick={agree} disabled={busy}>
              {t('legal.gate.agree')}
            </button>
          </div>
        </>
      )}
    </Modal>,
    document.body,
  )
}
