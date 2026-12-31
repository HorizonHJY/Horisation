import React, { useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import Modal from './Modal'

const REASONS = ['spam', 'scam', 'harassment', 'sexual', 'violence', 'illegal', 'privacy', 'other']
const ERRORS = ['SELF_REPORT', 'TARGET_NOT_FOUND', 'INVALID_REPORT']

/** Report one thing. `target` is `{type, id}` as the API names them;
 *  onDone(message) gets the line for the page's toast. */
export default function ReportDialog({ target, onDone, onClose }) {
  const { t } = useI18n()
  const [reason, setReason] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const title = t('moderation.report.title')
  const send = async () => {
    setBusy(true); setError('')
    const res = await api.post('/api/moderation/reports', { target_type: target.type, target_id: target.id, reason })
    setBusy(false)
    if (res.ok || res.code === 'ALREADY_REPORTED') onDone(t(`moderation.report.${res.ok ? 'done' : 'already'}`))
    else setError(t(`moderation.report.errors.${ERRORS.includes(res.code) ? res.code : 'generic'}`))
  }
  return <Modal onClose={busy ? () => {} : onClose} title={title} dismissOnBackdrop={!busy}>
    {({ titleId }) => <>
      <div className="modal-header">
        <h2 className="modal-title fs-6 fw-semibold" id={titleId}>{title}</h2>
        <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} disabled={busy} />
      </div>
      <div className="modal-body">
        <div role="radiogroup" aria-label={t('moderation.report.why')}>
          {REASONS.map(key => <label key={key} className="d-flex align-items-center gap-3 py-2">
            <input type="radio" className="form-check-input m-0" name="report-reason" checked={reason === key} onChange={() => setReason(key)} />
            {t(`moderation.report.reasons.${key}`)}
          </label>)}
        </div>
        {error && <p className="alert alert-danger mt-3 mb-0" role="alert">{error}</p>}
      </div>
      <div className="modal-footer">
        <button type="button" className="btn btn-secondary" onClick={onClose} disabled={busy}>{t('common.cancel')}</button>
        <button type="button" className="btn btn-danger" onClick={send} disabled={!reason || busy}>{t('moderation.report.submit')}</button>
      </div>
    </>}
  </Modal>
}
