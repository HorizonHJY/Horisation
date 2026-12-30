import React, { useState } from 'react'
import { api } from '../api'
import { errText, useI18n } from '../i18n'
import Modal from './Modal'

/** Write what I call a friend; saving it empty goes back to their own name. */
export default function FriendRemark({ friend, onSaved, onClose }) {
  const { t } = useI18n()
  const [remark, setRemark] = useState(friend.remark || '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const close = () => { if (!busy) onClose() }

  const save = async (e) => {
    e.preventDefault()
    if (busy) return
    setBusy(true); setError('')
    const d = await api.put(`/api/friends/${encodeURIComponent(friend.username)}/remark`, { remark })
    setBusy(false)
    if (!d.ok) { setError(errText(d, t)); return }
    onSaved(d.remark)
    onClose()
  }

  return (
    <Modal onClose={close} title={t('friends.remark.title')} scrollable={false}>
      {({ titleId }) => (
        <form onSubmit={save}>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{t('friends.remark.title')}</h5>
          </div>
          <div className="modal-body">
            <input className="form-control" aria-labelledby={titleId} placeholder={friend.display_name} maxLength={30}
                   value={remark} onChange={e => setRemark(e.target.value)} enterKeyHint="done" />
            {error && <p className="small text-danger mt-2 mb-0" role="alert">{error}</p>}
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-outline-secondary" onClick={close} disabled={busy}>{t('common.cancel')}</button>
            <button type="submit" className="btn btn-primary" disabled={busy}>{t('common.save')}</button>
          </div>
        </form>
      )}
    </Modal>
  )
}
