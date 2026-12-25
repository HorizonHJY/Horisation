import React, { useRef, useState } from 'react'
import { api } from '../api'
import { errText, useI18n } from '../i18n'
import Modal, { ConfirmDialog } from './Modal'

/* The owner's public link for a trip: turn it on, copy it, show or hide
   notes, turn it off. Separate from the plan ID, which lets people edit. */
export default function TripShareDialog({ plan, onChange, onClose, showToast }) {
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [copied, setCopied] = useState(false)
  const linkRef = useRef(null)
  const share = plan.share || {}
  const url = share.code ? `${window.location.origin}/travel/shared/${share.code}` : ''

  async function save(body) {
    setBusy(true)
    const d = await api.put(`/api/travel/plans/${plan.id}/share`, body)
    setBusy(false)
    if (d.ok) onChange(d.share)
    else showToast(errText(d, t), 'danger')
    return d.ok
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(url)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {
      linkRef.current?.select()   // no clipboard access: leave it selected
    }
  }

  if (stopping) {
    return (
      <ConfirmDialog
        title={t('travel.share.stopTitle')}
        itemName={plan.name}
        message={t('travel.share.stopMsg')}
        confirmLabel={t('travel.share.stop')}
        busy={busy}
        onConfirm={async () => { if (await save({ enabled: false })) showToast(t('travel.share.stopped')); setStopping(false) }}
        onClose={() => setStopping(false)}
      />
    )
  }

  return (
    <Modal onClose={onClose} title={t('travel.share.title')} className="tp-modal">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-bold" id={titleId}>{t('travel.share.title')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body ts-share">
            <p>{t(url ? 'travel.share.onBody' : 'travel.share.offBody')}</p>
            {url && (
              <>
                <div className="ts-share__link">
                  <input ref={linkRef} className="form-control" readOnly value={url}
                    aria-label={t('travel.share.link')} onFocus={e => e.target.select()} />
                  <button type="button" className="btn btn-primary tp-ibtn" onClick={copy}>
                    {copied ? t('travel.linkCopied') : t('travel.share.copy')}
                  </button>
                </div>
                <label className="ts-share__notes">
                  <input type="checkbox" className="form-check-input" checked={Boolean(share.show_notes)} aria-busy={busy}
                    onChange={e => { if (!busy) save({ enabled: true, show_notes: e.target.checked }) }} />
                  <span>
                    {t('travel.share.showNotes')}
                    <small>{t('travel.share.showNotesHint')}</small>
                  </span>
                </label>
              </>
            )}
            <p className="ts-share__fine">{t('travel.share.never')}</p>
            <p className="ts-share__fine">{t('travel.share.editHint', { id: plan.id })}</p>
          </div>
          <div className="modal-footer">
            {url ? (
              <>
                <button type="button" className="btn btn-outline-danger me-auto" disabled={busy} onClick={() => setStopping(true)}>
                  {t('travel.share.stop')}
                </button>
                <a className="btn btn-outline-secondary" href={url} target="_blank" rel="noopener noreferrer">{t('travel.share.preview')}</a>
              </>
            ) : (
              <button type="button" className="btn btn-primary" disabled={busy} onClick={() => save({ enabled: true })}>
                {busy && <span className="spinner-border spinner-border-sm me-1" />}
                {t('travel.share.start')}
              </button>
            )}
          </div>
        </>
      )}
    </Modal>
  )
}
