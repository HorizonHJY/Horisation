import { createPortal } from 'react-dom'
import React, { useCallback, useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import { useAuth } from '../App'
import Modal, { ConfirmDialog } from './Modal'
import { REPORT_REASONS, blockItems, canModerate, errorKey } from '../lib/moderation'

/* Report and block: the one place a member flags content or a person.
   `useReportMenu` hands back menu rows plus the dialogs they open, for a
   surface that already has a "···" menu; `ReportMenu` is that with its own
   button, for a surface that has none. */

/** The reason picker. `target` is `{type, id}` as the API names them. */
export function ReportDialog({ target, onClose, onDone }) {
  const { t } = useI18n()
  const [reason, setReason] = useState('')
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const send = async () => {
    if (!reason || busy) return
    setBusy(true)
    setError('')
    const body = { target_type: target.type, target_id: String(target.id), reason }
    if (note.trim()) body.note = note.trim()
    const res = await api.post('/api/moderation/reports', body)
    setBusy(false)
    if (res.ok) return onDone(t('moderation.report.done'))
    // Already reported is the same outcome for the person: it is with us.
    if (res.code === 'ALREADY_REPORTED') return onDone(t('moderation.report.already'))
    setError(t(errorKey('report', res.code)))
  }

  const title = t('moderation.report.title')
  // Out of the caller's subtree: a card that isolates its own stacking
  // context (the Message Board's) would otherwise paint over the dialog.
  return createPortal((
    <Modal onClose={busy ? () => {} : onClose} title={title} dismissOnBackdrop={!busy} className="report-dialog">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{title}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} disabled={busy} />
          </div>
          <div className="modal-body">
            <fieldset className="report-reasons">
              <legend className="report-reasons__legend">{t('moderation.report.why')}</legend>
              {REPORT_REASONS.map(key => (
                <label key={key} className={`report-reason${reason === key ? ' is-on' : ''}`}>
                  <input type="radio" name="report-reason" value={key} checked={reason === key}
                         onChange={() => setReason(key)} />
                  <span>{t(`moderation.report.reasons.${key}`)}</span>
                </label>
              ))}
            </fieldset>
            <label className="form-label mt-3 mb-1" htmlFor="report-note" style={{ fontSize: '.875rem' }}>
              {t('moderation.report.note')}
            </label>
            <textarea id="report-note" className="form-control" rows={3} maxLength={300} value={note}
                      onChange={e => setNote(e.target.value)} />
            <p className="report-dialog__hint">{t('moderation.report.hint')}</p>
            {error && <p className="report-dialog__error" role="alert">{error}</p>}
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={onClose} disabled={busy}>
              {t('common.cancel')}
            </button>
            <button type="button" className="btn btn-danger" onClick={send} disabled={!reason || busy}>
              {busy && <span className="spinner-border spinner-border-sm me-1" />}
              {t('moderation.report.submit')}
            </button>
          </div>
        </>
      )}
    </Modal>
  ), document.body)
}

/**
 * Menu rows and dialogs for one target.
 *
 * target: `{type, id}` to report, or null when only the person can be acted on.
 * owner / ownerName: whose content it is; gives the block row. Leave `owner`
 *   out for anonymous content: naming the author there would unmask them.
 * blocked: true when the viewer has already blocked `owner` (row becomes Unblock).
 * onDone(message): a line for the page's toast. onBlockChange(username, blocked).
 */
export function useReportMenu({ target, owner, ownerName, blocked = false, mine = false, onDone, onBlockChange }) {
  const { t } = useI18n()
  const { user } = useAuth()
  const [dialog, setDialog] = useState(null)   // 'report' | 'block' | null
  const [busy, setBusy] = useState(false)
  const close = useCallback(() => setDialog(null), [])

  const setBlock = async (on) => {
    setBusy(true)
    const path = `/api/moderation/blocks/${encodeURIComponent(owner)}`
    const res = on ? await api.post(path) : await api.delete(path)
    setBusy(false)
    setDialog(null)
    if (!res.ok) return onDone?.(t(errorKey('block', res.code)))
    onBlockChange?.(owner, on)
    onDone?.(t(on ? 'moderation.block.done' : 'moderation.block.undone', { name: ownerName || owner }))
  }

  const items = !mine && canModerate(user, owner) ? blockItems({ target, owner, blocked }).map(kind => ({
    report:  { label: t('moderation.report.action'), icon: 'fa-flag', onClick: () => setDialog('report') },
    block:   { label: t('moderation.block.action', { name: ownerName || owner }), icon: 'fa-ban', danger: true,
               onClick: () => setDialog('block') },
    unblock: { label: t('moderation.block.undo', { name: ownerName || owner }), icon: 'fa-rotate-left',
               onClick: () => setBlock(false) },
  }[kind])) : []

  const dialogs = (
    <>
      {dialog === 'report' && (
        <ReportDialog target={target} onClose={close} onDone={(line) => { setDialog(null); onDone?.(line) }} />
      )}
      {dialog === 'block' && createPortal(
        <ConfirmDialog
          title={t('moderation.block.confirmTitle', { name: ownerName || owner })}
          message={t('moderation.block.confirmBody')}
          confirmLabel={t('moderation.block.confirm')}
          busy={busy}
          onConfirm={() => setBlock(true)}
          onClose={close}
        />, document.body)}
    </>
  )
  return { items, dialogs }
}

/**
 * A "···" button with Report / Block for content that has no menu of its
 * own. The choices open as a small dialog, not a dropdown: the button sits in
 * narrow cards, card rows and dialog headers, where a dropdown is clipped or
 * runs off the screen.
 */
export default function ReportMenu({ className = '', label, ...props }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const { items, dialogs } = useReportMenu(props)
  if (!items.length) return null
  const title = label || t('moderation.menu')
  return (
    <>
      <button type="button" className={`report-menu ${className}`} aria-haspopup="dialog" aria-label={title} title={title}
              onClick={() => setOpen(true)}>
        <i className="fas fa-ellipsis-h" aria-hidden="true" />
      </button>
      {open && createPortal((
        <Modal onClose={() => setOpen(false)} title={title} size="modal-sm" className="report-sheet">
          {({ titleId }) => (
            <>
              <div className="modal-header">
                <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{title}</h5>
                <button type="button" className="btn-close" aria-label={t('common.close')} onClick={() => setOpen(false)} />
              </div>
              <div className="modal-body report-sheet__rows">
                {items.map((it, i) => (
                  <button key={i} type="button" className={`fr-menu__item${it.danger ? ' is-danger' : ''}`}
                          onClick={() => { setOpen(false); it.onClick() }}>
                    <i className={`fas ${it.icon}`} aria-hidden="true" />{it.label}
                  </button>
                ))}
              </div>
            </>
          )}
        </Modal>
      ), document.body)}
      {dialogs}
    </>
  )
}
