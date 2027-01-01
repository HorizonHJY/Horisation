import React, { useEffect, useRef, useCallback, useId } from 'react'
import { useI18n } from '../i18n'

/**
 * Shared modal shell.
 *
 * Every modal in the app used to be a bare div: no Escape, no focus trap, no
 * role, and no scroll lock — so on iOS Safari the page scrolled behind the
 * dialog and closing it dumped you somewhere else in the list. Anything that
 * covers the page goes through here instead.
 */

const FOCUSABLE = [
  'a[href]', 'button:not([disabled])', 'input:not([disabled]):not([type="hidden"])',
  'select:not([disabled])', 'textarea:not([disabled])', '[tabindex]:not([tabindex="-1"])',
].join(',')

/** Lock the page behind the modal. Uses position:fixed rather than
 *  overflow:hidden because iOS Safari ignores the latter, then restores the
 *  exact scroll offset so closing never moves the reader. */
let scrollLocks = 0
let restoreScroll = null

export function useScrollLock(enabled = true) {
  useEffect(() => {
    if (!enabled) return
    if (scrollLocks++ === 0) {
      const y = window.scrollY
      const { body } = document
      const prev = {
        position: body.style.position,
        top: body.style.top,
        width: body.style.width,
        overflowY: body.style.overflowY,
      }
      body.style.position = 'fixed'
      body.style.top = `-${y}px`
      body.style.width = '100%'
      body.style.overflowY = 'scroll'
      restoreScroll = () => {
        Object.assign(body.style, prev)
        window.scrollTo({ top: y, behavior: 'instant' })      // Bootstrap makes it smooth, so the next lock would read 0
      }
    }
    // Modals and the loading overlay can finish in either order.
    return () => {
      if (--scrollLocks === 0) {
        restoreScroll?.()
        restoreScroll = null
      }
    }
  }, [enabled])
}

// Open dialogs, newest last: a key nobody has focus for belongs to the newest.
const openDialogs = []

export default function Modal({
  onClose,
  title,
  titleId: titleIdProp,
  size = '',              // '' | 'modal-lg'
  scrollable = true,
  dismissOnBackdrop = true,
  className = '',
  backdropClassName = '', // for a surface whose own world owns the backdrop too
  contentStyle,
  children,
}) {
  const { t } = useI18n()
  const dialogRef = useRef(null)
  const restoreRef = useRef(globalThis.document?.activeElement)   // for an autoFocus field inside, which takes the focus before any effect runs
  const generatedId = useId()
  const titleId = titleIdProp || `modal-title-${generatedId}`

  useScrollLock()

  // Move focus into the dialog, put it back on close.
  useEffect(() => {
    const node = dialogRef.current
    if (!node?.contains(document.activeElement)) restoreRef.current = document.activeElement
    if (node) {
      const first = node.querySelector(FOCUSABLE)
      ;(first || node).focus({ preventScroll: true })
    }
    openDialogs.push(dialogRef)
    return () => {
      openDialogs.splice(openDialogs.indexOf(dialogRef), 1)
      const prev = restoreRef.current
      if (prev && typeof prev.focus === 'function') prev.focus({ preventScroll: true })
    }
  }, [])

  const onKeyDown = useCallback((e) => {
    if (e.key === 'Escape') {
      e.stopPropagation()
      onClose?.()
      return
    }
    if (e.key !== 'Tab') return

    const node = dialogRef.current
    if (!node) return
    const items = Array.from(node.querySelectorAll(FOCUSABLE))
      .filter(el => el.offsetParent !== null || el === document.activeElement)
    if (items.length === 0) {
      e.preventDefault()
      return
    }
    const first = items[0]
    const last = items[items.length - 1]
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault()
      last.focus()
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault()
      first.focus()
    }
  }, [onClose])

  // A focused button that gets disabled (sending...) drops the focus to the
  // body; the keys still belong to the dialog, not to the page behind it.
  useEffect(() => {
    const onLost = (e) => {
      if (e.target !== document.body || openDialogs[openDialogs.length - 1] !== dialogRef) return
      e.stopImmediatePropagation()                       // or the dialog under it is next, once this one is gone
      onKeyDown(e)
    }
    document.addEventListener('keydown', onLost)
    return () => document.removeEventListener('keydown', onLost)
  }, [onKeyDown])

  return (
    <div
      className={`modal show d-block ${backdropClassName}`}
      style={backdropClassName ? undefined : { background: 'rgba(0,0,0,.5)' }}
      onMouseDown={dismissOnBackdrop ? (e) => { if (e.target === e.currentTarget) onClose?.() } : undefined}
      onKeyDown={onKeyDown}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={title ? titleId : undefined}
        aria-label={title ? undefined : t('common.dialog')}
        tabIndex={-1}
        className={`modal-dialog modal-dialog-centered ${size} ${scrollable ? 'modal-dialog-scrollable' : ''} ${className}`}
      >
        <div className="modal-content" style={contentStyle}>
          {typeof children === 'function' ? children({ titleId }) : children}
        </div>
      </div>
    </div>
  )
}

/**
 * Confirmation dialog for destructive actions.
 *
 * Replaces window.confirm, which on iOS Safari renders as an unstyleable
 * "horizonyhj.com says:" sheet and — worse — never named the item being
 * destroyed, because the modal that launched it had already closed.
 */
export function ConfirmDialog({
  title: titleProp,
  message,
  itemName,
  confirmLabel: confirmProp,
  cancelLabel: cancelProp,
  destructive = true,
  busy = false,
  onConfirm,
  onClose,
}) {
  const { t } = useI18n()
  // Defaults resolve at render so they follow the current language.
  const title        = titleProp   ?? t('common.areYouSure')
  const confirmLabel = confirmProp ?? t('common.delete')
  const cancelLabel  = cancelProp  ?? t('common.cancel')
  return (
    <Modal onClose={busy ? () => {} : onClose} title={title} scrollable={false} dismissOnBackdrop={!busy}>
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{title}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} disabled={busy} />
          </div>
          <div className="modal-body">
            {itemName && (
              <p className={message ? 'mb-2' : 'mb-0'} style={{ fontFamily: 'var(--font-display)', fontSize: '1.05rem', fontWeight: 600 }}>
                {itemName}
              </p>
            )}
            {message && <p className="mb-0" style={{ color: 'var(--text-secondary)', fontSize: '.9rem' }}>{message}</p>}
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={onClose} disabled={busy}>
              {cancelLabel}
            </button>
            <button
              type="button"
              className={`btn ${destructive ? 'btn-danger' : 'btn-primary'}`}
              onClick={onConfirm}
              disabled={busy}
            >
              {busy && <span className="spinner-border spinner-border-sm me-1" />}
              {confirmLabel}
            </button>
          </div>
        </>
      )}
    </Modal>
  )
}
