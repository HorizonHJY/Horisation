import React from 'react'
import { createPortal } from 'react-dom'
import { useI18n } from '../i18n'
import { shareLink } from '../lib/share'
import { Toast, useToast } from './ModuleShell'

/**
 * The one share button. `path` is the page to share, `name` what to call it in
 * the share sheet. The caller picks the look with `className`, and passes
 * children where the text is not the plain "Share".
 *
 * A share sheet speaks for itself; a copied link says so in a toast, and a
 * browser that allows neither gets the link in the toast to copy by hand.
 */
export default function ShareButton({ path, name, icon, children, className = 'btn btn-outline-secondary btn-sm', ...rest }) {
  const { t } = useI18n()
  const [toast, show] = useToast()

  async function share() {
    const url = window.location.origin + path
    const result = await shareLink({ title: name, url })
    if (result === 'copied') show(t('common.linkCopied'))
    if (result === 'failed') show(url, 'info')
  }

  return (
    <>
      <button type="button" className={className} onClick={share} {...rest}>
        {icon || <i className="fas fa-share-nodes" aria-hidden="true" />}{' '}
        {children || t('common.share')}
      </button>
      {createPortal(<Toast toast={toast} />, document.body)}
    </>
  )
}
