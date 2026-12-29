import React, { useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import Modal from './Modal'
import { canDeleteAccount, deleteErrorKey } from '../lib/deleteAccount'

const BULLETS = ['listings', 'readings', 'messages', 'shared', 'username']

/**
 * Settings → Account, last card: delete my account. Password plus a typed
 * word, then DELETE /api/auth/account. `onDeleted` runs once the server has
 * removed the account; the session is already gone by then.
 */
export default function DeleteAccount({ username, onDeleted }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const [password, setPassword] = useState('')
  const [typed, setTyped] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const word = t('profile.deleteAccount.confirmWord')
  const ready = canDeleteAccount({ password, typed, word }) && !busy

  const close = () => { if (!busy) { setOpen(false); setPassword(''); setTyped(''); setError('') } }
  const submit = async (e) => {
    e.preventDefault()
    if (!ready) return
    setBusy(true)
    setError('')
    const res = await api.delete('/api/auth/account', { password })
    setBusy(false)
    if (!res.ok) return setError(t(deleteErrorKey(res.code)))
    onDeleted?.()
  }

  if (username === 'horizon') return null       // the root account cannot be deleted
  return (
    <section className='card p-4 delete-account' aria-labelledby='delete-account-title'>
      <h6 id='delete-account-title' className='fw-semibold mb-1'>{t('profile.deleteAccount.title')}</h6>
      <p className='small text-muted mb-3'>{t('profile.deleteAccount.intro')}</p>
      <button type='button' className='btn btn-outline-danger align-self-start' data-delete-account
              onClick={() => setOpen(true)}>
        {t('profile.deleteAccount.open')}
      </button>

      {open && (
        <Modal onClose={close} title={t('profile.deleteAccount.title')} dismissOnBackdrop={!busy} className='delete-account__dialog'>
          {({ titleId }) => (
            <form onSubmit={submit}>
              <div className='modal-header'>
                <h5 className='modal-title fw-semibold' id={titleId} style={{ fontSize: '1rem' }}>
                  {t('profile.deleteAccount.title')}
                </h5>
                <button type='button' className='btn-close' aria-label={t('common.close')} onClick={close} disabled={busy} />
              </div>
              <div className='modal-body'>
                <p className='mb-2'>{t('profile.deleteAccount.lead')}</p>
                <ul className='delete-account__list'>
                  {BULLETS.map(key => <li key={key}>{t(`profile.deleteAccount.bullet.${key}`)}</li>)}
                </ul>
                <label htmlFor='delete-account-password' className='form-label fw-medium'>
                  {t('profile.deleteAccount.password')}
                </label>
                <input id='delete-account-password' type='password' className='form-control mb-3' autoComplete='current-password'
                       value={password} onChange={e => setPassword(e.target.value)} required />
                <label htmlFor='delete-account-word' className='form-label fw-medium'>
                  {t('profile.deleteAccount.typeToConfirm', { word })}
                </label>
                <input id='delete-account-word' type='text' className='form-control' autoComplete='off' autoCapitalize='characters'
                       value={typed} onChange={e => setTyped(e.target.value)} required />
                {error && <p className='small text-danger mt-3 mb-0' role='alert'>{error}</p>}
              </div>
              <div className='modal-footer'>
                <button type='button' className='btn btn-secondary' onClick={close} disabled={busy}>{t('common.cancel')}</button>
                <button type='submit' className='btn btn-danger' disabled={!ready}>
                  {busy && <span className='spinner-border spinner-border-sm me-1' />}
                  {t('profile.deleteAccount.confirm')}
                </button>
              </div>
            </form>
          )}
        </Modal>
      )}
    </section>
  )
}
