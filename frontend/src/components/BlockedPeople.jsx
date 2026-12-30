import React, { useEffect, useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import { errorKey } from '../lib/moderation'

/** Settings: the people I blocked, each with Unblock. Hidden while empty. */
export default function BlockedPeople() {
  const { t } = useI18n()
  const [blocks, setBlocks] = useState([])
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    let live = true
    api.get('/api/moderation/blocks').then(r => { if (live && r.ok) setBlocks(r.blocks || []) })
    return () => { live = false }
  }, [])

  const unblock = async (username) => {
    setBusy(username)
    setError('')
    const res = await api.delete(`/api/moderation/blocks/${encodeURIComponent(username)}`)
    setBusy('')
    if (!res.ok) return setError(t(errorKey('block', res.code)))
    setBlocks(list => list.filter(b => b.username !== username))
  }

  if (!blocks.length) return null
  return (
    <section className='card p-4' aria-labelledby='blocked-title' data-blocked-people>
      <h6 id='blocked-title' className='fw-semibold mb-1'>{t('moderation.block.listTitle')}</h6>
      <p className='small text-muted mb-3'>{t('moderation.block.listHint')}</p>
      {error && <p className='small text-danger' role='alert'>{error}</p>}
      <ul className='blocked-list'>
        {blocks.map(b => (
          <li key={b.username} className='blocked-list__row'>
            <span className='blocked-list__name'>{b.display_name || b.username}</span>
            <button type='button' className='btn btn-outline-secondary btn-sm' disabled={busy === b.username}
                    onClick={() => unblock(b.username)}>
              {t('moderation.block.unblock')}
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
