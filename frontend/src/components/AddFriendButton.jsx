import React, { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useAuth } from '../App'
import { useI18n } from '../i18n'

// Every label comes from friends.addBtn.*; the username is user content.

// Share only in-flight reads, scoped to the viewer; never retain another
// account's relationship snapshot. Repeated authors on the board share reads.
const reads = new Map()
const changes = new EventTarget()
function loadRelationships(viewer) {
  if (!reads.has(viewer)) {
    reads.set(viewer, Promise.all([
      api.get('/api/friends/list'),
      api.get('/api/friends/requests/sent'),
      api.get('/api/friends/requests/pending'),
    ]).then(([friends, sent, incoming]) => {
      if (!friends.ok || !sent.ok || !incoming.ok) throw new Error('friends.addBtn.loadFailed')
      const states = new Map()
      for (const r of sent.requests || []) if (r.status === 'pending') states.set(r.to_user, 'sent')
      for (const r of incoming.requests || []) states.set(r.from_user, 'incoming')
      for (const f of friends.friends || []) states.set(f.username, 'friend')
      return states
    }).finally(() => reads.delete(viewer)))
  }
  return reads.get(viewer)
}

/** `quiet` is for a roster: nothing shows while the state loads, when it did not
 *  load, or for a friend. `name` is what a screen reader says instead of the username. */
export default function AddFriendButton({ username, name = username, compact = false, quiet = false,
  className = 'btn btn-sm btn-outline-primary', onStatusChange, showToast }) {
  const { user } = useAuth()
  const { t } = useI18n()
  const viewer = user?.username
  const [state, setState] = useState('loading')
  // A dictionary key, translated at render so a language switch updates it.
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const busy = useRef(false)

  useEffect(() => {
    let active = true
    let changed = false
    setState('loading')
    setError('')
    if (!viewer || !username || viewer === username) return
    const update = e => {
      if (e.detail.viewer === viewer && e.detail.username === username) {
        changed = true
        setState(e.detail.state)
        setError('')
      }
    }
    changes.addEventListener('change', update)
    loadRelationships(viewer).then(states => {
      if (active && !changed) setState(states.get(username) || 'available')
    }).catch(e => {
      if (active && !changed) { setState('error'); setError(e.message) }
    })
    return () => { active = false; changes.removeEventListener('change', update) }
  }, [viewer, username, retry])

  async function addFriend() {
    if (state === 'error') { setRetry(n => n + 1); return }
    if (busy.current || state !== 'available') return
    busy.current = true
    setState('sending')
    setError('')
    try {
      const d = await api.post('/api/friends/requests', { to_user: username })
      const next = d.ok ? 'sent' : d.error === 'Already friends' ? 'friend'
        : d.error === 'Request already pending' ? 'pending' : null
      if (next) {
        setState(next)
        changes.dispatchEvent(new CustomEvent('change', { detail: { viewer, username, state: next } }))
        onStatusChange?.(next, username)
        showToast?.(t(next === 'friend' ? 'friends.addBtn.toastFriend' : 'friends.addBtn.toastPending'), 'success')
      } else {
        setState('available')
        setError(d.error ? { text: d.error } : 'friends.addBtn.sendFailed')
      }
    } catch {
      setState('available')
      setError('friends.addBtn.sendFailed')
    } finally { busy.current = false }
  }

  if (!viewer || !username || viewer === username) return null
  if (quiet && ['loading', 'error', 'friend'].includes(state)) return null
  const label = t(`friends.addBtn.${state}`)
  const errorText = !error ? '' : typeof error === 'string' ? t(error) : error.text
  return (
    <span className="d-inline-flex flex-wrap align-items-center gap-1">
      <button type="button" className={className} onClick={addFriend}
        disabled={!['available', 'error'].includes(state)}
        aria-busy={state === 'loading' || state === 'sending'}
        aria-label={label + ' · ' + name} title={label}
        style={{ minWidth: 24, minHeight: 24 }}>
        <i className={'fas ' + (state === 'friend' ? 'fa-user-check' : ['sent', 'incoming', 'pending'].includes(state) ? 'fa-clock' : 'fa-user-plus')} aria-hidden="true" />
        {!compact && <span className="ms-1">{label}</span>}
      </button>
      {errorText && <span className="small text-danger" role="alert">{errorText}</span>}
    </span>
  )
}
