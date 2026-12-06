import React, { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useAuth } from '../App'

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
      if (!friends.ok || !sent.ok || !incoming.ok) throw new Error('好友状态加载失败，请重试')
      const states = new Map()
      for (const r of sent.requests || []) if (r.status === 'pending') states.set(r.to_user, 'sent')
      for (const r of incoming.requests || []) states.set(r.from_user, 'incoming')
      for (const f of friends.friends || []) states.set(f.username, 'friend')
      return states
    }).finally(() => reads.delete(viewer)))
  }
  return reads.get(viewer)
}

export default function AddFriendButton({ username, compact = false,
  className = 'btn btn-sm btn-outline-primary', onStatusChange, showToast }) {
  const { user } = useAuth()
  const viewer = user?.username
  const [state, setState] = useState('loading')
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
        showToast?.(next === 'friend' ? '已是好友' : '好友请求待处理', 'success')
      } else {
        setState('available')
        setError(d.error || '发送失败，请重试')
      }
    } catch {
      setState('available')
      setError('发送失败，请重试')
    } finally { busy.current = false }
  }

  if (!viewer || !username || viewer === username) return null
  const labels = { loading: '加载中', sending: '发送中', available: '加好友',
    sent: '已发送', friend: '已是好友', incoming: '待你确认', pending: '请求待处理', error: '重试' }
  const label = labels[state]
  return (
    <span className="d-inline-flex flex-wrap align-items-center gap-1">
      <button type="button" className={className} onClick={addFriend}
        disabled={!['available', 'error'].includes(state)}
        aria-busy={state === 'loading' || state === 'sending'}
        aria-label={label + ' · ' + username} title={label}
        style={{ minWidth: 24, minHeight: 24 }}>
        <i className={'fas ' + (state === 'friend' ? 'fa-user-check' : ['sent', 'incoming', 'pending'].includes(state) ? 'fa-clock' : 'fa-user-plus')} aria-hidden="true" />
        {!compact && <span className="ms-1">{label}</span>}
      </button>
      {error && <span className="small text-danger" role="alert">{error}</span>}
    </span>
  )
}
