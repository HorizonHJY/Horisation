import React, { useState, useEffect, useRef, useCallback } from 'react'
import { api } from '../api'
import { isImeEnter } from '../lib/enterSubmit'
import { useI18n } from '../i18n'
import './Groups.css'

// ── Small shared bits ────────────────────────────────────────────────────────
function Avatar({ display, avatar, size = 38 }) {
  if (avatar) return (
    <img src={avatar} alt={display}
      style={{ width: size, height: size, borderRadius: '50%', objectFit: 'cover', flexShrink: 0 }} />
  )
  return (
    <div style={{
      width: size, height: size, borderRadius: '50%', background: '#6b9cdb', color: '#fff',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
      fontWeight: 700, fontSize: size * 0.4, flexShrink: 0,
    }}>{display?.[0]?.toUpperCase() || '?'}</div>
  )
}

function sameDay(a, b) {
  return a.getFullYear() === b.getFullYear()
      && a.getMonth() === b.getMonth()
      && a.getDate() === b.getDate()
}

function dateLabel(iso, t, fmt) {
  const d = new Date(iso)
  const now = new Date()
  if (sameDay(d, now)) return t('groups.today')
  const yest = new Date(now); yest.setDate(yest.getDate() - 1)
  if (sameDay(d, yest)) return t('groups.yesterday')
  return fmt.date(iso, 'long')
}

// ── Main page ────────────────────────────────────────────────────────────────
export default function Groups() {
  const { t, fmt } = useI18n()
  const [groups, setGroups] = useState([])
  const [active, setActive] = useState(null)          // group detail object
  const [messages, setMessages] = useState([])
  const [loading, setLoading] = useState(true)

  const [showCreate, setShowCreate] = useState(false)
  const [newName, setNewName] = useState('')
  const [showAdd, setShowAdd] = useState(false)
  const [searchQ, setSearchQ] = useState('')
  const [searchRes, setSearchRes] = useState([])
  const [showRename, setShowRename] = useState(false)
  const [renName, setRenName] = useState('')

  const [draft, setDraft] = useState('')
  const msgEndRef = useRef(null)
  const me = useRef(null)
  try { me.current = me.current || JSON.parse(localStorage.getItem('horisation_user') || 'null')?.username } catch {}

  const loadGroups = useCallback(async () => {
    const r = await api.get('/api/groups')
    if (r.ok) setGroups(r.groups || [])
  }, [])

  const loadDetail = useCallback(async (gid) => {
    const r = await api.get(`/api/groups/${gid}`)
    if (r.ok) { setActive(r.group); return r.group }
    return null
  }, [])

  const loadMessages = useCallback(async (gid) => {
    const r = await api.get(`/api/groups/${gid}/messages`)
    if (r.ok) setMessages(r.messages || [])
  }, [])

  useEffect(() => {
    (async () => {
      await loadGroups()
      setLoading(false)
    })()
  }, [loadGroups])

  const openGroup = async (g) => {
    const detail = await loadDetail(g.id)
    if (detail) { setActive(detail); await loadMessages(detail.id) }
  }

  useEffect(() => {
    if (!active) return
    const timer = setInterval(() => loadMessages(active.id), 3000)
    return () => clearInterval(timer)
  }, [active, loadMessages])

  useEffect(() => { msgEndRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages, active])

  const createGroup = async () => {
    const r = await api.post('/api/groups', { name: newName.trim() })
    if (!r.ok) { alert(r.error || t('groups.createFailed')); return }
    setShowCreate(false); setNewName('')
    await loadGroups()
    await openGroup(r.group)
  }

  const sendMsg = async () => {
    const content = draft.trim()
    if (!content || !active) return
    const r = await api.post(`/api/groups/${active.id}/messages`, { content })
    if (r.ok) { setDraft(''); await loadMessages(active.id) }
    else alert(r.error || t('groups.actionFailed'))
  }

  const searchUsers = async (q) => {
    const r = await api.get(`/api/friends/users?q=${encodeURIComponent(q)}`)
    setSearchRes(r.users || [])
  }

  const addMember = async (username) => {
    const r = await api.post(`/api/groups/${active.id}/members`, { username })
    if (r.ok) { setShowAdd(false); setSearchQ(''); setSearchRes([]); await loadDetail(active.id) }
    else alert(r.error || t('groups.actionFailed'))
  }

  const renameGroup = async () => {
    const r = await api.put(`/api/groups/${active.id}`, { name: renName.trim() })
    if (r.ok) { setShowRename(false); await loadDetail(active.id); await loadGroups() }
    else alert(r.error || t('groups.actionFailed'))
  }

  const removeMember = async (username) => {
    const r = await api.delete(`/api/groups/${active.id}/members/${username}`)
    if (r.ok) { await loadDetail(active.id); await loadGroups() }
    else alert(r.error || t('groups.actionFailed'))
  }

  const deleteGroup = async () => {
    if (!confirm(t('groups.disbandConfirm', { name: active.name }))) return
    const r = await api.delete(`/api/groups/${active.id}`)
    if (r.ok) { setActive(null); setMessages([]); await loadGroups() }
    else alert(r.error || t('groups.actionFailed'))
  }

  const isOwner = active && me.current && active.owner === me.current

  return (
    <div className="groups-page">
      {/* ── Left: group list ── */}
      <div className="groups-list">
        <div className="groups-list-header">
          <h2>{t('groups.title')}</h2>
          <button className="btn btn-primary btn-sm" onClick={() => setShowCreate(true)}>
            <i className="fas fa-plus" /> {t('groups.new')}
          </button>
        </div>
        {loading ? <div className="groups-empty">{t('groups.loading')}</div> : groups.length === 0 ? (
          <div className="groups-empty">{t('groups.empty')}</div>
        ) : (
          groups.map(g => (
            <div key={g.id}
              className={`group-item${active?.id === g.id ? ' active' : ''}`}
              onClick={() => openGroup(g)}>
              <Avatar display={g.name} size={38} />
              <div className="group-item-info">
                <div className="group-item-name">{g.name}</div>
                <div className="group-item-meta">{t('groups.memberCount', { count: g.member_count, n: fmt.number(g.member_count) })}</div>
              </div>
            </div>
          ))
        )}
      </div>

      {/* ── Right: chat ── */}
      <div className="groups-chat">
        {!active ? (
          <div className="groups-empty groups-chat-empty">{t('groups.pickEmpty')}</div>
        ) : (
          <>
            <div className="groups-chat-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Avatar display={active.name} size={36} />
                <div>
                  <div className="groups-chat-title">{active.name}</div>
                  <div className="groups-chat-meta">
                    {t('groups.ownerLine', {
                      owner: active.owner,
                      people: t('groups.peopleCount', { count: active.member_count, n: fmt.number(active.member_count) }),
                    })}
                  </div>
                </div>
              </div>
              <div className="groups-chat-actions d-flex gap-2">
                <button className="btn btn-sm btn-outline-secondary" onClick={() => setShowAdd(true)}>
                  <i className="fas fa-user-plus" /> {t('groups.addMembers')}
                </button>
                {isOwner && (
                  <>
                    <button className="btn btn-sm btn-outline-secondary" onClick={() => { setRenName(active.name); setShowRename(true) }}>
                      <i className="fas fa-pen" /> {t('groups.rename')}
                    </button>
                    <button className="btn btn-sm btn-outline-danger" onClick={deleteGroup} title={t('groups.disband')} aria-label={t('groups.disband')}>
                      <i className="fas fa-trash" />
                    </button>
                  </>
                )}
                {!isOwner && (
                  <button className="btn btn-sm btn-outline-danger" onClick={() => removeMember(me.current)}>
                    <i className="fas fa-sign-out-alt" /> {t('groups.leave')}
                  </button>
                )}
              </div>
            </div>

            <div className="groups-chat-members">
              {active.members?.map(m => (
                <span key={m.username} className="group-member-chip">
                  <Avatar display={m.display_name || m.username} avatar={m.avatar_url} size={20} />
                  {m.username}{m.role === 'owner' ? ' 👑' : ''}
                  {isOwner && m.role !== 'owner' && (
                    <button className="group-kick" title={t('groups.kick')} aria-label={t('groups.kick')}
                            onClick={() => removeMember(m.username)}>×</button>
                  )}
                </span>
              ))}
            </div>

            <div className="groups-msgs">
              {messages.length === 0 ? (
                <div className="groups-empty">{t('groups.noMessages')}</div>
              ) : messages.map((m, i) => {
                const prev = messages[i - 1]
                const isMe = me.current && m.sender === me.current
                const showDate = !prev || dateLabel(prev.created_at, t, fmt) !== dateLabel(m.created_at, t, fmt)
                const showHeader = !prev || prev.sender !== m.sender
                return (
                  <div key={m.id}>
                    {showDate && <div className="group-date-divider">{dateLabel(m.created_at, t, fmt)}</div>}
                    <div className={`group-msg${isMe ? ' mine' : ''}`}>
                      {!isMe && showHeader && (
                        <div className="group-msg-avatar"><Avatar display={m.sender_display || m.sender} avatar={m.sender_avatar} size={34} /></div>
                      )}
                      <div className="group-msg-body">
                        {!isMe && showHeader && <div className="group-msg-sender">{m.sender_display || m.sender}</div>}
                        <div className="group-msg-bubble">{m.content}</div>
                      </div>
                      {isMe && <div className="group-msg-time me-time">{fmt.time(m.created_at)}</div>}
                      {!isMe && <div className="group-msg-time"><button className="btn-link-time" onClick={() => setDraft(`@${m.sender} `)}>{t('groups.reply')}</button></div>}
                    </div>
                  </div>
                )
              })}
              <div ref={msgEndRef} />
            </div>

            <div className="groups-input">
              <input
                value={draft}
                onChange={e => setDraft(e.target.value)}
                onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !isImeEnter(e)) { e.preventDefault(); sendMsg() } }}
                placeholder={t('groups.placeholder')} maxLength={1000} aria-label={t('groups.inputAria')} />
              <button className="btn btn-primary" onClick={sendMsg} aria-label={t('groups.sendAria')}>
                <i className="fas fa-paper-plane" aria-hidden="true" />
              </button>
            </div>
          </>
        )}
      </div>

      {/* ── Create modal ── */}
      {showCreate && (
        <div className="groups-modal-backdrop" onClick={() => setShowCreate(false)}>
          <div className="groups-modal" onClick={e => e.stopPropagation()}>
            <h3>{t('groups.createTitle')}</h3>
            <input autoFocus value={newName} maxLength={50} onChange={e => setNewName(e.target.value)}
              placeholder={t('groups.namePlaceholder')} className="form-control mb-2" />
            <div className="d-flex justify-content-end gap-2">
              <button className="btn btn-secondary" onClick={() => setShowCreate(false)}>{t('groups.cancel')}</button>
              <button className="btn btn-primary" disabled={!newName.trim()} onClick={createGroup}>{t('groups.create')}</button>
            </div>
          </div>
        </div>
      )}

      {/* ── Add member modal ── */}
      {showAdd && (
        <div className="groups-modal-backdrop" onClick={() => setShowAdd(false)}>
          <div className="groups-modal" onClick={e => e.stopPropagation()}>
            <h3>{t('groups.addTitle')}</h3>
            <input autoFocus value={searchQ} onChange={e => { setSearchQ(e.target.value); if (e.target.value.trim().length >= 2) searchUsers(e.target.value.trim()) }}
              placeholder={t('groups.searchPlaceholder')} className="form-control mb-2" />
            <div className="groups-search-res">
              {searchQ.trim().length < 2 ? <div className="groups-empty">{t('groups.typeToSearch')}</div> :
                searchRes.length === 0 ? <div className="groups-empty">{t('groups.noMatches')}</div> :
                searchRes.map(u => (
                  <div key={u.username} className="group-search-item">
                    <Avatar display={u.display_name} avatar={u.avatar_url} size={32} />
                    <div className="group-search-info">
                      <div>{u.display_name}</div>
                      <div className="group-search-username">@{u.username}</div>
                    </div>
                    <button className="btn btn-sm btn-primary" onClick={() => addMember(u.username)}>{t('groups.addBtn')}</button>
                  </div>
                ))}
            </div>
          </div>
        </div>
      )}

      {/* ── Rename modal ── */}
      {showRename && (
        <div className="groups-modal-backdrop" onClick={() => setShowRename(false)}>
          <div className="groups-modal" onClick={e => e.stopPropagation()}>
            <h3>{t('groups.renameTitle')}</h3>
            <input autoFocus value={renName} maxLength={50} onChange={e => setRenName(e.target.value)}
              className="form-control mb-2" />
            <div className="d-flex justify-content-end gap-2">
              <button className="btn btn-secondary" onClick={() => setShowRename(false)}>{t('groups.cancel')}</button>
              <button className="btn btn-primary" disabled={!renName.trim()} onClick={renameGroup}>{t('groups.save')}</button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
