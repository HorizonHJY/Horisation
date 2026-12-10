import React, { useState, useEffect, useMemo } from 'react'
import { useAuth } from '../App'
import { api } from '../api'
import { useI18n, usePageTitle } from '../i18n'
import HandLoader from '../components/HandLoader'

const TYPES     = ['general', 'todo', 'reminder', 'idea']
const PRIORITIES = ['low', 'normal', 'high']

const PRIORITY_COLOR = { high: 'high', normal: 'normal', low: 'low' }
const TYPE_ICON = { general: 'fa-circle', todo: 'fa-check-square', reminder: 'fa-bell', idea: 'fa-lightbulb' }

// Left rail: the calendar views the backend already answers natively (today /
// tomorrow / week / planned / inbox / completed), plus each user list.
const SMART_VIEWS = [
  { key: 'inbox',     icon: 'fa-inbox',       labelKey: 'memo.view.inbox' },
  { key: 'today',     icon: 'fa-sun',         labelKey: 'memo.view.today' },
  { key: 'tomorrow',  icon: 'fa-calendar-day',labelKey: 'memo.view.tomorrow' },
  { key: 'week',      icon: 'fa-calendar-week',labelKey: 'memo.view.week' },
  { key: 'planned',   icon: 'fa-calendar',    labelKey: 'memo.view.planned' },
  { key: 'completed', icon: 'fa-check-circle',labelKey: 'memo.view.completed' },
]

// Local calendar date as YYYY-MM-DD. toISOString() is UTC and after 18:00
// Chicago time it already names tomorrow, which mislabelled every due date.
const localISO = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`

// due_date is a date, not a datetime: the backend's today / tomorrow / week
// views compare the stored string against YYYY-MM-DD, so a value with a time
// part would sort after today and fall out of those views. The optional time
// of day lives in its own field (due_time, 'HH:MM') and is only appended to
// the label; `full` is the complete value for the title attribute.
function fmtDue(d, time, t) {
  if (!d) return null
  const day = String(d).slice(0, 10)
  const hm = time ? String(time).slice(0, 5) : ''
  const withTime = (text) => (hm ? `${text} ${hm}` : text)
  const full = withTime(day)
  const today = new Date()
  const todayISO = localISO(today)
  const tmr = new Date(today); tmr.setDate(tmr.getDate() + 1)
  if (day < todayISO) return { text: withTime(day.slice(5)), full, overdue: true }
  if (day === todayISO) return { text: withTime(t('memo.view.today')), full, overdue: false }
  if (day === localISO(tmr)) return { text: withTime(t('memo.view.tomorrow')), full, overdue: false }
  return { text: withTime(day.slice(5)), full, overdue: false }
}

const EMPTY_FORM = { content: '', type: 'todo', priority: 'normal', due_date: '', due_time: '' }

export default function Hormemo() {
  const { user } = useAuth()
  const { t } = useI18n()
  usePageTitle('nav.memo')
  const [memos, setMemos]     = useState([])
  const [stats, setStats]     = useState(null)
  const [lists, setLists]     = useState([])
  // view: one of SMART_VIEWS keys, or null when a project/list is selected
  const [view, setView]       = useState('inbox')
  const [listId, setListId]   = useState(null)   // null = not filtering by list
  const [loading, setLoading] = useState(true)
  const [editing, setEditing] = useState(null)
  const [form, setForm]       = useState(EMPTY_FORM)
  const [adding, setAdding]   = useState(false)
  const [toast, setToast]     = useState(null)

  const showToast = (msg, type = 'success') => {
    setToast({ msg, type }); setTimeout(() => setToast(null), 2500)
  }

  const loadMemos = async () => {
    setLoading(true)
    const params = new URLSearchParams()
    if (listId !== null) params.set('list_id', listId)
    else if (view) params.set('view', view)
    const d = await api.get('/api/memos/?' + params.toString())
    if (d.ok) setMemos(d.memos || [])
    setLoading(false)
  }
  const loadStats = async () => { const d = await api.get('/api/memos/statistics'); if (d.ok) setStats(d.statistics) }
  const loadLists = async () => { const d = await api.get('/api/memos/lists'); if (d.ok) setLists(d.lists || []) }

  useEffect(() => { loadMemos(); loadStats(); loadLists() }, [view, listId])

  const createMemo = async () => {
    if (!form.content.trim()) { showToast(t('memo.contentRequired'), 'danger'); return }
    setAdding(true)
    const payload = { content: form.content.trim(), type: form.type, priority: form.priority }
    if (form.due_date) payload.due_date = form.due_date
    if (form.due_time) payload.due_time = form.due_time
    if (listId !== null) payload.list_id = listId
    const d = await api.post('/api/memos/', payload)
    if (d.ok) { setForm(EMPTY_FORM); showToast(t('memo.added')); loadMemos(); loadStats() }
    else showToast(d.error, 'danger')
    setAdding(false)
  }
  const toggleComplete = async (m) => {
    if (m.status === 'completed') { await api.put('/api/memos/'+m.id, { status: 'active' }) }
    else await api.post('/api/memos/'+m.id+'/complete', {})
    loadMemos(); loadStats()
  }
  const deleteMemo = async (id) => { await api.delete('/api/memos/'+id); showToast(t('memo.deleted')); loadMemos(); loadStats() }
  const saveEdit = async () => {
    if (!editing) return
    await api.put('/api/memos/'+editing.id, {
      content: editing.content, priority: editing.priority,
      due_date: editing.due_date || null, due_time: editing.due_time || null,
    })
    showToast(t('memo.updated')); setEditing(null); loadMemos()
  }

  const selectView = (v) => { setView(v); setListId(null) }
  const selectList = (id) => { setListId(id); setView(null) }

  const [newList, setNewList]           = useState('')
  const [creatingList, setCreatingList] = useState(false)
  const createList = async () => {
    const name = newList.trim()
    if (!name) return
    setCreatingList(true)
    const d = await api.post('/api/memos/lists', { name })
    setCreatingList(false)
    if (d.ok) {
      setNewList('')
      setLists(ls => [...ls, d.list])
      selectList(d.list.id)
    } else {
      showToast(d.error || t('memo.createListFailed'), 'danger')
    }
  }
  const renameList = async (l) => {
    const name = (window.prompt(t('memo.renameList'), l.name) || '').trim()
    if (!name || name === l.name) return
    const d = await api.put('/api/memos/lists/' + l.id, { name })
    if (d.ok) setLists(ls => ls.map(x => x.id === l.id ? { ...x, name } : x))
    else showToast(d.error || t('memo.renameFailed'), 'danger')
  }
  const removeList = async (l) => {
    if (!window.confirm(t('memo.deleteListConfirm', { name: l.name }))) return
    const d = await api.delete('/api/memos/lists/' + l.id)
    if (d.ok) {
      setLists(ls => ls.filter(x => x.id !== l.id))
      if (listId === l.id) selectView('inbox')
      loadMemos()
    } else {
      showToast(d.error || t('memo.deleteFailed'), 'danger')
    }
  }

  const heading = useMemo(() => {
    if (listId !== null) { const l = lists.find(x => x.id === listId); return l?.name || t('memo.list') }
    const v = SMART_VIEWS.find(x => x.key === view); return v ? t(v.labelKey) : t('memo.memos')
  }, [view, listId, lists, t])

  const activeCount = stats?.status_stats?.active ?? 0
  const doneCount   = stats?.status_stats?.completed ?? 0

  return (
    <>
      {toast && <div className={`alert alert-${toast.type} app-toast`} role="alert" aria-live="assertive">{toast.msg}</div>}

      <div className="hm-shell">
        {/* ── Left rail ─────────────────────────────────────────── */}
        <aside className="hm-rail" aria-label={t('memo.views')}>
          <div className="hm-rail__brand">
            <span className="hm-rail__title">{t('nav.memo')}</span>
            <button className="hm-rail__refresh" onClick={() => { loadMemos(); loadStats(); loadLists() }} aria-label={t('memo.refresh')}>
              <i className="fas fa-sync-alt" />
            </button>
          </div>

          <nav className="hm-nav">
            <div className="hm-nav__group">
              {SMART_VIEWS.map(v => (
                <button key={v.key}
                  className={`hm-nav__item ${view === v.key && listId === null ? 'is-active' : ''}`}
                  onClick={() => selectView(v.key)}>
                  <i className={`fas ${v.icon}`} aria-hidden="true" />
                  <span>{t(v.labelKey)}</span>
                </button>
              ))}
            </div>

            <div className="hm-nav__group">
              <div className="hm-nav__group-label">{t('memo.projects')}</div>
              {lists.map(l => (
                <div key={l.id} className="hm-nav__row">
                  <button
                    className={`hm-nav__item hm-nav__item--project ${listId === l.id ? 'is-active' : ''}`}
                    onClick={() => selectList(l.id)}>
                    <span className="hm-nav__dot" style={{ background: l.color || 'var(--accent)' }} />
                    <span>{l.name}</span>
                  </button>
                  <div className="hm-nav__row-acts">
                    <button className="hm-nav__row-act" title={t('memo.rename')} aria-label={t('memo.renameAria', { name: l.name })}
                            onClick={() => renameList(l)}><i className="fas fa-pen" /></button>
                    <button className="hm-nav__row-act" title={t('common.delete')} aria-label={t('memo.deleteAria', { name: l.name })}
                            onClick={() => removeList(l)}><i className="fas fa-trash" /></button>
                  </div>
                </div>
              ))}
              <form className="hm-nav__new" onSubmit={e => { e.preventDefault(); createList() }}>
                <input
                  className="hm-nav__new-input"
                  value={newList}
                  onChange={e => setNewList(e.target.value)}
                  placeholder={t('memo.newProject')}
                  aria-label={t('memo.newProjectAria')} />
                <button type="submit" className="hm-nav__new-btn"
                        disabled={creatingList || !newList.trim()}
                        aria-label={t('memo.createProject')}>
                  <i className="fas fa-plus" />
                </button>
              </form>
            </div>
          </nav>
        </aside>

        {/* ── Main pane ────────────────────────────────────────── */}
        <section className="hm-main">
          {/* Header + summary */}
          <header className="hm-head">
            <h1 className="hm-head__title">{heading}</h1>
            <div className="hm-summary">
              <span className="hm-summary__item"><strong>{activeCount}</strong> {t('memo.active')}</span>
              <span className="hm-summary__item"><strong>{doneCount}</strong> {t('memo.done')}</span>
            </div>
          </header>

          {/* Add row */}
          <div className="hm-add">
            <button className="hm-add__circle" onClick={createMemo} disabled={adding} aria-label={t('memo.addMemo')}>
              <i className="fas fa-plus" />
            </button>
            <input
              className="hm-add__input"
              value={form.content}
              onChange={e => setForm(f => ({ ...f, content: e.target.value }))}
              onKeyDown={e => { if (e.key === 'Enter') createMemo() }}
              placeholder={t('memo.addTask')}
            />
            <div className="hm-add__meta">
              <select className="hm-add__sel" value={form.type} onChange={e => setForm(f => ({ ...f, type: e.target.value }))} aria-label={t('memo.typeLabel')}>
                {TYPES.map(ty => <option key={ty} value={ty}>{t(`memo.types.${ty}`)}</option>)}
              </select>
              <select className="hm-add__sel" value={form.priority} onChange={e => setForm(f => ({ ...f, priority: e.target.value }))} aria-label={t('memo.priorityLabel')}>
                {PRIORITIES.map(p => <option key={p} value={p}>{t(`memo.priorities.${p}`)}</option>)}
              </select>
              <input
                type="date"
                className="hm-add__sel hm-add__due"
                value={form.due_date}
                onChange={e => setForm(f => ({ ...f, due_date: e.target.value }))}
                aria-label={t('memo.due')}
                title={t('memo.due')}
              />
              <input
                type="time"
                className="hm-add__sel hm-add__time"
                value={form.due_time}
                onChange={e => setForm(f => ({ ...f, due_time: e.target.value }))}
                aria-label={t('memo.dueTime')}
                title={t('memo.dueTime')}
              />
            </div>
          </div>

          {/* List */}
          {loading ? (
            <div className="text-center p-5"><HandLoader /></div>
          ) : memos.length === 0 ? (
            <div className="hm-empty">
              <i className="fas fa-inbox" />
              <div>{t('memo.empty')}</div>
            </div>
          ) : (
            <ul className="hm-list">
              {memos.map(m => {
                const due = fmtDue(m.due_date, m.due_time, t)
                const done = m.status === 'completed'
                return (
                  <li key={m.id} className={`hm-task ${done ? 'is-done' : ''}`}>
                    <button
                      className={`hm-task__check ${done ? 'is-done' : ''}`}
                      onClick={() => toggleComplete(m)}
                      aria-label={done ? t('memo.markActive') : t('memo.complete')}>
                      <i className="fas fa-check" />
                    </button>

                    {editing?.id === m.id ? (
                      <div className="hm-task__edit">
                        <input className="form-control form-control-sm hm-task__edit-text" value={editing.content} onChange={e => setEditing(ed => ({ ...ed, content: e.target.value }))} />
                        <div className="hm-task__edit-meta">
                          <select className="form-select form-select-sm" value={editing.priority} onChange={e => setEditing(ed => ({ ...ed, priority: e.target.value }))} aria-label={t('memo.priorityLabel')}>
                            {PRIORITIES.map(p => <option key={p} value={p}>{t(`memo.priorities.${p}`)}</option>)}
                          </select>
                          <input
                            type="date"
                            className="form-control form-control-sm hm-task__edit-due"
                            value={editing.due_date ? String(editing.due_date).slice(0, 10) : ''}
                            onChange={e => setEditing(ed => ({ ...ed, due_date: e.target.value }))}
                            aria-label={t('memo.due')}
                            title={t('memo.due')}
                          />
                          <input
                            type="time"
                            className="form-control form-control-sm hm-task__edit-time"
                            value={editing.due_time || ''}
                            onChange={e => setEditing(ed => ({ ...ed, due_time: e.target.value }))}
                            aria-label={t('memo.dueTime')}
                            title={t('memo.dueTime')}
                          />
                          <button className="btn btn-success btn-sm" onClick={saveEdit}>{t('common.save')}</button>
                          <button className="btn btn-outline-secondary btn-sm" onClick={() => setEditing(null)}>{t('common.cancel')}</button>
                        </div>
                      </div>
                    ) : (
                      <>
                        <span className="hm-task__content">{m.content}</span>
                        <div className="hm-task__meta">
                          <span className={`hm-task__type hm-task__type--${m.type}`}>{TYPES.includes(m.type) ? t(`memo.types.${m.type}`) : m.type}</span>
                          {due && (
                            <span className={`hm-task__due ${due.overdue ? 'is-overdue' : ''}`} title={due.full}>
                              <i className="fas fa-calendar-alt" aria-hidden="true" /> {due.text}
                            </span>
                          )}
                        </div>
                        <div className="hm-task__actions">
                          <button className="hm-task__act" onClick={() => setEditing({ ...m })} aria-label={t('common.edit')}>
                            <i className="fas fa-edit" />
                          </button>
                          <button className="hm-task__act" onClick={() => deleteMemo(m.id)} aria-label={t('common.delete')}>
                            <i className="fas fa-trash" />
                          </button>
                        </div>
                      </>
                    )}
                  </li>
                )
              })}
            </ul>
          )}
        </section>
      </div>
    </>
  )
}
