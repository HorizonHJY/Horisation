import React, { useEffect, useRef, useState } from 'react'
import { flushSync } from 'react-dom'
import { Link, Navigate, useNavigate, useParams } from 'react-router-dom'
import { Check, ChevronDown, Flag, Pencil, Plus, Repeat } from 'lucide-react'
import { api } from '../api'
import { errText, useI18n, usePageTitle } from '../i18n'
import BirthdayPane from '../components/BirthdayPane'
import LoadState, { useLoad } from '../components/LoadState'
import MemoSheet, { PROJECT_COLORS } from '../components/MemoSheet'
import { ConfirmDialog } from '../components/Modal'
import { Chips, Toast, useToast } from '../components/ModuleShell'
import PageShell, { PageHead } from '../components/PageShell'
import { useMedia } from '../hooks/useMedia'
import { TYPES, addDays, dateLabel, groupByDue, localISO, tagFields, tagsOf, viewRows } from '../lib/memoGroups'
import { readRepeat, repeatPayload, repeatSummary } from '../lib/memoRepeat'

const VIEWS = ['today', 'tomorrow', 'week', 'all', 'shopping', 'birthdays']   // anything else in the address is a project's id
const prioOf = (m) => (['high', 'low'].includes(m.priority) ? m.priority : 'normal')
const pathOf = (view) => `/hormemo/${encodeURIComponent(view)}`

const Dot = ({ color }) => <span className="hm-dot" style={{ background: color }} aria-hidden="true" />

/** The outside: what is due, the two lists apart from it, and the projects. */
function Home({ current, count, birthdays, projects, onNewProject }) {
  const { t, fmt } = useI18n()
  const today = localISO()
  const to = (view) => ({ to: pathOf(view), 'aria-current': current === view ? 'page' : undefined })
  return (
    <div className="hm-home">
      <section className="hm-card">
        <Link className="hm-today" {...to('today')}>
          <img src="/memo/bay.webp" alt="" />
          <b>{t('memo.view.today')}</b>
          <small>{fmt.weekdayDate(today)}</small>
          <span className="hm-num">{count('today')}</span>
        </Link>
        <div className="hm-three">
          {['tomorrow', 'week', 'all'].map(v => (
            <Link key={v} {...to(v)}><span className="hm-num">{count(v)}</span><span>{t(`memo.view.${v}`)}</span></Link>
          ))}
        </div>
      </section>
      <section className="hm-pair">
        {[['birthdays', 'night', birthdays], ['shopping', 'stall', count('shopping')]].map(([v, img, n]) => (
          <Link key={v} className="hm-card" {...to(v)}>
            <img src={`/memo/${img}.webp`} alt="" />
            <span><b>{t(`memo.view.${v}`)}</b><span className="hm-count">{n}</span></span>
          </Link>
        ))}
      </section>
      <section>
        <div className="hm-sub">
          <h2>{t('memo.projects')}</h2>
          <button type="button" aria-label={t('memo.newProject')} onClick={onNewProject}><Plus aria-hidden="true" /></button>
        </div>
        {projects.length > 0 && (
          <div className="hm-card">
            {projects.map(p => (
              <Link key={p.id} className="hm-proj" {...to(p.id)}><Dot color={p.color} /><span>{p.name}</span><span className="hm-count">{count(p.id)}</span></Link>
            ))}
          </div>
        )}
      </section>
    </div>
  )
}

function Row({ memo, view, projects, dated, flipped, onToggle, onEdit }) {
  const { t, fmt } = useI18n()
  const today = localISO()
  const done = (memo.status === 'completed') !== flipped
  const late = !done && memo.due_date && memo.due_date < today
  const when = [memo.due_date && (dated || late) && dateLabel(t, fmt, memo.due_date, today), memo.due_time].filter(Boolean).join(' ')
  const repeats = readRepeat(memo).repeat_kind !== 'none'
  const project = memo.list_id !== view && projects.find(p => p.id === memo.list_id)
  const tags = tagsOf(t, memo)
  const prio = done ? 'normal' : prioOf(memo)
  return (
    <li className={`hm-row is-${prio}${done ? ' is-done' : ''}`} data-id={memo.id}>
      <button type="button" className="hm-check" role="checkbox" aria-checked={done} aria-label={t('memo.complete', { name: memo.content })} onClick={onToggle}>
        <Check aria-hidden="true" />
      </button>
      <button type="button" className="hm-text" onClick={onEdit}>
        <span>{memo.content}</span>
        {(when || repeats || tags.length > 0 || project) && (
          <span className="hm-meta">
            {when && <span className={late ? 'is-late' : ''}>{when}</span>}
            {repeats && <span><Repeat aria-hidden="true" />{repeatSummary(t, fmt, memo)}</span>}
            {tags.map(x => <span key={x} className="hm-tag">{x}</span>)}
            {project && <span><Dot color={project.color} />{project.name}</span>}
          </span>
        )}
      </button>
      {prio !== 'normal' && <Flag role="img" aria-label={`${t('memo.priority')} ${t(`memo.priorities.${prio}`)}`} />}
    </li>
  )
}

/** One view opened: its open memos by date, the finished ones folded below. */
function MemoList({ view, memos, ...row }) {
  const { t } = useI18n()
  const [picked, setPicked] = useState('')
  const [showDone, setShowDone] = useState(false)
  const { open, done } = viewRows(view, memos, localISO())
  const tags = view === 'all' ? [...new Set(open.flatMap(m => tagsOf(t, m)))] : []
  const tag = tags.includes(picked) ? picked : ''
  const tagged = (rows) => (tag ? rows.filter(m => tagsOf(t, m).includes(tag)) : rows)
  const groups = groupByDue(tagged(open))
  const finished = tagged(done)
  const plain = groups.length === 1 && groups[0].key !== 'overdue'
  const rows = (items, dated) => (
    <ul className="hm-card hm-rows">
      {items.map(m => (
        <Row key={m.id} memo={m} view={view} projects={row.projects} dated={dated} flipped={row.flipped.includes(m.id)}
             onToggle={() => row.onToggle(m)} onEdit={() => row.onEdit(m)} />
      ))}
    </ul>
  )
  return (
    <>
      {tags.length > 0 && (
        <Chips className="hm-tags" label={t('memo.tags')} value={tag} onChange={setPicked}
               options={[{ key: '', label: t('memo.allTags') }, ...tags.map(x => ({ key: x, label: x }))]} />
      )}
      {!open.length && <p className="hm-empty">{t(`memo.empty.${VIEWS.includes(view) ? view : 'project'}`)}</p>}
      {groups.map(g => (
        <section key={g.key} className="hm-section">
          {!plain && <h2 className={`hm-group${g.key === 'overdue' ? ' is-late' : ''}`}>{t(`memo.group.${g.key}`)} <span className="hm-count">{g.items.length}</span></h2>}
          {rows(g.items, ['week', 'later'].includes(g.key))}
        </section>
      ))}
      {finished.length > 0 && (
        <section className="hm-section">
          <button type="button" className="hm-fold" aria-expanded={showDone} onClick={() => setShowDone(s => !s)}>
            {t('memo.done', { n: finished.length })}<ChevronDown aria-hidden="true" />
          </button>
          {showDone && rows(finished, true)}
        </section>
      )}
    </>
  )
}

export default function Hormemo() {
  const { t, fmt } = useI18n()
  usePageTitle('nav.memo')
  const navigate = useNavigate()
  const wide = useMedia('(min-width: 992px)')          // the outside and the open list side by side
  const { view: opened } = useParams()
  const view = opened || (wide ? 'today' : '')
  const [toast, showToast] = useToast()
  const memoList = useLoad(d => d.memos || [], showToast)
  const projectList = useLoad(d => d.lists || [], showToast)
  const [birthdays, setBirthdays] = useState(null)     // how many
  const [flipped, setFlipped] = useState([])           // ids ticked or unticked, the server not heard yet
  const [sheet, setSheet] = useState(null)
  const [deleting, setDeleting] = useState(null)       // the form of what is about to be deleted
  const [busy, setBusy] = useState(false)
  const draft = useRef({})                             // by type: typed for a new memo, not saved, there again next time
  const loadMemos = memoList.load
  const loadProjects = projectList.load

  useEffect(() => {
    const load = () => {
      if (document.hidden) return
      loadMemos('/api/memos/?limit=5000')
      loadProjects('/api/memos/lists')
      api.get('/api/birthdays').then(d => { if (d.ok) setBirthdays(d.birthdays.length) })
    }
    load()
    document.addEventListener('visibilitychange', load)   // an app left open overnight comes back to a new today
    return () => document.removeEventListener('visibilitychange', load)
  }, [loadMemos, loadProjects])

  const memos = memoList.data
  const projects = projectList.data
  const project = projects?.find(p => p.id === view)
  if (view && projects && !project && !VIEWS.includes(view)) return <Navigate to="/hormemo" replace />

  // iOS opens the keyboard only for a field focused inside the tap itself.
  const openSheet = (value) => flushSync(() => setSheet(value))
  const type = view === 'shopping' ? 'grocery' : 'general'
  const add = () => openSheet({
    content: draft.current[type] || '', type, priority: 'normal', tags: [],
    due_date: view === 'today' ? localISO() : view === 'tomorrow' ? addDays(localISO(), 1) : '', due_time: '',
    list_id: project?.id || '', ...readRepeat(),
  })
  const edit = (m) => openSheet({
    id: m.id, done: m.status === 'completed', content: m.content, type: TYPES.includes(m.type) ? m.type : 'general', priority: prioOf(m), tags: tagsOf(t, m),
    due_date: (m.due_date || '').slice(0, 10), due_time: m.due_time || '', list_id: m.list_id || '', ...readRepeat(m),
  })
  const newProject = () => openSheet({ project: true, content: '', color: PROJECT_COLORS[3] })
  const editProject = () => openSheet({ project: true, id: project.id, content: project.name, color: project.color })

  const save = async (form) => {
    const [url, body] = form.project
      ? ['/api/memos/lists', { name: form.content, color: form.color }]
      : ['/api/memos/', {
          content: form.content, priority: form.priority, ...tagFields(t, form, form.tags),
          due_date: form.due_date || null, due_time: form.due_time || null, list_id: form.list_id || null, ...repeatPayload(form),
        }]
    const d = form.id ? await api.put(`${url.replace(/\/$/, '')}/${form.id}`, body) : await api.post(url, body)
    if (!d.ok) { showToast(errText(d, t), 'danger'); return false }
    setSheet(null)
    if (!form.id && !form.project) draft.current[form.type] = ''
    if (form.project) projectList.reload()
    else { memoList.reload(); showToast(t(form.id ? 'memo.updated' : 'memo.added')) }
  }

  const remove = async () => {
    setBusy(true)
    const d = await api.delete(`/api/memos/${deleting.project ? 'lists/' : ''}${deleting.id}`)
    setBusy(false)
    setDeleting(null)
    if (!d.ok) { showToast(errText(d, t, 'memo.deleteFailed'), 'danger'); return }
    if (deleting.project) { navigate('/hormemo', { replace: true }); projectList.reload() }
    memoList.reload()
    showToast(t(deleting.project ? 'memo.projectDeleted' : 'memo.deleted'))
  }

  const toggle = async (m) => {
    if (flipped.includes(m.id)) return
    setFlipped(ids => [...ids, m.id])
    const [d] = await Promise.all([
      m.status === 'completed' ? api.put(`/api/memos/${m.id}`, { status: 'active' }) : api.post(`/api/memos/${m.id}/complete`),
      new Promise(done => setTimeout(done, 400)),   // the tick is seen before the row leaves
    ])
    if (!d.ok) showToast(errText(d, t), 'danger')
    else {
      if (d.next_memo?.due_date) showToast(t('memo.completedNext', { date: fmt.monthDay(d.next_memo.due_date) }))
      const done = m.status !== 'completed'   // kept here too: a second tick's reload may overtake this one
      memoList.setData(rows => rows.map(x => (x.id === m.id ? { ...x, status: done ? 'completed' : 'active', completed_at: done ? new Date().toISOString() : null } : x)))
      memoList.reload()
    }
    setFlipped(ids => ids.filter(id => id !== m.id))
  }

  const addButton = <button type="button" className="hm-add" aria-label={t('memo.add')} onClick={add}><Plus aria-hidden="true" /></button>
  const waiting = !memos ? memoList : !projects ? projectList : null
  const as = wide ? 'h2' : 'h1'
  const repeating = deleting && !deleting.project && !deleting.done && deleting.repeat_kind !== 'none'

  return (
    <PageShell className="hm-page">
      <Toast toast={toast} />
      {(wide || !view) && <PageHead title={t('nav.memo')} actions={!wide && !waiting && addButton} />}
      {view && !wide && <Link to="/hormemo" className="btn btn-secondary mb-3 back-on-desktop">{t('shell.backTo', { page: t('nav.memo') })}</Link>}
      {waiting ? <LoadState of={waiting} /> : (
        <div className={wide ? 'hm-split' : undefined}>
          {(wide || !view) && (
            <Home current={view} count={v => viewRows(v, memos, localISO()).open.length} birthdays={birthdays} projects={projects} onNewProject={newProject} />
          )}
          {view && (
            <div className="hm-open" key={view}>
              {view === 'birthdays' ? <BirthdayPane as={as} onCount={setBirthdays} /> : (
                <>
                  <PageHead as={as} title={project ? project.name : t(`memo.view.${view}`)} actions={<>
                    {project && <button type="button" className="hm-edit" aria-label={t('memo.editProject')} onClick={editProject}><Pencil aria-hidden="true" /></button>}
                    {addButton}
                  </>} />
                  <MemoList view={view} memos={memos} projects={projects} flipped={flipped} onToggle={toggle} onEdit={edit} />
                </>
              )}
            </div>
          )}
        </div>
      )}
      {sheet && (
        <MemoSheet value={sheet} projects={projects} knownTags={[...new Set(memos.flatMap(m => tagsOf(t, m)))]} onSave={save}
                   onClose={form => { if (!form.id && !form.project) draft.current[form.type] = form.content; setSheet(null) }} onDelete={sheet.id && (() => { setSheet(null); setDeleting(sheet) })} />
      )}
      {deleting && (
        <ConfirmDialog title={t(deleting.project ? 'memo.deleteProject' : 'memo.delete')} itemName={deleting.content} busy={busy}
                       message={t(deleting.project ? 'memo.deleteProjectConfirm' : repeating ? 'memo.deleteRepeatConfirm' : 'memo.deleteConfirm')}
                       onConfirm={remove} onClose={() => setDeleting(null)} />
      )}
    </PageShell>
  )
}
