import React, { useEffect, useRef, useState } from 'react'
import { Calendar, ChevronLeft, ChevronRight, Clock, Flag, Plus, Repeat, Tag, Trash2 } from 'lucide-react'
import Modal from './Modal'
import RepeatModal from './RepeatModal'
import { useI18n } from '../i18n'
import { isImeEnter } from '../lib/enterSubmit'
import { addDays, applyRepeat, dateLabel, localISO, quickDates } from '../lib/memoGroups'
import { EMPTY_REPEAT, ISO_WEEKDAYS, REPEAT_CHOICES, isoWeekday, pickRepeat, repeatChoice, repeatSummary, syncRepeatWithDate } from '../lib/memoRepeat'

export const PROJECT_COLORS = ['#3a7ca5', '#b8693b', '#6f8f4e', '#8a5a83', '#c79a3b', '#4b6b8a']
const PRIORITIES = ['high', 'normal', 'low']

const Dot = ({ color }) => <span className="hm-dot" style={color && { background: color }} aria-hidden="true" />

/** `--kb`: how much of the screen's bottom the phone's keyboard covers. iOS
 *  lays the page out under it, so the bar has to be lifted by that much. */
function useKeyboardInset() {
  useEffect(() => {
    const vv = window.visualViewport
    if (!vv) return
    const { style } = document.documentElement
    const place = () => style.setProperty('--kb', `${Math.max(0, Math.round(window.innerHeight - vv.height * vv.scale - vv.offsetTop))}px`)
    place()
    vv.addEventListener('resize', place)
    vv.addEventListener('scroll', place)
    return () => {
      vv.removeEventListener('resize', place)
      vv.removeEventListener('scroll', place)
      style.removeProperty('--kb')
    }
  }, [])
}

/** Quick dates, a month, the time and the repeat. It takes the keyboard's place. */
function DatePanel({ form, setForm, onCustom }) {
  const { t, fmt } = useI18n()
  const today = localISO()
  const due = form.due_date
  const [month, setMonth] = useState((due || today).slice(0, 7))
  const [y, m] = month.split('-').map(Number)
  const first = `${month}-01`
  const choice = repeatChoice(form)
  useEffect(() => { if (due) setMonth(due.slice(0, 7)) }, [due])   // a rule can move the date too

  // Without a date there is no time and no repeat; a weekly rule follows the date.
  const setDue = (date) => {
    setForm(f => (date ? syncRepeatWithDate({ ...f, due_date: date }, date) : { ...f, due_date: '', due_time: '', ...EMPTY_REPEAT }))
  }
  const pick = (date) => setDue(date === due ? '' : date)
  const setTime = (time) => setForm(f => ({ ...f, due_time: time, due_date: f.due_date || (time && today) }))

  return (
    <div className="hm-date">
      <div className="hm-date__quick">
        {quickDates(today).map(([key, date]) => (
          <button key={key} type="button" className={`cat-chip${date === due ? ' is-on' : ''}`} aria-pressed={date === due} onClick={() => pick(date)}>{t(`memo.date.${key}`)}</button>
        ))}
      </div>
      <div className="hm-date__month">
        <button type="button" aria-label={t('memo.date.prevMonth')} onClick={() => setMonth(addDays(first, -1).slice(0, 7))}><ChevronLeft aria-hidden="true" /></button>
        <strong aria-live="polite">{fmt.monthYear(first)}</strong>
        <button type="button" aria-label={t('memo.date.nextMonth')} onClick={() => setMonth(addDays(first, 31).slice(0, 7))}><ChevronRight aria-hidden="true" /></button>
      </div>
      <div className="hm-cal">
        {ISO_WEEKDAYS.map(d => <span key={d} aria-hidden="true">{fmt.weekdayShort(d)}</span>)}
        {Array.from({ length: new Date(y, m, 0).getDate() }, (_, i) => {
          const date = addDays(first, i)
          return (
            <button key={date} type="button" style={i ? undefined : { gridColumnStart: isoWeekday(first) }}
                    className={`${date < today ? 'is-past' : date === today ? 'is-today' : ''}${date === due ? ' is-on' : ''}`}
                    aria-label={fmt.weekdayDate(date)} aria-pressed={date === due} onClick={() => pick(date)}>
              <span>{i + 1}</span>
            </button>
          )
        })}
      </div>
      <label className="hm-when">
        <Clock aria-hidden="true" />{t('memo.time')}
        <span className={`hm-when__value${form.due_time ? ' is-set' : ''}`} aria-hidden="true">{form.due_time || t('memo.noTime')}</span>
        {/* The phone's own time wheel: a finger lands on this field, which lies over the word. */}
        <input type="time" value={form.due_time} onChange={e => setTime(e.target.value)} />
      </label>
      <div className="hm-when">
        <Repeat aria-hidden="true" />{t('memo.repeat.title')}
        <div className="hm-when__rules" role="group" aria-label={t('memo.repeat.title')}>
          {REPEAT_CHOICES.map(c => (
            <button key={c.key} type="button" className={choice === c.key ? 'is-on' : ''} aria-pressed={choice === c.key}
                    onClick={() => choice !== c.key && setForm(f => applyRepeat(f, pickRepeat(c, due || today), today))}>{t(`memo.repeat.choice.${c.key}`)}</button>
          ))}
          <button type="button" className={choice === 'custom' ? 'is-on' : ''} aria-pressed={choice === 'custom'} onClick={onCustom}>
            {choice === 'custom' ? repeatSummary(t, fmt, form) : t('memo.repeat.choice.custom')}
          </button>
        </div>
      </div>
    </div>
  )
}

/**
 * The one bar for adding and editing, a memo or a project: the text on top,
 * its tools in a row right above the phone's keyboard. On a computer it is an
 * ordinary dialog.
 *
 * `value`    the form: { id?, content, type, priority, tags, due_date, due_time, list_id, repeat_* }
 *            or, for a project, { project: true, id?, content, color }
 * `onSave`   gets the form back, resolves to false when it was not saved
 * `onClose`  gets the form too, for the page to keep what was typed
 * `onDelete` shown as the trash button; leave it out for something new
 */
export default function MemoSheet({ value, projects = [], knownTags = [], onSave, onDelete, onClose }) {
  const { t, fmt } = useI18n()
  const [form, setForm] = useState(value)
  const [open, setOpen] = useState('')      // date | priority | tags | list
  const [newTag, setNewTag] = useState('')
  const [custom, setCustom] = useState(false)   // the repeat dialog, over this one
  const [busy, setBusy] = useState(false)
  const textRef = useRef(null)
  useKeyboardInset()
  useEffect(() => { const n = value.content.length; textRef.current.setSelectionRange(n, n) }, [])   // eslint-disable-line react-hooks/exhaustive-deps

  const set = (patch) => setForm(f => ({ ...f, ...patch }))
  const isProject = !!form.project
  const shopping = form.type === 'grocery'
  const project = projects.find(p => p.id === form.list_id)
  const tag = newTag.trim()
  const withNewTag = tag && !form.tags.includes(tag) ? [...form.tags, tag] : form.tags
  const addTag = () => { set({ tags: withNewTag }); setNewTag('') }
  const title = isProject ? t(form.id ? 'memo.editProject' : 'memo.newProject') : t(form.id ? 'memo.edit' : 'memo.add')

  const save = async () => {
    if (busy || !form.content.trim()) return
    setBusy(true)
    if (await onSave({ ...form, content: form.content.trim(), tags: withNewTag }) === false) setBusy(false)
  }
  const close = () => { if (!busy) onClose(form) }   // not while saving: a late answer would close the next one
  // The date panel stands where the keyboard was, so the field gives up the
  // focus; every other tool leaves the keyboard up.
  const toggle = (key) => (e) => {
    if (key === 'date' && open !== 'date') e.currentTarget.focus()
    else if (open === 'date') textRef.current.focus({ preventScroll: true })
    setOpen(open === key ? '' : key)
  }
  const tool = (key, label, isSet, children) => (
    <button type="button" className={`hm-tool${isSet ? ' is-set' : ''}${open === key ? ' is-open' : ''} hm-tool--${key}`}
            aria-label={label} aria-expanded={open === key} onClick={toggle(key)}>{children}</button>
  )
  const chip = (key, on, onClick, children, className = '') => (
    <button key={key} type="button" className={`cat-chip ${className}${on ? ' is-on' : ''}`} aria-pressed={on} onClick={onClick}>{children}</button>
  )

  return (
    <>
    <Modal onClose={close} title={title} scrollable={false} className="hm-sheet" backdropClassName="hm-veil">
      {({ titleId }) => (
        <form onSubmit={e => { e.preventDefault(); save() }}
              // The field keeps the focus, and with it the phone keeps its keyboard.
              onMouseDown={e => { if (!e.target.closest('textarea, input, label')) e.preventDefault() }}>
          <h2 className="visually-hidden" id={titleId}>{title}</h2>
          <div className="hm-sheet__text">
            <textarea ref={textRef} rows={2} value={form.content} enterKeyHint="done" aria-label={title}
                      maxLength={isProject ? 120 : undefined}
                      placeholder={t(isProject ? 'memo.projectName' : shopping ? 'memo.whatToBuy' : 'memo.whatToDo')}
                      onChange={e => set({ content: e.target.value })}
                      onFocus={() => { if (open === 'date') setOpen('') }}
                      onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !isImeEnter(e)) { e.preventDefault(); save() } }} />
            {onDelete && <button type="button" aria-label={t('common.delete')} disabled={busy} onClick={onDelete}><Trash2 aria-hidden="true" /></button>}
          </div>

          {isProject && (
            <div className="hm-sheet__opts">
              {PROJECT_COLORS.map((c, i) => (
                <button key={c} type="button" className={`hm-swatch${form.color === c ? ' is-on' : ''}`} style={{ '--c': c }}
                        aria-label={t('memo.color', { n: i + 1 })} aria-pressed={form.color === c} onClick={() => set({ color: c })} />
              ))}
            </div>
          )}
          {open === 'priority' && (
            <div className="hm-sheet__opts">
              {PRIORITIES.map(p => chip(p, form.priority === p, () => { set({ priority: p }); setOpen('') },
                <><Flag aria-hidden="true" />{t(`memo.priorities.${p}`)}</>, `is-${p}`))}
            </div>
          )}
          {open === 'tags' && (
            <div className="hm-sheet__opts">
              {[...new Set([...knownTags, ...form.tags])].map(x => {
                const on = form.tags.includes(x)
                return chip(x, on, () => set({ tags: on ? form.tags.filter(y => y !== x) : [...form.tags, x] }), x)
              })}
              <label className="cat-chip hm-newtag">
                <Plus aria-hidden="true" />
                <input value={newTag} maxLength={20} placeholder={t('memo.newTag')} aria-label={t('memo.newTag')} enterKeyHint="done"
                       onChange={e => setNewTag(e.target.value)}
                       onKeyDown={e => { if (e.key === 'Enter' && !isImeEnter(e)) { e.preventDefault(); addTag() } }} />
              </label>
            </div>
          )}
          {open === 'list' && (
            <div className="hm-sheet__opts">
              {[{ id: '', name: t('memo.noProject') }, ...projects].map(p => chip(p.id, (form.list_id || '') === p.id,
                () => { set({ list_id: p.id }); setOpen('') }, <><Dot color={p.color} />{p.name}</>))}
            </div>
          )}

          <div className="hm-sheet__bar">
            {!isProject && (
              <>
                {tool('date', t('memo.due'), !!form.due_date,
                  <><Calendar aria-hidden="true" />{form.due_date && <span>{dateLabel(t, fmt, form.due_date, localISO())}{form.due_time && ` ${form.due_time}`}</span>}</>)}
                {tool('priority', `${t('memo.priority')} ${t(`memo.priorities.${form.priority}`)}`, false, <Flag className={`is-${form.priority}`} aria-hidden="true" />)}
                {tool('tags', t('memo.tags'), form.tags.length > 0,
                  <><Tag aria-hidden="true" />{form.tags.length > 0 && <span>{form.tags[0]}{form.tags.length > 1 && ` +${form.tags.length - 1}`}</span>}</>)}
                {!shopping && tool('list', t('memo.project'), false, <><Dot color={project?.color} /><span>{project?.name || t('memo.project')}</span></>)}
              </>
            )}
            <button type="submit" className="hm-sheet__ok" disabled={busy || !form.content.trim()}>{t('memo.save')}</button>
          </div>
          {open === 'date' && <DatePanel form={form} setForm={setForm} onCustom={() => setCustom(true)} />}
          <button type="button" className="visually-hidden" onClick={close}>{t('common.close')}</button>
        </form>
      )}
    </Modal>
    {custom && <RepeatModal value={form} dueDate={form.due_date} onClose={() => setCustom(false)}
                            onSave={rule => { setForm(f => applyRepeat(f, rule, localISO())); setCustom(false) }} />}
    </>
  )
}
