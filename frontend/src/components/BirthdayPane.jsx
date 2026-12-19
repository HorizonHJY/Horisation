import React, { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useI18n, errText } from '../i18n'
import HandLoader from './HandLoader'
import Modal, { ConfirmDialog } from './Modal'
import { groupBirthdays } from '../lib/birthdayGroups'
import { isImeEnter } from '../lib/enterSubmit'

const MONTHS = Array.from({ length: 12 }, (_, i) => i + 1)
const solarMonthDays = (month, year) => new Date(Date.UTC(Number(year) || 2000, month, 0)).getUTCDate()

function BirthdayModal({ birthday, onSaved, onClose }) {
  const { t, lang } = useI18n()
  // Keep both branches while switching calendars; only submit the selected one.
  const [form, setForm] = useState(() => ({
    name: birthday?.name || '', calendar: birthday?.calendar || 'solar',
    solar_month: birthday?.solar_month || 1, solar_day: birthday?.solar_day || 1,
    solar_year: birthday?.solar_year ?? '', lunar_month: birthday?.lunar_month || 1,
    lunar_day: birthday?.lunar_day || 1, lunar_year: birthday?.lunar_year ?? '',
    lunar_leap: Boolean(birthday?.lunar_leap), note: birthday?.note || '',
    linked_username: birthday?.linked_username || '',
  }))
  const [friends, setFriends] = useState([])
  const [friendError, setFriendError] = useState('')
  const [leapInfo, setLeapInfo] = useState(null)
  const [retry, setRetry] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const errorRef = useRef(null)
  const lunar = form.calendar === 'lunar'
  const year = lunar ? form.lunar_year : form.solar_year
  const month = lunar ? form.lunar_month : form.solar_month
  const day = lunar ? form.lunar_day : form.solar_day
  const validYear = Number.isInteger(Number(year)) && Number(year) >= 1 && Number(year) <= 9998
  const needsLeapYear = lunar && year !== '' && validYear
  const leapReady = leapInfo?.year === Number(year)
  const change = (key, value) => { setForm(f => ({ ...f, [key]: value })); setError('') }

  useEffect(() => {
    let active = true
    api.get('/api/friends/list').then(d => {
      if (!active) return
      if (d.ok) setFriends(d.friends || [])
      else setFriendError(errText(d, t))
    })
    return () => { active = false }
  }, [t])

  useEffect(() => {
    if (!needsLeapYear) return
    let active = true
    setLeapInfo(null)
    api.get(`/api/birthdays/lunar-year/${Number(year)}`).then(d => {
      if (!active) return
      if (!d.ok) { setLeapInfo({ year: Number(year), error: errText(d, t) }); return }
      setLeapInfo({ year: Number(year), month: d.leap_month })
      setForm(f => f.lunar_leap && f.lunar_month !== d.leap_month ? { ...f, lunar_leap: false } : f)
    })
    return () => { active = false }
  }, [needsLeapYear, year, retry, t])

  const submit = async e => {
    e.preventDefault()
    if (busy || (needsLeapYear && (!leapReady || leapInfo.error))) return
    if (!form.name.trim()) {
      setError(t('birthday.nameRequired')); errorRef.current?.focus(); return
    }
    setBusy(true); setError('')
    const payload = {
      name: form.name.trim(), calendar: form.calendar, note: form.note.trim() || null,
      linked_username: form.linked_username || null,
      solar_year: null, lunar_year: null,
      ...(lunar ? {
        lunar_month: month, lunar_day: day, lunar_leap: form.lunar_leap,
        lunar_year: year === '' ? null : Number(year),
      } : { solar_month: month, solar_day: day, solar_year: year === '' ? null : Number(year) }),
    }
    const d = birthday ? await api.put(`/api/birthdays/${birthday.id}`, payload) : await api.post('/api/birthdays', payload)
    setBusy(false)
    if (d.ok) onSaved(d.birthday, Boolean(birthday))
    else { setError(errText(d, t)); requestAnimationFrame(() => errorRef.current?.focus()) }
  }
  const close = () => { if (!busy) onClose() }
  const title = t(birthday ? 'birthday.edit' : 'birthday.add')
  const monthLabel = m => lunar && lang === 'zh' ? t(`birthday.lunarMonths.${m}`) : String(m)
  // A yearless February permits the leap-day birthday; the API handles observance.
  const maxDay = lunar ? 30 : solarMonthDays(month, year)
  const dayCount = Math.max(maxDay, day)
  return (
    <Modal title={title} onClose={close} dismissOnBackdrop={!busy}>
      {({ titleId }) => (
        <form className="hm-bday-form" onSubmit={submit} method="post" action={birthday ? `/api/birthdays/${birthday.id}` : '/api/birthdays'} aria-labelledby={titleId}
              onKeyDown={e => { if (e.key === 'Enter' && isImeEnter(e)) e.preventDefault() }}>
          <div className="modal-header">
            <h2 className="modal-title fs-5" id={titleId}>{title}</h2>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={close} disabled={busy} />
          </div>
          <div className="modal-body">
            <fieldset disabled={busy} className="hm-bday-fields">
              <legend className="visually-hidden">{title}</legend>
              <div className="hm-bday-field">
                <label htmlFor="hm-bday-name">{t('birthday.name')} *</label>
                <input id="hm-bday-name" name="name" className="form-control" required maxLength={80} autoComplete="off"
                       value={form.name} onChange={e => change('name', e.target.value)} />
              </div>
              <fieldset className="hm-bday-calendars">
                <legend>{t('birthday.calendar')}</legend>
                {['solar', 'lunar'].map(calendar => (
                  <div key={calendar}>
                    <input id={`hm-bday-${calendar}`} name="calendar" type="radio" value={calendar} checked={form.calendar === calendar} onChange={() => change('calendar', calendar)} />
                    <label htmlFor={`hm-bday-${calendar}`}>{t(`birthday.${calendar}`)}</label>
                  </div>
                ))}
              </fieldset>
              <div className="hm-bday-field">
                <label htmlFor="hm-bday-year">{t('birthday.yearOptional')}</label>
                <input id="hm-bday-year" name={lunar ? 'lunar_year' : 'solar_year'} type="number" inputMode="numeric" className="form-control" min="1" max="9998" step="1"
                       value={year} onChange={e => change(lunar ? 'lunar_year' : 'solar_year', e.target.value)} aria-describedby="hm-bday-year-hint" />
                <small id="hm-bday-year-hint" className="hm-bday-muted">{t(lunar ? 'birthday.lunarYearHint' : 'birthday.solarYearHint')}</small>
              </div>
              <div className="hm-bday-date-fields">
                <div className="hm-bday-field">
                  <label htmlFor="hm-bday-month">{t('birthday.month')} *</label>
                  <select id="hm-bday-month" name={lunar ? 'lunar_month' : 'solar_month'} className="form-select" required
                          value={lunar && year !== '' && form.lunar_leap ? -month : month}
                          onChange={e => {
                            const value = Number(e.target.value)
                            setForm(f => lunar ? { ...f, lunar_month: Math.abs(value), lunar_leap: year === '' ? f.lunar_leap : value < 0 } : { ...f, solar_month: value, solar_day: Math.min(f.solar_day, solarMonthDays(value, f.solar_year)) })
                            setError('')
                          }}>
                    {MONTHS.map(m => <option key={m} value={m}>{monthLabel(m)}</option>)}
                    {needsLeapYear && leapReady && leapInfo.month > 0 && (
                      <option value={-leapInfo.month}>{t('birthday.leapMonth', { month: monthLabel(leapInfo.month) })}</option>
                    )}
                  </select>
                </div>
                <div className="hm-bday-field">
                  <label htmlFor="hm-bday-day">{t('birthday.day')} *</label>
                  <select id="hm-bday-day" name={lunar ? 'lunar_day' : 'solar_day'} className="form-select" required value={day}
                          onChange={e => change(lunar ? 'lunar_day' : 'solar_day', Number(e.target.value))}>
                    {Array.from({ length: dayCount }, (_, i) => i + 1).map(d => <option key={d} value={d} disabled={d > maxDay}>{lunar && lang === 'zh' ? t(`birthday.lunarDays.${d}`) : d}</option>)}
                  </select>
                </div>
              </div>
              {lunar && year === '' && (
                <div className="hm-bday-check">
                  <input id="hm-bday-leap" name="lunar_leap" type="checkbox" checked={form.lunar_leap} onChange={e => change('lunar_leap', e.target.checked)} />
                  <label htmlFor="hm-bday-leap">{t('birthday.bornInLeap')}</label>
                </div>
              )}
              {needsLeapYear && !leapReady && <p className="hm-bday-muted" role="status">{t('birthday.loadingLeap')}</p>}
              {needsLeapYear && leapReady && leapInfo.error && (
                <div role="alert">{leapInfo.error} <button type="button" className="btn btn-outline-secondary" onClick={() => setRetry(n => n + 1)}>{t('birthday.retry')}</button></div>
              )}
              <div className="hm-bday-field">
                <label htmlFor="hm-bday-friend">{t('birthday.linkFriend')}</label>
                <select id="hm-bday-friend" name="linked_username" className="form-select" value={form.linked_username} onChange={e => change('linked_username', e.target.value)}>
                  <option value="">{t('birthday.none')}</option>
                  {form.linked_username && !friends.some(f => f.username === form.linked_username) && <option value={form.linked_username}>{t('common.member')}</option>}
                  {friends.map(f => <option key={f.username} value={f.username}>{f.display_name || t('common.member')}</option>)}
                </select>
                {friendError && <small role="status">{friendError}</small>}
              </div>
              <div className="hm-bday-field">
                <label htmlFor="hm-bday-note">{t('birthday.note')}</label>
                <textarea id="hm-bday-note" name="note" className="form-control" rows={2} maxLength={200} value={form.note} onChange={e => change('note', e.target.value)} />
              </div>
            </fieldset>
            <div ref={errorRef} tabIndex={-1} role={error ? 'alert' : undefined}>{error}</div>
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={close} disabled={busy}>{t('common.cancel')}</button>
            <button type="submit" className="btn btn-primary" disabled={busy || (needsLeapYear && (!leapReady || Boolean(leapInfo.error)))}>{t('common.save')}</button>
          </div>
        </form>
      )}
    </Modal>
  )
}

export default function BirthdayPane() {
  const { t, fmt, lang } = useI18n()
  const [birthdays, setBirthdays] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [reload, setReload] = useState(0)
  const [modal, setModal] = useState(null)
  const [deleting, setDeleting] = useState(null)
  const [deleteError, setDeleteError] = useState('')
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const addRef = useRef(null)
  useEffect(() => {
    let active = true
    setLoading(true); setError('')
    api.get('/api/birthdays').then(d => {
      if (!active) return
      if (d.ok) setBirthdays(d.birthdays || [])
      else setError(errText(d, t))
      setLoading(false)
    })
    return () => { active = false }
  }, [reload, t])

  const saved = (birthday, edited) => {
    setModal(null)
    setBirthdays(rows => edited ? rows.map(r => r.id === birthday.id ? birthday : r) : [...rows, birthday])
    setNotice(t(edited ? 'birthday.toast.updated' : 'birthday.toast.added'))
  }
  const remove = async () => {
    if (busy) return
    setBusy(true)
    const d = await api.delete(`/api/birthdays/${deleting.id}`)
    setBusy(false)
    if (!d.ok) { setDeleteError(errText(d, t)); return }
    setBirthdays(rows => rows.filter(r => r.id !== deleting.id)); setDeleting(null)
    setNotice(t('birthday.toast.deleted'))
    requestAnimationFrame(() => addRef.current?.focus())
  }
  const groups = groupBirthdays(birthdays)
  return (
    <div className="hm-bday-pane">
      <header className="hm-head hm-bday-head">
        <h1 className="hm-head__title">{t('birthday.title')}</h1>
        <div className="hm-bday-tools">
          {birthdays.some(b => b.convertible) && <a className="btn btn-outline-secondary" href="/api/birthdays.ics" download>{t('birthday.addAllCalendar')}</a>}
          <button ref={addRef} type="button" className="btn btn-primary hm-bday-add" onClick={() => setModal({})}>{t('birthday.add')}</button>
        </div>
      </header>
      <p className="hm-bday-muted hm-bday-import">{t('birthday.importHint')}</p>
      {notice && <p className="hm-bday-notice" role="status">{notice}</p>}
      {loading ? <HandLoader /> : error ? (
        <div className="hm-bday-error" role="alert">{error} <button type="button" className="btn btn-outline-secondary" onClick={() => setReload(n => n + 1)}>{t('birthday.retry')}</button></div>
      ) : !birthdays.length ? <p className="hm-empty">{t('birthday.empty')}</p> : groups.map(g => (
        <section key={g.key} className="hm-bday-section" data-section={g.key}>
          <h2 className="hm-group-h">{t(`birthday.sections.${g.key}`)}</h2>
          <ul className="hm-bday-list">
            {g.items.map(b => {
              const lunar = b.calendar === 'lunar'
              const solarText = b.solar_label ? fmt.monthDay(`2000-${b.solar_label}`) : ''
              const lunarText = lang === 'zh' ? b.lunar_label_zh : b.lunar_label_en
              const solarLabel = solarText ? t('birthday.solarLabel', { text: solarText }) : ''
              const lunarLabel = lunarText ? t('birthday.lunarLabel', { text: lunarText }) : ''
              const weekday = b.next_date ? fmt.weekdayShort(new Date(`${b.next_date}T12:00:00Z`).getUTCDay() || 7) : ''
              const secondary = lunar ? solarLabel : b.solar_year ? lunarLabel : ''
              return (
                <li key={b.id} data-id={b.id} className={`hm-bday-row ${b.convertible ? '' : 'hm-bday-row--unavailable'}`}>
                  <span className="hm-bday-avatar" aria-hidden="true">{Array.from(b.name)[0]}</span>
                  <div className="hm-bday-person">
                    <h3 className="hm-bday-name">{b.linked_username ? <Link to={`/u/${encodeURIComponent(b.linked_username)}`}>{b.name}</Link> : b.name}</h3>
                    <div className="hm-bday-primary">{lunar ? lunarLabel : solarLabel}{weekday && <> · {weekday}</>}</div>
                    {secondary && <div className="hm-bday-secondary">{secondary}</div>}
                    {b.note && <div className="hm-bday-note">{b.note}</div>}
                  </div>
                  <div className="hm-bday-countdown">
                    <span>{!b.convertible ? t('birthday.cannotConvert') : b.days_until === 0 ? t('birthday.today') : t('birthday.inDays', { count: b.days_until })}</span>
                    {b.convertible && b.turning_age != null && <small>{t('birthday.turning', { age: b.turning_age })}</small>}
                  </div>
                  <div className="hm-bday-actions">
                    {b.convertible && <a href={`/api/birthdays/${b.id}.ics`} download>{t('birthday.addCalendar')}</a>}
                    <button type="button" onClick={() => setModal({ birthday: b })} aria-label={t('birthday.editAria', { name: b.name })}>{t('birthday.edit')}</button>
                    <button type="button" onClick={() => { setDeleteError(''); setDeleting(b) }} aria-label={t('birthday.deleteAria', { name: b.name })}>{t('birthday.delete')}</button>
                  </div>
                </li>
              )
            })}
          </ul>
        </section>
      ))}
      {modal && <BirthdayModal birthday={modal.birthday} onClose={() => setModal(null)} onSaved={saved} />}
      {deleting && <ConfirmDialog title={t('birthday.delete')} message={deleteError || t('birthday.deleteBody', { name: deleting.name })}
                                  busy={busy} onClose={() => setDeleting(null)} onConfirm={remove} />}
    </div>
  )
}
