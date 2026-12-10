import React, { useState } from 'react'
import Modal from './Modal'
import { useI18n } from '../i18n'
import { EMPTY_REPEAT, ISO_WEEKDAYS, MAX_DAYS, isoWeekday, readRepeat } from '../lib/memoRepeat'
import { localISO } from '../lib/memoGroups'

// Module-scope so re-renders (typing in the N box) do not remount the radio
// row and drop focus.
function Option({ id, choice, setChoice, children }) {
  return (
    <label className={`hm-repeat__opt ${choice === id ? 'is-on' : ''}`}>
      <input type="radio" name="hm-repeat" value={id} checked={choice === id} onChange={() => setChoice(id)} />
      <span>{children}</span>
    </label>
  )
}

/**
 * Repeat picker for a memo, Apple-Calendar style: does not repeat / every
 * day / every N days / weekly on chosen weekdays. The only place a repeat
 * rule is edited; the chips in the add and edit rows open it.
 *
 * `value`   { repeat_kind, repeat_interval, repeat_days } (server or form shape)
 * `dueDate` YYYY-MM-DD used to pre-tick the weekday of the due date
 * `onSave`  receives the normalised { repeat_kind, repeat_interval, repeat_days }
 */
export default function RepeatModal({ value, dueDate, onSave, onClose }) {
  const { t, fmt } = useI18n()
  const init = readRepeat(value)
  const initialChoice = init.repeat_kind === 'days'
    ? (init.repeat_interval > 1 ? 'everyN' : 'daily')
    : init.repeat_kind
  const [choice, setChoice] = useState(initialChoice)          // none | daily | everyN | weekdays
  const [n, setN] = useState(init.repeat_kind === 'days' && init.repeat_interval > 1 ? init.repeat_interval : 2)
  const dueWd = isoWeekday(dueDate) || isoWeekday(localISO())
  const [days, setDays] = useState(init.repeat_days.length ? init.repeat_days : (dueWd ? [dueWd] : []))

  const toggleDay = (d) => setDays(ds => (ds.includes(d) ? ds.filter(x => x !== d) : [...ds, d].sort()))
  const nNum = parseInt(n, 10)
  const badN = choice === 'everyN' && !(nNum >= 2 && nNum <= MAX_DAYS)
  const badDays = choice === 'weekdays' && days.length === 0
  const invalid = badN || badDays

  const save = () => {
    if (invalid) return
    if (choice === 'none') onSave(EMPTY_REPEAT)
    else if (choice === 'daily') onSave({ repeat_kind: 'days', repeat_interval: 1, repeat_days: [] })
    else if (choice === 'everyN') onSave({ repeat_kind: 'days', repeat_interval: nNum, repeat_days: [] })
    else onSave({ repeat_kind: 'weekdays', repeat_interval: 1, repeat_days: days })
  }
  const onKeyDown = (e) => { if (e.key === 'Enter' && e.target.tagName !== 'BUTTON') { e.preventDefault(); save() } }

  const opt = { choice, setChoice }

  return (
    <Modal onClose={onClose} title={t('memo.repeat.title')} scrollable={false} className="hm-repeat-modal">
      {({ titleId }) => (
        <div onKeyDown={onKeyDown}>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{t('memo.repeat.title')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body hm-repeat">
            <Option id="none" {...opt}>{t('memo.repeat.none')}</Option>
            <Option id="daily" {...opt}>{t('memo.repeat.daily')}</Option>
            <Option id="everyN" {...opt}>
              {t('memo.repeat.everyNDays')}
              {choice === 'everyN' && (
                <input
                  type="number" min={2} max={MAX_DAYS} step={1}
                  className={`form-control form-control-sm hm-repeat__n ${badN ? 'is-invalid' : ''}`}
                  value={n}
                  onChange={e => setN(e.target.value)}
                  aria-label={t('memo.repeat.everyNDaysInput')}
                  autoFocus
                />
              )}
            </Option>
            <Option id="weekdays" {...opt}>{t('memo.repeat.weekly')}</Option>
            {choice === 'weekdays' && (
              <div className="hm-repeat__days" role="group" aria-label={t('memo.repeat.weekly')}>
                {ISO_WEEKDAYS.map(d => (
                  <button
                    key={d} type="button"
                    className={`hm-repeat__day ${days.includes(d) ? 'is-on' : ''}`}
                    aria-pressed={days.includes(d)}
                    aria-label={t('memo.repeat.weekdayToggleAria', { day: fmt.weekdayShort(d) })}
                    onClick={() => toggleDay(d)}>
                    {fmt.weekdayShort(d)}
                  </button>
                ))}
              </div>
            )}
            {badDays && <p className="hm-repeat__err" role="alert">{t('memo.repeat.needsDays')}</p>}
            <p className="hm-repeat__hint">{t('memo.repeat.hint')}</p>
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={onClose}>{t('common.cancel')}</button>
            <button type="button" className="btn btn-primary" onClick={save} disabled={invalid}>{t('common.save')}</button>
          </div>
        </div>
      )}
    </Modal>
  )
}
