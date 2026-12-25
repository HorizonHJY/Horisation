import React, { useState } from 'react'
import { api } from '../api'
import { useI18n, errText } from '../i18n'
import Modal from './Modal'
import { EXTEND_DAYS, addDays, endDateState, extendBase, utcToday } from '../lib/inviteDates'

/** Move one invite code's end date: "+30 days" or any day not before its
 *  start. Opens on the +30 result, so the final date is on screen before Save. */
export default function InviteExtendModal({ invite, onClose, onSaved }) {
  const { t } = useI18n()
  const today = utcToday()
  const base = extendBase(invite.valid_to, today)
  const plus = addDays(base, EXTEND_DAYS)
  const [date, setDate] = useState(plus)
  const [saving, setSaving] = useState(false)
  // The failed response, translated at render so it follows a language switch.
  const [failed, setFailed] = useState(null)

  const state = endDateState(invite, date, today)
  const blocked = state === 'invalid' || state === 'beforeStart'
  const warn = blocked || state === 'expired'
  const pick = (value) => { setFailed(null); setDate(value) }
  const close = () => { if (!saving) onClose() }

  const save = async (e) => {
    e.preventDefault()
    if (saving || blocked || state === 'same') return
    setFailed(null)
    setSaving(true)
    const d = await api.patch(`/api/auth/invite-codes/${invite.id}`, { valid_to: date })
    setSaving(false)
    if (d.ok) onSaved(d.invite_code)
    else setFailed(d)
  }

  const note = {
    invalid: t('errors.INVITE_DATE_INVALID'),
    beforeStart: t('errors.INVITE_DATE_ORDER'),
    expired: t('admin.codes.extendStillExpired'),
  }[state] || t('admin.codes.extendResult', { date })

  return (
    <Modal onClose={close} title={t('admin.codes.extendTitle')} dismissOnBackdrop={!saving}>
      {({ titleId }) => (
        <form onSubmit={save} noValidate>
          <div className="modal-header">
            <h5 className="modal-title" id={titleId}>{t('admin.codes.extendTitle')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={close} disabled={saving} />
          </div>
          <div className="modal-body">
            {failed && (
              <div className="alert alert-danger py-2 small mb-3" role="alert" data-extend-error>
                {errText(failed, t, 'admin.codes.extendFailed')}
              </div>
            )}
            <dl className="row gx-0 mb-3">
              <dt className="col-6 fw-normal text-muted">{t('admin.codes.code')}</dt>
              <dd className="col-6 mb-1 text-break"><code className="fw-bold">{invite.code}</code></dd>
              <dt className="col-6 fw-normal text-muted">{t('admin.codes.validFrom')}</dt>
              <dd className="col-6 mb-1">{invite.valid_from}</dd>
              <dt className="col-6 fw-normal text-muted">{t('admin.codes.extendCurrent')}</dt>
              <dd className="col-6 mb-0">{invite.valid_to}</dd>
            </dl>
            <label className="form-label" htmlFor="extend-date">{t('admin.codes.extendNew')}</label>
            <div className="d-flex gap-2">
              <input
                id="extend-date"
                type="date"
                className="form-control"
                min={invite.valid_from}
                value={date}
                onChange={e => pick(e.target.value)}
                aria-invalid={blocked || undefined}
                aria-describedby="extend-note extend-base"
              />
              <button type="button" className="btn btn-outline-primary text-nowrap" onClick={() => pick(plus)}
                      aria-describedby="extend-base">
                {t('admin.codes.extendPlus', { n: EXTEND_DAYS })}
              </button>
            </div>
            <div id="extend-base" className="form-text">
              {t(base === invite.valid_to ? 'admin.codes.extendFromEnd' : 'admin.codes.extendFromToday', { n: EXTEND_DAYS })}
            </div>
            <p id="extend-note" className={`mt-3 mb-0 ${warn ? '' : 'fw-semibold'}`}
               style={warn ? { color: 'var(--danger-text)' } : undefined}
               aria-live="polite" data-extend-note={state}>
              {note}
              {state === 'shorter' && <span className="d-block fw-normal">{t('admin.codes.extendShorter')}</span>}
            </p>
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={close} disabled={saving}>{t('common.cancel')}</button>
            {/* Not disabled while saving: a focused button that turns disabled
                drops focus to the page, and Escape stops reaching the dialog.
                save() ignores a second press. */}
            <button type="submit" className="btn btn-primary" disabled={blocked || state === 'same'} aria-busy={saving}>
              {saving && <span className="spinner-border spinner-border-sm me-1" />}
              {t('admin.codes.extendSave')}
            </button>
          </div>
        </form>
      )}
    </Modal>
  )
}
