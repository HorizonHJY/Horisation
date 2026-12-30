import React, { useEffect, useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import { ConfirmDialog } from './Modal'
import LoadState, { useLoad } from './LoadState'
import { StickerText } from './Stickers'
import { actionsFor, errorKey, reportAge } from '../lib/moderation'

const ACTION_STYLE = { ignore: 'btn-outline-secondary', hide: 'btn-outline-secondary', delete: 'btn-outline-danger', suspend: 'btn-danger' }
const SUSPEND_DAYS = [1, 7, 30, 365]

/** User Management: reports waiting for an answer, oldest first. */
export default function AdminReports({ onNote }) {
  const { t } = useI18n()
  const [showClosed, setShowClosed] = useState(false)
  const [pending, setPending] = useState(null)      // { report, action }
  const [days, setDays] = useState(7)
  const [busy, setBusy] = useState(false)
  const list = useLoad(d => d.reports || [], onNote)

  const status = showClosed ? 'all' : 'open'
  useEffect(() => { list.load(`/api/moderation/admin/reports?status=${status}`) }, [status])

  const resolve = async () => {
    const { report, action } = pending
    setBusy(true)
    const res = await api.put(`/api/moderation/admin/reports/${report.id}`,
      action === 'suspend' ? { action, days } : { action })
    setBusy(false)
    setPending(null)
    onNote?.(res.ok ? t('admin.reports.resolved') : t(errorKey('resolve', res.code)), res.ok ? 'success' : 'danger')
    list.reload()
  }

  const rows = list.data || []
  const open = rows.filter(r => r.status === 'open').length
  return (
    <section className='mt-5' id='reports' aria-labelledby='reports-title' data-admin-reports>
      <div className='d-flex justify-content-between align-items-center gap-2 flex-wrap mb-2'>
        <h5 id='reports-title' className='fw-bold mb-0'>
          <i className='fas fa-flag me-2 text-primary' aria-hidden='true' />{t('admin.reports.heading')}
          {open > 0 && <span className='badge text-bg-danger ms-2 tnum'>{open}</span>}
        </h5>
        <label className='form-check form-switch mb-0 small'>
          <input type='checkbox' className='form-check-input' checked={showClosed}
                 onChange={e => setShowClosed(e.target.checked)} />
          <span className='form-check-label'>{t('admin.reports.showClosed')}</span>
        </label>
      </div>
      <p className='small text-muted mb-3'>{t('admin.reports.sla')}</p>

      {!list.data && <LoadState of={list} />}
      {list.data && rows.length === 0 && (
        <div className='card p-4 text-center text-muted small'>{t('admin.reports.empty')}</div>
      )}
      <ul className='report-list'>
        {rows.map(r => {
          const age = reportAge(r.age_hours)
          const isOpen = r.status === 'open'
          return (
            <li key={r.id} className={`card report-row${r.overdue ? ' is-overdue' : ''}`} data-report={r.id}>
              <div className='report-row__meta'>
                <span className='badge text-bg-light border'>{t(`admin.reports.types.${r.target_type}`)}</span>
                <span className='badge text-bg-warning'>{t(`moderation.report.reasons.${r.reason}`)}</span>
                <span className={`report-row__age${r.overdue ? ' is-overdue' : ''}`}>
                  {t(`admin.reports.age.${age.unit}`, { count: age.count })}
                  {r.overdue && ' · ' + t('admin.reports.overdue')}
                </span>
              </div>
              <p className='report-row__preview'>
                {r.target_preview ? <StickerText text={r.target_preview} /> : <em>{t('admin.reports.gone')}</em>}
              </p>
              <p className='report-row__who'>
                {t('admin.reports.by', { name: r.reporter_display_name })}
                {r.target_owner_display_name && ' · ' + t('admin.reports.about', { name: r.target_owner_display_name })}
              </p>
              {r.note && <p className='report-row__note'>{r.note}</p>}
              {isOpen ? (
                <div className='report-row__actions'>
                  {actionsFor(r.target_type).map(action => (
                    <button key={action} type='button' className={`btn btn-sm ${ACTION_STYLE[action]}`}
                            onClick={() => { setDays(7); setPending({ report: r, action }) }}>
                      {t(`admin.reports.actions.${action}`)}
                    </button>
                  ))}
                </div>
              ) : (
                <p className='report-row__closed'>
                  {t('admin.reports.closedAs', { action: t(`admin.reports.actions.${r.action || 'ignore'}`) })}
                </p>
              )}
            </li>
          )
        })}
      </ul>

      {pending && (
        <ConfirmDialog
          title={t(`admin.reports.confirm.${pending.action}`)}
          message={pending.action === 'suspend' ? (
            <label className='d-block'>
              <span className='d-block mb-2'>{t('admin.reports.suspendFor')}</span>
              <select className='form-select' value={days} onChange={e => setDays(Number(e.target.value))}>
                {SUSPEND_DAYS.map(d => <option key={d} value={d}>{t('admin.reports.days', { count: d })}</option>)}
              </select>
            </label>
          ) : t(`admin.reports.confirmBody.${pending.action}`)}
          confirmLabel={t(`admin.reports.actions.${pending.action}`)}
          busy={busy}
          onConfirm={resolve}
          onClose={() => setPending(null)}
        />
      )}
    </section>
  )
}
