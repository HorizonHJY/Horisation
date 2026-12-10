import React, { useState } from 'react'
import { api } from '../api'
import { useAuth } from '../App'
import { useI18n } from '../i18n'

/* The settlement, as a handshake rather than a list.

   open      nobody has moved        payer sees  "I paid"
   pending   payer says it left      receiver sees "Confirm received"
   confirmed both sides agree        ✓ settled

   Only the creator can close, and only when every transfer is confirmed. A
   closed ledger is a receipt: the caller hides its editing controls too. */
export default function SettlementList({ bill, base, onChanged, showToast }) {
  const { user } = useAuth()
  const { t, fmt } = useI18n()
  const [busy, setBusy] = useState('')
  const [confirmClose, setConfirmClose] = useState(false)

  const txns = bill.settlements || []
  const closed = !!bill.closed_at
  const isOwner = user?.username === bill.created_by
  // Match the backend's creator-or-self authorization, never display names.
  const mine = (name) => isOwner || name === user?.username

  async function act(kind, txn) {
    const key = `${kind}:${txn.from}:${txn.to}`
    setBusy(key)
    const d = await api.post(`${base}/settlements/${kind}`, { from: txn.from, to: txn.to })
    setBusy('')
    if (d.ok) {
      onChanged(d.bill)
      showToast?.(t(kind === 'mark' ? 'bill.settle.marked' : 'bill.settle.confirmedToast'), 'success')
    } else {
      showToast?.(d.error || t('bill.settle.actionFailed'), 'danger')
    }
  }

  async function closeBook() {
    setBusy('close')
    const d = await api.post(`${base}/close`, {})
    setBusy('')
    setConfirmClose(false)
    if (d.ok) {
      onChanged(d.bill)
      showToast?.(t('bill.settle.closed'), 'success')
    } else {
      showToast?.(d.error || t('bill.settle.closeFailed'), 'danger')
    }
  }

  const allConfirmed = txns.every(txn => txn.status === 'confirmed')

  const closedBanner = (
    <div className="settle__closed">
      <i className="fas fa-lock me-1" aria-hidden="true" />
      {bill.closed_at
        ? t('bill.settle.closedOn', { date: fmt.date(bill.closed_at) })
        : t('bill.settle.closed')}
    </div>
  )

  const closeControls = (
    confirmClose ? (
      <div className="settle__close-row">
        <span className="small text-muted">{t('bill.settle.closeWarn')}</span>
        <button className="btn btn-sm btn-danger" disabled={busy === 'close'} onClick={closeBook}>
          {busy === 'close'
            ? <span className="spinner-border spinner-border-sm" />
            : t('bill.settle.closeConfirm')}
        </button>
        <button className="btn btn-sm btn-outline-secondary" onClick={() => setConfirmClose(false)}>
          {t('common.cancel')}
        </button>
      </div>
    ) : (
      <div className="settle__close-row">
        <button className="btn btn-sm btn-outline-secondary" onClick={() => setConfirmClose(true)}>
          <i className="fas fa-lock me-1" aria-hidden="true" />{t('bill.settle.closeBook')}
        </button>
      </div>
    )
  )

  if (!txns.length) {
    if (!(bill.expenses || []).length) return null
    return (
      <div className="settle">
        <div className="settle__head">
          <span className="settle__title">{t('bill.tab.settlement')}</span>
          <span className="settle__meta">{t('bill.settle.noTransfers')}</span>
        </div>
        {closed && closedBanner}
        {isOwner && !closed && closeControls}
      </div>
    )
  }

  return (
    <div className="settle">
      <div className="settle__head">
        <span className="settle__title">{t('bill.tab.settlement')}</span>
        <span className="settle__meta">
          {t('bill.settle.progress', {
            done: txns.filter(txn => txn.status === 'confirmed').length,
            total: txns.length,
          })}
        </span>
      </div>

      {closed && closedBanner}

      <div className="settle__rows">
        {txns.map(txn => {
          const key = `${txn.from}:${txn.to}`
          const canMark = !closed && txn.status === 'open' && mine(txn.from)
          const canConfirm = !closed && txn.status === 'pending' && mine(txn.to)
          return (
            <div key={key} className={`settle__row${txn.status === 'confirmed' ? ' is-done' : ''}`}>
              <div className="settle__who">
                <span className="settle__from">{txn.from}</span>
                <i className="fas fa-arrow-right settle__arrow" aria-hidden="true" />
                <span className="settle__to">{txn.to}</span>
              </div>
              <strong className="settle__amount">{fmt.money(txn.amount)}</strong>
              <div className="settle__act">
                {txn.status === 'confirmed' ? (
                  <span className="settle__chip is-ok">
                    <i className="fas fa-check me-1" aria-hidden="true" />{t('bill.settle.done')}
                  </span>
                ) : txn.status === 'pending' ? (
                  <>
                    <span className="settle__chip is-wait">{t('bill.settle.waiting')}</span>
                    {canConfirm && (
                      <button className="btn btn-sm btn-success" disabled={busy === `confirm:${txn.from}:${txn.to}`}
                        onClick={() => act('confirm', txn)}>
                        {busy === `confirm:${txn.from}:${txn.to}`
                          ? <span className="spinner-border spinner-border-sm" />
                          : t('bill.settle.confirmReceived')}
                      </button>
                    )}
                  </>
                ) : (
                  <>
                    <span className="settle__chip">{t('bill.settle.unsettled')}</span>
                    {canMark && (
                      <button className="btn btn-sm btn-outline-primary" disabled={busy === `mark:${txn.from}:${txn.to}`}
                        onClick={() => act('mark', txn)}>
                        {busy === `mark:${txn.from}:${txn.to}`
                          ? <span className="spinner-border spinner-border-sm" />
                          : t('bill.settle.markPaid')}
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>
          )
        })}
      </div>

      {isOwner && !closed && allConfirmed && closeControls}
    </div>
  )
}
