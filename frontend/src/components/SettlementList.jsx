import React, { useState } from 'react'
import { api } from '../api'
import { useAuth } from '../App'

/* The settlement, as a handshake rather than a list.

   open      nobody has moved        payer sees  我已付款
   pending   payer says it left      receiver sees 确认收到
   confirmed both sides agree        ✓ 已结清

   Only the creator can close, and only when every transfer is confirmed. A
   closed ledger is a receipt: the caller hides its editing controls too. */
export default function SettlementList({ bill, base, onChanged, showToast }) {
  const { user } = useAuth()
  const [busy, setBusy] = useState('')
  const [confirmClose, setConfirmClose] = useState(false)

  const txns = bill.settlements || []
  const closed = !!bill.closed_at
  const isOwner = user?.username === bill.created_by
  const myNames = [user?.username, user?.display_name]
    .filter(Boolean)
    .map(n => n.toLowerCase())
  /* A real member acts only for itself. A free-text name has no account, so
     the creator may move it — the backend applies the same rule. */
  const memberNames = new Set((bill.members || [])
    .flatMap(m => [m.username, m.display_name])
    .filter(Boolean)
    .map(n => n.toLowerCase()))
  const mine = (name) => {
    const n = String(name || '').toLowerCase()
    if (myNames.includes(n)) return true
    if (memberNames.has(n)) return false
    return isOwner
  }

  async function act(kind, t) {
    const key = `${kind}:${t.from}:${t.to}`
    setBusy(key)
    const d = await api.post(`${base}/settlements/${kind}`, { from: t.from, to: t.to })
    setBusy('')
    if (d.ok) {
      onChanged(d.bill)
      showToast?.(kind === 'mark' ? '已标记付款，等对方确认' : '已确认收到', 'success')
    } else {
      showToast?.(d.error || '操作失败', 'danger')
    }
  }

  async function closeBook() {
    setBusy('close')
    const d = await api.post(`${base}/close`, {})
    setBusy('')
    setConfirmClose(false)
    if (d.ok) {
      onChanged(d.bill)
      showToast?.('账簿已关闭', 'success')
    } else {
      showToast?.(d.error || '关闭失败', 'danger')
    }
  }

  const allConfirmed = txns.every(t => t.status === 'confirmed')

  if (!txns.length) {
    if (!(bill.expenses || []).length) return null
    return (
      <div className="settle">
        <div className="settle__head">
          <span className="settle__title">结算</span>
          <span className="settle__meta">已平衡，无需转账</span>
        </div>
        {closed && (
          <div className="settle__closed">
            <i className="fas fa-lock me-1" aria-hidden="true" />
            账簿已关闭{bill.closed_at ? ` · ${String(bill.closed_at).slice(0, 10)}` : ''}
          </div>
        )}
        {isOwner && !closed && (
          confirmClose ? (
            <div className="settle__close-row">
              <span className="small text-muted">关闭后不能再记账或改账。</span>
              <button className="btn btn-sm btn-danger" disabled={busy === 'close'} onClick={closeBook}>
                {busy === 'close' ? <span className="spinner-border spinner-border-sm" /> : '确认关闭'}
              </button>
              <button className="btn btn-sm btn-outline-secondary" onClick={() => setConfirmClose(false)}>取消</button>
            </div>
          ) : (
            <div className="settle__close-row">
              <button className="btn btn-sm btn-outline-secondary" onClick={() => setConfirmClose(true)}>
                <i className="fas fa-lock me-1" aria-hidden="true" />关闭账簿
              </button>
            </div>
          )
        )}
      </div>
    )
  }

  return (
    <div className="settle">
      <div className="settle__head">
        <span className="settle__title">结算</span>
        <span className="settle__meta">{txns.filter(t => t.status === 'confirmed').length} / {txns.length} 已结清</span>
      </div>

      {closed && (
        <div className="settle__closed">
          <i className="fas fa-lock me-1" aria-hidden="true" />
          账簿已关闭{closed && bill.closed_at ? ` · ${String(bill.closed_at).slice(0, 10)}` : ''}
        </div>
      )}

      <div className="settle__rows">
        {txns.map(t => {
          const key = `${t.from}:${t.to}`
          const canMark = !closed && t.status === 'open' && mine(t.from)
          const canConfirm = !closed && t.status === 'pending' && mine(t.to)
          return (
            <div key={key} className={`settle__row${t.status === 'confirmed' ? ' is-done' : ''}`}>
              <div className="settle__who">
                <span className="settle__from">{t.from}</span>
                <i className="fas fa-arrow-right settle__arrow" aria-hidden="true" />
                <span className="settle__to">{t.to}</span>
              </div>
              <strong className="settle__amount">${Number(t.amount).toFixed(2)}</strong>
              <div className="settle__act">
                {t.status === 'confirmed' ? (
                  <span className="settle__chip is-ok"><i className="fas fa-check me-1" aria-hidden="true" />已结清</span>
                ) : t.status === 'pending' ? (
                  <>
                    <span className="settle__chip is-wait">待对方确认</span>
                    {canConfirm && (
                      <button className="btn btn-sm btn-success" disabled={busy === `confirm:${t.from}:${t.to}`}
                        onClick={() => act('confirm', t)}>
                        {busy === `confirm:${t.from}:${t.to}` ? <span className="spinner-border spinner-border-sm" /> : '确认收到'}
                      </button>
                    )}
                  </>
                ) : (
                  <>
                    <span className="settle__chip">未结清</span>
                    {canMark && (
                      <button className="btn btn-sm btn-outline-primary" disabled={busy === `mark:${t.from}:${t.to}`}
                        onClick={() => act('mark', t)}>
                        {busy === `mark:${t.from}:${t.to}` ? <span className="spinner-border spinner-border-sm" /> : '我已付款'}
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>
          )
        })}
      </div>

      {isOwner && !closed && allConfirmed && (
        confirmClose ? (
          <div className="settle__close-row">
            <span className="small text-muted">关闭后不能再记账或改账。</span>
            <button className="btn btn-sm btn-danger" disabled={busy === 'close'} onClick={closeBook}>
              {busy === 'close' ? <span className="spinner-border spinner-border-sm" /> : '确认关闭'}
            </button>
            <button className="btn btn-sm btn-outline-secondary" onClick={() => setConfirmClose(false)}>取消</button>
          </div>
        ) : (
          <div className="settle__close-row">
            <button className="btn btn-sm btn-outline-secondary" onClick={() => setConfirmClose(true)}>
              <i className="fas fa-lock me-1" aria-hidden="true" />关闭账簿
            </button>
          </div>
        )
      )}
    </div>
  )
}
