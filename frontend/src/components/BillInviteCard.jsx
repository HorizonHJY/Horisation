import React from 'react'
import { Receipt } from 'lucide-react'
import { useI18n } from '../i18n'
import InviteCard, { useInviteState } from './InviteCard'

/** What tapping the card does now: a key under bill.invite. Someone on the bill
 *  can open it even when it is closed; nobody joins a closed one. */
export const billInviteState = d => (d.joined ? 'open' : d.closed ? 'closed' : 'join')

/** An invite onto a bill, in a chat: its name, never an amount. Joining from
 *  here also puts the friend on the split (BillSplit.jsx reads the address). */
export default function BillInviteCard({ data }) {
  const { t } = useI18n()
  const bill = encodeURIComponent(data.bill)
  const now = useInviteState(`/api/bill/bills/${bill}/invites`, billInviteState, 'BILL_NOT_FOUND')
  return (
    <InviteCard to={{ join: `/bill-split?join=${bill}&split=1`, open: `/bill-split?join=${bill}&open=1` }[now]}
                art={<span className="invite-card__icon"><Receipt size={22} strokeWidth={1.75} aria-hidden="true" /></span>}
                title={data.name} sub={<small>{t('nav.billSplit')}</small>}
                act={now && t(`bill.invite.${now}`)} />
  )
}
