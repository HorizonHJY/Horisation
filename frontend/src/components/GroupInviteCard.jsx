import React, { useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import { Avatar } from './ChatParts'
import InviteCard, { useInviteState } from './InviteCard'

/** What tapping the card does now: a key under groups.invite. */
export const groupInviteState = d => (d.joined ? 'open' : d.full ? 'full' : 'join')

/** An invite into a group, in a chat. Saying yes is the tap itself, never an
 *  address: a link must not be able to put anyone in a group. */
export default function GroupInviteCard({ data, onOpen, flash }) {
  const { t, fmt } = useI18n()
  const [group, setGroup] = useState(data)       // its name when sent, until the group answers
  const [busy, setBusy] = useState(false)
  const [tries, setTries] = useState(0)
  const url = `/api/groups/${encodeURIComponent(data.group)}`
  const now = useInviteState(`${url}/invites`, d => { setGroup(d); return groupInviteState(d) }, 'GROUP_NOT_FOUND', tries)

  const join = async () => {
    setBusy(true)
    const d = await api.post(`${url}/join`, { invited: true })
    setBusy(false)
    setTries(n => n + 1)                         // the card says what became of it
    if (d.ok) onOpen(data.group)
    else flash(t('groups.actionFailed'), 'danger')
  }

  return (
    <InviteCard onTap={{ join, open: () => onOpen(data.group) }[now]} busy={busy}
                art={<span className="invite-card__icon"><Avatar square size={44} avatar={group.cover_url} /></span>}
                title={group.name}
                sub={<small>{group.member_count ? t('groups.peopleCount', { count: group.member_count, n: fmt.number(group.member_count) }) : t('friends.chats.groupsSection')}</small>}
                act={now && t(`groups.invite.${now}`)} />
  )
}
