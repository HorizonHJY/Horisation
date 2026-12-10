import React from 'react'
import { useNavigate } from 'react-router-dom'
import AddFriendButton from './AddFriendButton'
import { useAuth } from '../App'
import { useI18n } from '../i18n'

/* The access list on a bill or a trip: avatar, name, a link to the profile,
   and a one-tap friend request when the two are not connected yet. */
export default function MemberChips({ members, showToast, compact = false }) {
  const { user } = useAuth()
  const { t } = useI18n()
  const navigate = useNavigate()
  return (
    <div className="member-chips">
      {(members || []).map(m => {
        const isMe = m.username === user?.username
        return (
          <span key={m.username} className="member-chip">
            <button type="button" className="member-chip__main"
              onClick={() => navigate(`/u/${encodeURIComponent(m.username)}`)}
              title={t('bill.member.viewProfile')}>
              <img className="member-chip__avatar" src={m.avatar_url || '/avatars/fox.svg'} alt="" />
              {!compact && (
                <span>{m.display_name || t('common.member')}{m.is_owner ? ` · ${t('bill.member.owner')}` : ''}</span>
              )}
            </button>
            {!m.is_owner && !isMe && (
              <AddFriendButton username={m.username} compact
                className="member-chip__add" showToast={showToast} />
            )}
          </span>
        )
      })}
    </div>
  )
}
