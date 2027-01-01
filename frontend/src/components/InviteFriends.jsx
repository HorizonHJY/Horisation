import React, { useState } from 'react'
import { createPortal } from 'react-dom'
import { UserPlus } from 'lucide-react'
import { api } from '../api'
import { errText, useI18n } from '../i18n'
import FriendPickList from './FriendPickList'
import Modal from './Modal'
import { Toast, useToast } from './ModuleShell'

/** The one "invite friends" button of every game room. `game` is the card key
 *  in nav.js, `people` the usernames already in the room, `seats` how many it
 *  takes. The server writes the card into each friend's chat. */
export default function InviteFriends({ game, room, people, seats, className }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [toast, show] = useToast()
  const free = seats - people.length
  const title = t('games.invite.title')

  const send = async (friends) => {
    setBusy(true); setError('')
    const d = await api.post('/api/game-invites', { game, room, to: friends.map(f => f.username) })
    setBusy(false)
    if (!d.ok) { setError(errText(d, t)); return }
    setOpen(false)
    show(t('games.invite.sent'))
  }

  return (
    <>
      {free > 0 && (
        <button type="button" className={className} data-act="invite" onClick={() => { setError(''); setOpen(true) }}>
          <UserPlus size={15} strokeWidth={1.75} aria-hidden="true" /> {title}
        </button>
      )}
      {createPortal(
        <>
          {open && (
            <Modal onClose={() => setOpen(false)} title={title} className="invite-dialog">
              {({ titleId }) => (
                <>
                  <h2 id={titleId}>{title}</h2>
                  <FriendPickList single={free === 1} max={free} taken={people} busy={busy} action={t('games.invite.send')}
                                  emptyText={t('games.invite.none')} onAdd={send} onClose={() => setOpen(false)} />
                  {error && <p className="bill-friends__refused" role="alert">{error}</p>}
                </>
              )}
            </Modal>
          )}
          <Toast toast={toast} />
        </>, document.body)}
    </>
  )
}
