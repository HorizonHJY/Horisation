import React, { useState } from 'react'
import { createPortal } from 'react-dom'
import { UserPlus } from 'lucide-react'
import { api } from '../api'
import { errText, useI18n } from '../i18n'
import FriendPickList from './FriendPickList'
import Modal from './Modal'
import { Toast, useToast } from './ModuleShell'

const MAX_TO = 12      // friends in one request, as in chat_invites.py

/** The one "invite friends" button. The server writes the card into each
 *  friend's chat. `people` are the usernames already in, `seats` how many the
 *  place takes. A game room gives `game` (the card key in nav.js) and `room`;
 *  anything else gives the `url` of its own route. */
export default function InviteFriends({ game, room, url = '/api/game-invites', people, seats = Infinity, className }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [toast, show] = useToast()
  const free = Math.min(seats - people.length, MAX_TO)
  const title = t('games.invite.title')

  const send = async (friends) => {
    setBusy(true); setError('')
    const d = await api.post(url, { game, room, to: friends.map(f => f.username) })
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
