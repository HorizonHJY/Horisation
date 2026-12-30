import React, { useState } from 'react'
import { api } from '../api'
import { errText, pick, useI18n } from '../i18n'
import FriendPickList from './FriendPickList'
import Modal from './Modal'

/** Give one spare card to one friend. `spare` is the id of that copy, so a
 *  request sent twice still gives one card. */
export default function GiveFace({ face, spare, onGiven, onClose }) {
  const { t, lang } = useI18n()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [given, setGiven] = useState('')      // the friend's name, once it is theirs
  const name = pick(face, lang, 'name')
  const title = given ? t('tarot.faces.given', { who: given }) : t('tarot.faces.giveTitle', { name })

  const give = async ([friend]) => {
    if (busy) return
    setBusy(true); setError('')
    const d = await api.post(`/api/tarot/spares/${spare}/give`, { to: friend.username })
    setBusy(false)
    if (d.ok) setGiven(friend.remark || friend.name)
    else setError(errText(d, t))
    if (d.ok || d.code === 'SPARE_GONE') onGiven?.()      // the deck behind is out of date
  }

  return (
    <Modal onClose={onClose} title={title} className="face-dialog">
      {({ titleId }) => (
        <div className={`face-picker face-give${given ? ' is-given' : ''}`}>
          <img className="face-give__card" src={`/tarot/${face.upgraded_img}`} alt={name} draggable="false" />
          <h2 className="face-dialog__title" id={titleId} aria-live="polite">{title}</h2>
          {given
            ? <button type="button" className="btn btn-primary" autoFocus onClick={onClose}>{t('common.done')}</button>
            : <FriendPickList single busy={busy} action={t('tarot.faces.giveIt')} emptyText={t('tarot.faces.giveNone')}
                              onAdd={give} onClose={onClose} />}
          {error && <p className="face-picker__note" role="alert">{error}</p>}
        </div>
      )}
    </Modal>
  )
}
