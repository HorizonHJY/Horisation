import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useI18n } from '../i18n'
import { parseTs } from '../i18n/fmt'
import { NAV_ITEMS } from '../nav'

const OVER_MS = 24 * 3600 * 1000      // no game room is meant to last longer

/** The game an invite is for: its entry in the site map. */
export const invitedGame = data => NAV_ITEMS.find(i => i.card && i.card === data.game)

/** What tapping the card does now: a key under games.invite. Gomoku can be
 *  watched, so its room stays open to a friend who comes late. */
export function inviteState(d, game) {
  if (d.in_room) return 'back'
  if (d.status === 'open') return 'join'
  return game === 'gomoku' ? 'watch' : d.status
}

/** An invite into a game room, in a chat. The message says which room; how the
 *  room is now is asked when the card is shown and when the page is back in view. */
export default function GameInviteCard({ data, at }) {
  const { t } = useI18n()
  const game = invitedGame(data)
  const over = !game || Date.now() - parseTs(at) > OVER_MS
  const [state, setState] = useState('')        // '' until the server has answered

  useEffect(() => {
    if (over) return undefined
    let live = true
    const read = async () => {
      if (document.visibilityState !== 'visible') return
      const d = await api.get(`/api/game-invites/${data.game}/${encodeURIComponent(data.room)}`)
      if (!live) return
      if (d.ok) setState(inviteState(d, data.game))
      else if (d.code === 'ROOM_NOT_FOUND') setState('gone')
      else setState(s => s || 'join')           // no answer: let the room itself say
    }
    read()
    document.addEventListener('visibilitychange', read)
    return () => { live = false; document.removeEventListener('visibilitychange', read) }
  }, [over, data.game, data.room])

  const now = over ? 'gone' : state
  const open = ['join', 'back', 'watch'].includes(now)
  const body = (
    <>
      {game && <img src={`/fun/${data.game}.webp?v=2`} alt="" draggable="false" />}
      <span className="invite-card__text">
        <b>{t(game?.label || 'games.invite.title')}</b>
        {data.game !== 'gomoku' && <small>{data.room}</small>}
      </span>
      <span className="invite-card__act">{now && t(`games.invite.${now}`)}</span>
    </>
  )
  return open
    ? <Link className="invite-card" to={`${game.to}?room=${encodeURIComponent(data.room)}`}>{body}</Link>
    : <div className={`invite-card${now ? ' is-over' : ''}`}>{body}</div>
}
