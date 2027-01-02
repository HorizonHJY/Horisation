import React from 'react'
import { useI18n } from '../i18n'
import { parseTs } from '../i18n/fmt'
import { NAV_ITEMS } from '../nav'
import InviteCard, { useInviteState } from './InviteCard'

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

/** An invite into a game room, in a chat. The message says which room. */
export default function GameInviteCard({ data, at }) {
  const { t } = useI18n()
  const game = invitedGame(data)
  const over = !game || Date.now() - parseTs(at) > OVER_MS
  const room = encodeURIComponent(data.room)
  const state = useInviteState(!over && `/api/game-invites/${data.game}/${room}`,
    d => inviteState(d, data.game), 'ROOM_NOT_FOUND')
  const now = over ? 'gone' : state
  return (
    <InviteCard to={['join', 'back', 'watch'].includes(now) ? `${game.to}?room=${room}` : null}
                art={game && <img src={`/fun/${data.game}.webp?v=2`} alt="" draggable="false" />}
                title={t(game?.label || 'games.invite.title')}
                sub={data.game !== 'gomoku' && <small>{data.room}</small>}
                act={now && t(`games.invite.${now}`)} />
  )
}
