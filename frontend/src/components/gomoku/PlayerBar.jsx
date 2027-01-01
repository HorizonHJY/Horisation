import React from 'react'
import { Crown, UserPlus, WifiOff } from 'lucide-react'
import { useI18n } from '../../i18n'
import { clock } from '../../lib/gomoku'
import { COMPUTER } from '../../lib/gomokuLocal'
import AddFriendButton from '../AddFriendButton'
import Clock from './Clock'
import { Rank } from './Rank'
import { Bowl, StoneIcon } from './Stone'

export function Avatar({ person, name, size = 40 }) {
  return person?.avatar_url
    ? <img className="gk-avatar" src={person.avatar_url} alt="" width={size} height={size} />
    : <span className="gk-avatar gk-avatar--letter" style={{ width: size, height: size }} aria-hidden="true">{(name || '?')[0].toUpperCase()}</span>
}

/** One side of the table: bowl, face, name with its stone, state, clocks. */
export default function PlayerBar({ room, side, name, isMe, place, onKick }) {
  const { t } = useI18n()
  const { username, color } = side
  const playing = room.status === 'playing'
  const myTurn = playing && room.turn === username
  const away = username && room.away[username]
  const running = myTurn && !room.frozen
  const used = (room.status === 'finished' && room.result ? room.result.used : room.used)[color]

  let status = null
  if (!username) status = t('games.gomoku.online.seatOpen')
  else if (away !== undefined) {
    status = (
      <Clock ms={away} at={room.at} running down every={500}>
        {ms => t('games.gomoku.online.awayFor', { time: clock(ms + 999) })}
      </Clock>
    )
  } else if (playing && room.frozen) status = t('games.gomoku.online.paused')
  else if (playing) status = myTurn ? t(isMe ? 'games.gomoku.online.yourTurn' : 'games.gomoku.online.thinking') : t('games.gomoku.online.waitingTurn')
  else if (room.ready.includes(username)) status = t('games.gomoku.online.ready')
  else status = t('games.gomoku.online.notReady')
  const tone = !username ? 'empty' : away !== undefined ? 'away' : running ? 'turn' : !playing && room.ready.includes(username) ? 'ready' : 'idle'

  return (
    <section className={`gk-player gk-player--${place} is-${tone}`} data-place={place} data-color={color} data-tone={tone}
      aria-label={username ? `${name}, ${t(`games.gomoku.${color}`)}` : t('games.gomoku.online.seatOpen')}>
      <Bowl color={color} />
      {username ? <Avatar person={room.people[username]} name={name} /> : <span className="gk-avatar gk-avatar--empty" aria-hidden="true"><UserPlus size={18} /></span>}
      <div className="gk-player__who">
        <div className="gk-player__name">
          <StoneIcon color={color} size={22} />
          <span className="gk-player__text">{username ? name : t('games.gomoku.online.seatOpenShort')}</span>
          {isMe && <span className="gk-player__me">{t('games.gomoku.online.me')}</span>}
          {room.host === username && username && username !== COMPUTER && <Crown size={14} className="gk-player__host" aria-label={t('games.gomoku.online.host')} />}
        </div>
        <div className="gk-player__status">
          <Rank person={room.people[username]} />
          {tone === 'away' && <WifiOff size={13} aria-hidden="true" />}
          {tone === 'turn' && <span className="gk-pulse" aria-hidden="true" />}
          {status}
        </div>
      </div>
      {!isMe && !playing && username && username !== COMPUTER && (
        <AddFriendButton quiet compact className="gk-btn gk-btn--quiet gk-btn--small" username={username} name={name} />
      )}
      {onKick && <button type="button" className="gk-btn gk-btn--quiet gk-btn--small" onClick={onKick}>{t('games.gomoku.online.kick')}</button>}
      {username && (playing || room.status === 'finished') && (
        <div className="gk-player__clocks tnum">
          <Clock ms={myTurn ? room.turn_ms : 0} at={room.at} running={running}>
            {ms => (
              <>
                <span className="gk-player__now" data-clock="turn">{myTurn ? clock(ms) : '–:––'}</span>
                <span className="gk-player__total">{t('games.gomoku.online.total', { time: clock(used + ms) })}</span>
              </>
            )}
          </Clock>
        </div>
      )}
    </section>
  )
}
