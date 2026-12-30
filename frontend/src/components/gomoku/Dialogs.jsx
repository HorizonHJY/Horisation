import React from 'react'
import { useI18n } from '../../i18n'
import { clock, outcome } from '../../lib/gomoku'
import Modal from '../Modal'
import Clock from './Clock'
import { Rank, signed } from './Rank'
import { StoneIcon } from './Stone'

const LEAVES = Array.from({ length: 14 }, (_, i) => i)

/** The three seconds in which leaving can still be called off. */
export function LeaveDialog({ room, onStay }) {
  const { t } = useI18n()
  return (
    <Modal onClose={onStay} title={t('games.gomoku.online.leaveTitle')} className="gk-dialog gk-dialog--leave" backdropClassName="gk-backdrop" dismissOnBackdrop={false} scrollable={false}>
      {({ titleId }) => (
        <div className="gk-paper">
          <Clock ms={room.leave.ms} at={room.at} running down every={80}>
            {ms => (
              <div className="gk-count" role="timer">
                <svg viewBox="0 0 100 100" aria-hidden="true">
                  <circle cx="50" cy="50" r="44" />
                  <circle className="gk-count__left" cx="50" cy="50" r="44" pathLength="100" strokeDasharray={`${Math.min(100, ms / 30)} 100`} />
                </svg>
                <span className="tnum" data-countdown>{Math.ceil(ms / 1000)}</span>
              </div>
            )}
          </Clock>
          <h2 id={titleId} className="gk-paper__title">{t('games.gomoku.online.leaveTitle')}</h2>
          <p className="gk-paper__text">{t('games.gomoku.online.leaveText')}</p>
          <button type="button" className="gk-btn gk-btn--main gk-btn--wide" onClick={onStay}>{t('games.gomoku.online.stay')}</button>
        </div>
      )}
    </Modal>
  )
}

/** Who won, how, how long it took, and what next. */
export function ResultDialog({ room, me, nameOf, canRematch, nextColor, busy, onRematch, onStay, onLobby }) {
  const { t } = useI18n()
  const { result } = room
  const mine = result.points?.[me] !== undefined && room.people[me]
  const kind = outcome(result, me)
  const neutral = kind === 'watch'
  const title = neutral ? t('games.gomoku.online.winsName', { name: nameOf(result.winner) }) : t(`games.gomoku.online.result.${kind}`)
  const why = t(`games.gomoku.online.reason.${result.reason}${result.winner ? '' : '_nobody'}`, { winner: nameOf(result.winner), loser: nameOf(result.loser) })
  const playing = [me, room.host, room.player2].includes(me) && (room.host === me || room.player2 === me)
  return (
    <Modal onClose={onStay} title={title} className={`gk-dialog gk-dialog--result is-${kind}`} backdropClassName="gk-backdrop" scrollable>
      {({ titleId }) => (
        <div className="gk-paper" data-result={kind} data-reason={result.reason}>
          {kind === 'win' && <div className="gk-leaves" aria-hidden="true">{LEAVES.map(i => <i key={i} style={{ '--i': i }} />)}</div>}
          <div className="gk-seal" aria-hidden="true"><span>{t(`games.gomoku.online.seal.${kind}`)}</span></div>
          <h2 id={titleId} className="gk-paper__title">{title}</h2>
          <p className="gk-paper__text">{why}</p>
          <dl className="gk-tally">
            {['black', 'white'].map(color => (
              <div key={color} className={result.winner && result[color] === result.winner ? 'is-winner' : ''}>
                <dt>
                  <StoneIcon color={color} size={24} /><span>{nameOf(result[color])}</span>
                  {result.points && <b className={`gk-gain tnum${result.points[result[color]] ? '' : ' is-zero'}`} data-gain={color}>{signed(result.points[result[color]])}</b>}
                </dt>
                <dd className="tnum">{clock(result.used[color])}<small>{t('games.gomoku.online.thinkingTime')}</small></dd>
              </div>
            ))}
            <div className="gk-tally__moves"><dt>{t('games.gomoku.online.moveTotal')}</dt><dd className="tnum">{result.moves}</dd></div>
            {mine && <div data-testid="my-points"><dt><Rank person={mine} size={24} /></dt><dd className="tnum">{t('games.gomoku.online.points', { n: mine.points })}</dd></div>}
            {room.mode === 'ranked' && !result.points && <div><dt>{t('games.gomoku.online.mode.ranked')}</dt><dd>{t('games.gomoku.online.noPoints')}</dd></div>}
          </dl>
          <div className="gk-paper__actions">
            {canRematch && <button type="button" className="gk-btn gk-btn--main gk-btn--wide" onClick={onRematch} disabled={busy}>{t('games.gomoku.online.rematch')}</button>}
            {playing && !canRematch && <button type="button" className="gk-btn gk-btn--main gk-btn--wide" onClick={onStay}>{t('games.gomoku.online.stayInRoom')}</button>}
            <button type="button" className="gk-btn gk-btn--wide" onClick={onLobby}>{t('games.gomoku.online.toLobby')}</button>
          </div>
          {canRematch && <p className="gk-paper__note">{t('games.gomoku.online.nextColor', { color: t(`games.gomoku.${nextColor}`) })}</p>}
        </div>
      )}
    </Modal>
  )
}
