import React, { useEffect } from 'react'
import { useI18n } from '../../i18n'
import LoadState, { useLoad } from '../LoadState'
import { Avatar } from './PlayerBar'
import { Rank, RankStone } from './Rank'

/** Who has the most points: my own card, then everyone with a game that counted. */
export default function Leaderboard({ user }) {
  const { t } = useI18n()
  const board = useLoad(d => d)
  const { load } = board
  useEffect(() => { load('/api/game/leaderboard') }, [load])
  if (!board.data) return <LoadState of={board} />

  const { rows, me } = board.data
  const nameOf = p => p.display_name || t('common.member')
  const record = p => t('games.gomoku.online.record', { wins: p.wins, losses: p.losses })
  return (
    <div className="gk-ranks">
      <section className="gk-mine" data-testid="my-rank">
        <RankStone rank={me.rank} size={64} />
        <div>
          <h2>{t(`games.gomoku.online.rank.${me.rank}`)}</h2>
          <p>{[me.place ? t('games.gomoku.online.place', { n: me.place }) : t('games.gomoku.online.noPlace'), me.place && record(me)].filter(Boolean).join(' · ')}</p>
        </div>
        <strong className="tnum">{t('games.gomoku.online.points', { n: me.points })}</strong>
      </section>
      {rows.length > 0 && (
        <ol className="gk-board-list">
          {rows.map(p => (
            <li key={p.username} className={`${p.place <= 3 ? 'is-top' : ''} ${p.username === user.username ? 'is-me' : ''}`.trim()} data-place={p.place}>
              <span className="gk-board-list__place tnum">{p.place}</span>
              <Avatar person={p} name={nameOf(p)} />
              <div className="gk-board-list__who">
                <span>{nameOf(p)}</span>
                <Rank person={p} />
              </div>
              <div className="gk-board-list__score tnum">
                <strong>{p.points}</strong>
                <span>{record(p)}</span>
              </div>
            </li>
          ))}
        </ol>
      )}
    </div>
  )
}
