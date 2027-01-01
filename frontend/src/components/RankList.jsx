import React from 'react'
import { useI18n } from '../i18n'
import SellerAvatar from './SellerAvatar'
import './RankList.css'

/** A leaderboard. A row is { username, display_name, avatar_url, place, … };
 *  `me` is my username. `score(row)` gives the figure and, if there is one, the
 *  line under it; `under(row)` goes below the name. A page with its own world
 *  passes its `face` and sets the --rank-* colours. */
export default function RankList({ rows, me, score, under, face = (p, name) => <SellerAvatar username={p.username} displayName={name} avatarUrl={p.avatar_url} size={40} /> }) {
  const { t } = useI18n()
  return (
    <ol className="rank-list">
      {rows.map(p => {
        const name = p.display_name || t('common.member'), [figure, line] = [score(p)].flat()
        return (
          <li key={p.username} className={`${p.place <= 3 ? 'is-top' : ''} ${p.username === me ? 'is-me' : ''}`.trim()} data-place={p.place}>
            <span className="rank-list__place tnum">{p.place}</span>
            {face(p, name)}
            <div className="rank-list__who">
              <span>{name}</span>
              {under?.(p)}
            </div>
            <div className="rank-list__score tnum">
              <strong>{figure}</strong>
              {line && <span>{line}</span>}
            </div>
          </li>
        )
      })}
    </ol>
  )
}
