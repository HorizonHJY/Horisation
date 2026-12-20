import React from 'react'
import { useI18n } from '../../i18n'
export default function FriendFarmList({ friends, busy, onVisit }) {
  const { t } = useI18n()
  const sorted = [...friends].sort((a, b) => Number(b.has_ripe) - Number(a.has_ripe))
  return <section><h2>{t('farm.tabs.friends')}</h2>{!sorted.length && <p className="farm-empty">{t('farm.emptyFriends')}</p>}
    {sorted.map(friend => <div className="farm-row" key={friend.username}>
      {friend.avatar_url && <img className="farm-avatar" src={friend.avatar_url} alt="" />}
      <div className="farm-row-copy"><h3>{friend.display_name?.trim() || t('common.member')}</h3><p>{friend.has_ripe ? t('farm.friendRipe', { n: friend.ripe_count, count: friend.ripe_count }) : t('farm.friendGrowing')}</p></div>
      <button disabled={busy} onClick={() => onVisit(friend.username)}>{t('farm.visit')}</button>
    </div>)}
  </section>
}
