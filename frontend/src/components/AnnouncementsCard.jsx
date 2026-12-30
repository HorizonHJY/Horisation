import React from 'react'
import { Link } from 'react-router-dom'
import { useI18n } from '../i18n'
import HomeCard from './HomeCard'
import { announcementText, useAnnouncements } from './AnnouncementsProvider'

export default function AnnouncementsCard() {
  const { t, lang, fmt } = useI18n()
  const { rows } = useAnnouncements()
  if (!rows.length) return null
  return <HomeCard art="horn" title={t('announcements.heading')} data-testid="announcements-card">
    <div className="home-branch">
      {rows.map(row => <details key={row.id} className="ann-details">
        <summary>
          {row.unread && <span className="ann-unread" role="img" aria-label={t('announcements.unread')} />}
          <span className="ann-text">{announcementText(row, 'title', lang)}</span>
          <span className="ann-date">{fmt.date(row.created_at)}</span>
          <i className="fas fa-chevron-down" aria-hidden="true" />
        </summary>
        <p className="ann-text">{announcementText(row, 'body', lang)}</p>
        {row.link && <Link className="btn btn-sm btn-outline-primary" to={row.link}>{t('announcements.openLink')}</Link>}
      </details>)}
    </div>
  </HomeCard>
}
