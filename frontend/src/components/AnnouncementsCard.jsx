import React from 'react'
import { Link } from 'react-router-dom'
import { useI18n } from '../i18n'
import { announcementText, useAnnouncements } from './AnnouncementsProvider'

export default function AnnouncementsCard() {
  const { t, lang, fmt } = useI18n()
  const { rows } = useAnnouncements()
  if (!rows.length) return null
  return <section className="card mb-4 announcements-card" data-testid="announcements-card">
    <div className="card-header"><h5 className="mb-0">{t('announcements.heading')}</h5></div>
    <div className="card-body">
      {rows.map(row => <details key={row.id} className="ann-details">
        <summary>
          {row.unread && <span className="ann-unread" role="img" aria-label={t('announcements.unread')} />}
          <span className="ann-text">{announcementText(row, 'title', lang)}</span>
          <span className="small text-muted ms-2">{fmt.date(row.created_at)}</span>
        </summary>
        <p className="ann-text mt-2">{announcementText(row, 'body', lang)}</p>
        {row.link && <Link className="btn btn-sm btn-outline-primary" to={row.link}>{t('announcements.openLink')}</Link>}
      </details>)}
    </div>
  </section>
}
