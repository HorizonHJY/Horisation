import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import { useAuth } from '../App'
import { useI18n } from '../i18n'
import Modal from './Modal'
import { announcementText, useAnnouncements } from './AnnouncementsProvider'

export default function AnnouncementBanner() {
  const { user } = useAuth()
  const { lang, t } = useI18n()
  const { rows, dismiss } = useAnnouncements()
  const [opened, setOpened] = useState(null)
  if (!user) return null
  const row = rows.find(row => row.unread)
  const full = rows.find(row => row.id === opened)
  return <>
    {row && <section className={`ann-banner ann-banner--${row.tone}`} data-testid="announcement-banner" aria-label={t('announcements.heading')}>
      <i className={`fas ${row.tone === 'warning' ? 'fa-exclamation-triangle' : 'fa-info-circle'}`} aria-hidden="true" />
      <span className="ann-banner-title">{announcementText(row, 'title', lang)}</span>
      <span className="ann-banner-body">{announcementText(row, 'body', lang)}</span>
      <button type="button" onClick={() => setOpened(row.id)}>{t('announcements.more')}</button>
      <button type="button" onClick={dismiss}>{t('announcements.dismiss')}</button>
    </section>}
    {full && <Modal title={announcementText(full, 'title', lang)} onClose={() => setOpened(null)}>
      {({ titleId }) => <>
        <div className="modal-header">
          <h5 id={titleId} className="modal-title ann-text">{announcementText(full, 'title', lang)}</h5>
          <button type="button" className="btn-close" aria-label={t('common.close')} onClick={() => setOpened(null)} />
        </div>
        <div className="modal-body ann-text">{announcementText(full, 'body', lang)}</div>
        {full.link && <div className="modal-footer"><Link className="btn btn-primary" to={full.link} onClick={() => setOpened(null)}>{t('announcements.openLink')}</Link></div>}
      </>}
    </Modal>}
  </>
}
