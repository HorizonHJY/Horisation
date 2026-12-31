import React from 'react'
import { useAuth } from '../App'
import { useI18n } from '../i18n'
import { TabBar } from './ModuleShell'

/* The two halves of Travel: my own trips, and the guides people published. */
export default function TravelTabs() {
  const { t } = useI18n()
  const { requireAuth } = useAuth()
  return <TabBar label={t('nav.travel')} tabs={[
    { key: 'mine', to: '/travel', end: true, icon: 'fa-route', label: t('travel.myPlans'),
      onClick: e => { if (!requireAuth(null, '/travel')) e.preventDefault() } },
    { key: 'guides', to: '/travel/guides', icon: 'fa-globe', label: t('travel.guides.tab') },
  ]} />
}
