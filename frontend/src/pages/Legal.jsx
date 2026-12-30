import React from 'react'
import { useNavigate } from 'react-router-dom'
import { PageHead } from '../components/PageShell'
import LegalLinks, { LegalText } from '../components/LegalText'
import { useAuth } from '../App'
import { useI18n, usePageTitle } from '../i18n'
import { pageIcon } from '../nav'

/* /terms and /privacy: open to everyone, signed in or not. */
export default function Legal({ doc }) {
  const { t } = useI18n()
  const { user } = useAuth()
  const navigate = useNavigate()
  usePageTitle(`legal.${doc}`)
  return (
    <div className="page-shell page-shell--narrow legal-page">
      {doc === 'terms'
        ? <PageHead title={t('legal.terms')} icon={pageIcon('/terms')} />
        : <PageHead title={t('legal.privacy')} icon={pageIcon('/privacy')} />}
      <LegalText doc={doc} />
      {user?.needs_terms && (
        <button type="button" className="btn btn-primary mt-2" data-legal-continue onClick={() => navigate('/home')}>
          {t('legal.gate.back')}
        </button>
      )}
      <LegalLinks className="mt-4" />
    </div>
  )
}
