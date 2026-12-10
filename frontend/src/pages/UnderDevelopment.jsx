import React from 'react'
import { useNavigate } from 'react-router-dom'
import { useI18n } from '../i18n'

export default function UnderDevelopment() {
  const navigate = useNavigate()
  const { t } = useI18n()
  return (
    <div className="under-dev-page">
      <div className="under-dev-icon">
        <i className="fas fa-hard-hat" />
      </div>
      <h2 className="fw-bold mb-2">{t('shell.underDevTitle')}</h2>
      <p className="text-muted mb-4" style={{ maxWidth: 400 }}>
        {t('shell.underDevBody')}
      </p>
      <button className="btn btn-primary" onClick={() => navigate('/home')}>
        <i className="fas fa-home me-2" />{t('shell.backHome')}
      </button>
    </div>
  )
}
