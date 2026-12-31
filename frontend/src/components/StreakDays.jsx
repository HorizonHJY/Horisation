import React from 'react'
import { useI18n } from '../i18n'

/** The seven days of a round, with a small card on the days that win one. */
export default function StreakDays({ step, rewardDays }) {
  const { t } = useI18n()
  const label = [step > 0 && t('tarot.faces.stepAria', { n: step }), t('tarot.faces.short')].filter(Boolean).join(' · ')
  return (
    <ol className="face-streak__days" aria-label={label}>
      {[1, 2, 3, 4, 5, 6, 7].map(d => (
        <li key={d} className={`face-streak__day${d <= step ? ' is-on' : ''}${rewardDays.includes(d) ? ' is-reward' : ''}`}>
          <span className="face-streak__mark" aria-hidden="true">
            {d <= step && <i className="fas fa-check" />}
          </span>
          {t('tarot.faces.day', { n: d })}
        </li>
      ))}
    </ol>
  )
}
