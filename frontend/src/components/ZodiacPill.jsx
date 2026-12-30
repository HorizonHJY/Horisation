import React from 'react'
import { useI18n } from '../i18n'

/** The zodiac pill next to the level badge, on My Profile and a public page.
 *  The server derives it from the birthday; the badge is all a visitor ever
 *  sees of that date. Renders nothing when there is no birthday. */
export default function ZodiacPill({ zodiac, small, onRemove }) {
  const { t, lang } = useI18n()
  if (!zodiac) return null
  // Only the symbol shows; the name stays for hover and screen readers.
  const name = lang === 'zh' ? (zodiac.name_zh || zodiac.name) : (zodiac.name || zodiac.name_zh)
  return (
    <span className={'zodiac-pill' + (small ? ' zodiac-pill--sm' : '')} title={name}>
      <span className='zodiac-pill__sym' role='img' aria-label={name}>{zodiac.symbol}</span>
      {onRemove && (
        <button type='button' className='zodiac-pill__x' onClick={onRemove}
                aria-label={t('profile.badges.hideZodiac')} title={t('profile.badges.hideZodiac')}>
          <i className='fas fa-xmark' aria-hidden='true' />
        </button>
      )}
    </span>
  )
}
