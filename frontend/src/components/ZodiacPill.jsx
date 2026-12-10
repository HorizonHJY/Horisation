import React from 'react'
import { useI18n } from '../i18n'

/** The zodiac pill next to the level badge, on My Profile and a public page.
 *  The server derives it from the birthday; the badge is all a visitor ever
 *  sees of that date. Renders nothing when there is no birthday. */
export default function ZodiacPill({ zodiac, small, onRemove }) {
  const { t, lang } = useI18n()
  if (!zodiac) return null
  // The server sends both names; show the one for the current language and
  // keep the other as the hover title.
  const name = lang === 'zh' ? (zodiac.name_zh || zodiac.name) : (zodiac.name || zodiac.name_zh)
  const other = lang === 'zh' ? zodiac.name : zodiac.name_zh
  return (
    <span className={'zodiac-pill' + (small ? ' zodiac-pill--sm' : '')} title={other}>
      <span className='zodiac-pill__sym' aria-hidden='true'>{zodiac.symbol}</span>{name}
      {onRemove && (
        <button type='button' className='zodiac-pill__x' onClick={onRemove}
                aria-label={t('profile.badges.hideZodiac')} title={t('profile.badges.hideZodiac')}>
          <i className='fas fa-xmark' aria-hidden='true' />
        </button>
      )}
    </span>
  )
}
