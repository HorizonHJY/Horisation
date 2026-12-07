import React from 'react'

/** The zodiac pill next to the level badge, on My Profile and a public page.
 *  The server derives it from the birthday; the badge is all a visitor ever
 *  sees of that date. Renders nothing when there is no birthday. */
export default function ZodiacPill({ zodiac, small, onRemove }) {
  if (!zodiac) return null
  return (
    <span className={'zodiac-pill' + (small ? ' zodiac-pill--sm' : '')} title={zodiac.name_zh}>
      <span className='zodiac-pill__sym' aria-hidden='true'>{zodiac.symbol}</span>{zodiac.name}
      {onRemove && (
        <button type='button' className='zodiac-pill__x' onClick={onRemove}
                aria-label='Hide zodiac badge' title='Hide zodiac badge'>
          <i className='fas fa-xmark' aria-hidden='true' />
        </button>
      )}
    </span>
  )
}
