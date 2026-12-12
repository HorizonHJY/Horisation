// FIXTURE for tests/i18n-shadow-check.mjs — never imported by the app.
// This is the shape of the real regression (Tarot.jsx, db58b79): the page
// imports `pick` from ../i18n and later declares a callback with the same
// name, so `pick(pos, lang)` in JSX ran the card-taking callback.
import React, { useCallback, useState } from 'react'
import { useI18n, pick, errText as errorText } from '../i18n'

export default function Bad() {
  const { t, lang } = useI18n()
  const [slots, setSlots] = useState([])

  // The shadow: a local `pick` on top of the imported helper.
  const pick = useCallback((card) => {
    setSlots(prev => [...prev, card])
  }, [])

  // A renamed import shadowed through destructuring.
  const { errorText } = { errorText: () => 'x' }

  return (
    <div onClick={() => pick({ id: 1 })}>
      {/* const pick inside a comment must not count */}
      {'const pick = in a string must not count'}
      {t('x')} {pick(slots[0], lang)} {errorText(null, t)}
    </div>
  )
}
