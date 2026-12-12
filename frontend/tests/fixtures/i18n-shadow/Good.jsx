// FIXTURE for tests/i18n-shadow-check.mjs — never imported by the app.
// Same imports, no shadow: the callback has its own name, the words `pick`
// and `errText` appear only in comments, strings and as calls.
import React, { useCallback, useState } from 'react'
import { useI18n, pick, errText } from '../i18n'

export default function Good() {
  const { t, lang } = useI18n()
  const [slots, setSlots] = useState([])
  const picked = 0 // not a shadow: different identifier
  const takeCard = useCallback((card) => {
    setSlots(prev => [...prev, card])
  }, [])
  // const pick = would be a shadow, but this is a comment.
  const label = `pick ${'const errText = also a string'}`
  return (
    <div onClick={() => takeCard({ id: picked })}>
      {label} {t('x')} {pick(slots[0], lang)} {errText(null, t)}
    </div>
  )
}
