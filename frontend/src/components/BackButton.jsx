import React, { useEffect, useSyncExternalStore } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { ChevronLeft } from 'lucide-react'
import { parentOf } from '../lib/navDock'
import { useI18n } from '../i18n'

/**
 * The phone's one back button, at the left end of the top bar: a round arrow
 * on every page that sits under another one (`parentOf`), nothing elsewhere.
 * A desktop has the sidebar and gets none.
 */

// A view that has no address of its own (an open trip) says how to leave it.
let held = null
const listeners = new Set()
const hold = (next) => { held = next; listeners.forEach(f => f()) }
const subscribe = (f) => { listeners.add(f); return () => listeners.delete(f) }

/** While the caller is mounted the back button runs `onBack`. */
export function usePageBack(onBack, label) {
  useEffect(() => {
    hold({ onBack, label })
    return () => hold(null)
  }, [])   // eslint-disable-line react-hooks/exhaustive-deps
}

export default function BackButton() {
  const { t } = useI18n()
  const navigate = useNavigate()
  const { pathname, key } = useLocation()
  const own = useSyncExternalStore(subscribe, () => held)
  const parent = own || parentOf(pathname)
  if (!parent) return null

  // A public profile has no page above it: it goes back to where you came
  // from, and Home when it is the first page of the visit.
  const go = parent.onBack
    || (() => (parent.previous && key !== 'default' ? navigate(-1) : navigate(parent.to)))
  return (
    <button type="button" className="back-button" onClick={go}
      aria-label={parent.previous ? t('profile.goBack') : t('shell.backTo', { page: t(parent.label) })}>
      <span className="back-button__disc"><ChevronLeft size={20} strokeWidth={2} aria-hidden="true" /></span>
    </button>
  )
}
