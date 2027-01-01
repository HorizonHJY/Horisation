import React, { useEffect, useState } from 'react'
import { HOLIDAYS } from './config'
import { activeHoliday } from './active'

/**
 * A holiday's decoration for one part of the shell.
 *
 *   <HolidayDecor slot="topbar" />   // also "sidebar", "login"
 *
 * Renders nothing on an ordinary day and downloads nothing either: the
 * decoration module is imported only once a holiday is on. What it draws is
 * decoration only — no pointer events, hidden from assistive technology.
 * `children` are what the slot shows on an ordinary day; "nav" has nothing else: the
 * member's cat on the navigation bars, which stays home during a holiday.
 */

function currentHoliday() {
  if (typeof window === 'undefined') return null
  let storage = null
  try { storage = window.sessionStorage || null } catch { /* blocked */ }
  // A test may render the shell with a bare `window`: no location, no storage.
  return activeHoliday({ search: window.location?.search || '', storage, holidays: HOLIDAYS })
}

// Read the preview parameter as the app starts: the first redirect (to the
// sign-in page, say) drops the query string before anything here renders.
currentHoliday()

const modules = new Map()          // id → loaded module
const loading = new Map()          // id → promise

function loadHoliday(id) {
  if (!loading.has(id)) {
    const entry = HOLIDAYS.find(h => h.id === id)
    loading.set(id, entry.load().then(
      (mod) => { modules.set(id, mod); return mod },
      () => { loading.delete(id); return null },      // offline: try again next time
    ))
  }
  return loading.get(id)
}

const RECHECK_MS = 15 * 60 * 1000

export default function HolidayDecor({ slot, children = null }) {
  const [id, setId] = useState(currentHoliday)
  const [mod, setMod] = useState(() => (id ? modules.get(id) || null : null))

  // The day can change while the tab stays open: look again when the tab
  // comes back and now and then while it is in front.
  useEffect(() => {
    const check = () => { if (!document.hidden) setId(currentHoliday()) }
    const timer = setInterval(check, RECHECK_MS)
    document.addEventListener('visibilitychange', check)
    return () => { clearInterval(timer); document.removeEventListener('visibilitychange', check) }
  }, [])

  useEffect(() => {
    if (!id) { setMod(null); return undefined }
    if (modules.has(id)) { setMod(modules.get(id)); return undefined }
    let alive = true
    loadHoliday(id).then((m) => { if (alive) setMod(m) })
    return () => { alive = false }
  }, [id])

  // A holiday may restyle the three decorated surfaces; this is its hook.
  useEffect(() => {
    const root = document.documentElement
    if (id && mod) root.dataset.holiday = id
    else delete root.dataset.holiday
  }, [id, mod])

  if (!id) return children
  const Part = id && mod ? mod[slot] : null
  if (!Part) return null
  return (
    <div
      className="holiday-decor"
      data-holiday={id}
      data-slot={slot}
      aria-hidden="true"
      style={{ display: 'contents', pointerEvents: 'none' }}
    >
      <Part />
    </div>
  )
}
