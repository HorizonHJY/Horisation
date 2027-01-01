import { useSyncExternalStore } from 'react'
import { api } from '../api.js'

/** Light, dark, or whatever the device uses: the one choice behind Settings → Appearance. */
export const THEMES = ['light', 'dark', 'system']

/* How the site looks, per person. A choice is kept in this browser and, when
   signed in, on the account (user.theme, user.temp_unit, user.pet_roam), so
   another device shows the same. Someone who never chose has '' on the account and nothing
   here, and sees the fallback. `key + '.by'` is the account a stored choice
   belongs to; none for a guest's choice.
   Older builds kept `theme` and wrote 'light' there for everyone, so only its
   'dark' was a choice. The first-frame script in index.html reads the same two keys. */
const SETTINGS = {
  theme: { key: 'archbay.theme', values: THEMES, fallback: 'light', old: 'theme' },
  temp_unit: { key: 'archbay.weather.tempUnit', values: ['c', 'f'], fallback: 'c' },
  pet_roam: { key: 'archbay.pet.roam', values: ['on', 'off'], fallback: 'on' }, // the cat walks around the site
}

const listeners = new Set()
const memory = {} // stands in for a localStorage that throws (private mode)
let account = null // signed-in username: whose account a tap is saved on

function get(key) {
  if (key in memory) return memory[key]
  try { return localStorage.getItem(key) } catch { return null }
}
function set(key, value) {
  try {
    if (value == null) localStorage.removeItem(key)
    else localStorage.setItem(key, value)
    delete memory[key]
  } catch {
    memory[key] = value ?? null
  }
}

/** The choice kept in this browser, '' when there is none. */
function chosen(name) {
  const s = SETTINGS[name]
  const value = get(s.key) || (s.old && get(s.old) === 'dark' && 'dark')
  return s.values.includes(value) ? value : ''
}
function keep(name, value, by) {
  const s = SETTINGS[name]
  set(s.key, value)
  set(s.key + '.by', by)
  if (!value && s.old) set(s.old, null)
}

export const readSetting = (name) => chosen(name) || SETTINGS[name].fallback

const save = (values) => api.patch('/api/auth/me/settings', values).catch(() => {})

/** A tap: kept here and, when signed in, on the account. */
export function writeSetting(name, value) {
  if (!SETTINGS[name].values.includes(value)) return
  keep(name, value, account)
  listeners.forEach((fn) => fn())
  if (account) save({ [name]: value })
}

/** Line this browser up with whoever is signed in (null: nobody, the look stays).
 *  The account's choice wins. Where it has none, a choice made here as a guest
 *  or by this same person moves onto it; someone else's is forgotten. */
export function syncSettings(user) {
  account = user?.username || null
  if (!account) return
  const missing = {}
  for (const [name, s] of Object.entries(SETTINGS)) {
    const by = get(s.key + '.by')
    if (s.values.includes(user[name])) keep(name, user[name], account)
    else if (by && by !== account) keep(name, null, null)
    else if (chosen(name)) keep(name, missing[name] = chosen(name), account)
  }
  if (Object.keys(missing).length) save(missing)
  listeners.forEach((fn) => fn())
}

function subscribe(fn) {
  listeners.add(fn)
  window.addEventListener('storage', fn)
  return () => {
    listeners.delete(fn)
    window.removeEventListener('storage', fn)
  }
}

export function useSetting(name) {
  const read = () => readSetting(name)
  return [useSyncExternalStore(subscribe, read, read), (value) => writeSetting(name, value)]
}
