import { useSyncExternalStore } from 'react'
export const TEMP_UNIT_KEY = 'archbay.weather.tempUnit'
const listeners = new Set()
let fallback
export function readUnit() {
  if (fallback) return fallback
  try {
    return localStorage.getItem(TEMP_UNIT_KEY) === 'f' ? 'f' : 'c'
  } catch {
    return 'c'
  }
}
export function writeUnit(unit) {
  try {
    localStorage.setItem(TEMP_UNIT_KEY, unit)
    fallback = undefined
  } catch {
    fallback = unit
  }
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
export function useTempUnit() {
  const unit = useSyncExternalStore(subscribe, readUnit)
  return [unit, () => writeUnit(unit === 'c' ? 'f' : 'c')]
}
export const cToF = (c) => Math.round((c * 9) / 5 + 32)
export const fToC = (f) => Math.round(((f - 32) * 5) / 9)
export function temperature(data, key, unit) {
  const other = data?.[key + (unit === 'c' ? '_f' : '_c')]
  return data?.[key + '_' + unit] ?? (other == null ? null : unit === 'c' ? fToC(other) : cToF(other))
}
