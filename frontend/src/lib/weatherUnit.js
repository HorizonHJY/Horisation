import { useSetting } from './displaySettings.js'
export function useTempUnit() {
  const [unit, setUnit] = useSetting('temp_unit')
  return [unit, () => setUnit(unit === 'c' ? 'f' : 'c')]
}
export const cToF = (c) => Math.round((c * 9) / 5 + 32)
export const fToC = (f) => Math.round(((f - 32) * 5) / 9)
export function temperature(data, key, unit) {
  const other = data?.[key + (unit === 'c' ? '_f' : '_c')]
  return data?.[key + '_' + unit] ?? (other == null ? null : unit === 'c' ? fToC(other) : cToF(other))
}
