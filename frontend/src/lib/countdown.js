/** Seconds → "H:MM:SS". Hours are not folded into days (Horizon 2026-12-12:
 *  hours, minutes, seconds only), so a week reads "168:00:00". Negative or junk input → 0. */
export function fmtCountdown(total) {
  const n = Number(total)
  const s = Number.isFinite(n) ? Math.max(0, Math.floor(n)) : 0
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const sec = s % 60
  return `${h}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}`
}
