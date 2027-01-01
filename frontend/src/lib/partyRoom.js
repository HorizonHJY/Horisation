/* What every party game's page works out for itself: the server's clock, the
   host's settings, names and room codes. No React, no DOM. */

/** One clock sample: the server said `serverNow` (seconds) somewhere between
 *  `sentAt` and `gotAt` (ms, this device). The offset assumes the midpoint;
 *  `rtt` says how much to trust it. */
export function clockSample(serverNow, sentAt, gotAt) {
  return { offset: serverNow * 1000 - (sentAt + gotAt) / 2, rtt: gotAt - sentAt }
}

/** Keep the sample with the shortest round trip: it has the tightest bounds.
 *  A much newer sample replaces an old one anyway, so a device clock that
 *  jumps (or drifts) is followed within a minute. */
export function betterSample(prev, next, nowMs, maxAgeMs = 60000) {
  if (!prev) return { ...next, at: nowMs }
  if (next.rtt <= prev.rtt || nowMs - prev.at > maxAgeMs) return { ...next, at: nowMs }
  return prev
}

/** Whole seconds left on the server's clock, never negative. */
export function secondsLeft(endsAt, offsetMs, nowMs) {
  if (endsAt == null) return null
  return Math.max(0, Math.ceil(endsAt - (nowMs + offsetMs) / 1000))
}

/** 0..1 through the current phase. */
export function phaseProgress(phase, offsetMs, nowMs) {
  if (!phase || phase.starts_at == null || phase.ends_at == null) return 0
  const span = phase.ends_at - phase.starts_at
  if (span <= 0) return 1
  return Math.max(0, Math.min(1, ((nowMs + offsetMs) / 1000 - phase.starts_at) / span))
}

export function fmtClock(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

/** The next value of a setting one step up or down, or null at the limit. */
export function stepValue(limit, value, dir) {
  if (!limit) return null
  const next = value + dir * limit.step
  return next < limit.min || next > limit.max ? null : next
}

export function nameOf(players, username) {
  const p = (players || []).find(x => x.username === username)
  return p ? (p.display_name || p.username) : (username || '')
}

/** The link that seats whoever opens it. */
export function sharePath(route, code) {
  return `${route}?room=${encodeURIComponent(code)}`
}

export function cleanCode(raw) {
  return String(raw || '').toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 8)
}
