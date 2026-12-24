/* Cheese Thief — the parts of the page that are arithmetic.
   No React, no DOM: unit-tested in __tests__/cheeseThief.test.js. */

export const ROUTE = '/fun/cheese-thief'
export const DISCUSS_CHOICES = [120, 180, 300]

/** How often to ask the server. The waiting room, the talk and the result
 *  change on other people's time; the night and the vote change by the second. */
export function pollMs(phaseName) {
  return ['lobby', 'discuss', 'result', 'playing'].includes(phaseName) ? 3000 : 1000
}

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

/** What the kitchen shows for a phase. Only public facts go in: the hour, and
 *  whether the dish is open, covered, or (from dawn on) known to be empty. */
export function sceneFor(phase) {
  const name = phase?.name || 'lobby'
  if (name === 'night') return { time: 'night', hour: phase.hour, cheese: 'covered', awake: false }
  if (name === 'pick' || name === 'recheck') return { time: 'night', hour: 7, cheese: 'covered', awake: false }
  if (name === 'discuss' || name === 'vote') return { time: 'dawn', hour: 7, cheese: 'gone', awake: true }
  if (name === 'result') return { time: 'dawn', hour: 7, cheese: 'stolen', awake: true }
  return { time: 'evening', hour: 0, cheese: 'open', awake: false }
}

/** How many tiles everybody taps in the accomplice step. The thief of a
 *  seven- or eight-player table picks two, so everyone taps two. */
export function pickTaps(config) {
  return Math.max(1, config?.accomplice_count || 0)
}

/** Seat number (order in the roster) decides coat and accessory. */
export function seatOf(players, username) {
  const i = (players || []).findIndex(p => p.username === username)
  return i < 0 ? 0 : i
}

export function nameOf(players, username) {
  const p = (players || []).find(x => x.username === username)
  return p ? (p.display_name || p.username) : (username || '')
}

export function shareUrl(origin, code) {
  return `${origin}${ROUTE}?room=${encodeURIComponent(code)}`
}

export function cleanCode(raw) {
  return String(raw || '').toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 8)
}

/** Did the viewer's side win? `role` is thief / accomplice / sleepy. */
export function iWon(result, username) {
  const me = result?.players?.find(p => p.username === username)
  if (!me) return null
  return (me.role === 'sleepy') === (result.winner === 'sleepy')
}

/** A stable key for "this hour of this round", used to forget a tap when the
 *  clock moves on. */
export function tapKey(room) {
  const ph = room?.phase
  return `${room?.code}:${room?.round}:${ph?.name}:${ph?.hour ?? ''}`
}
