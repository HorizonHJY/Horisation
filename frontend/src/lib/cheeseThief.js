/* Cheese Thief — the parts of the page that are arithmetic.
   No React, no DOM: unit-tested in __tests__/cheeseThief.test.js. */

export const ROUTE = '/fun/cheese-thief'
/** The order the pace settings are shown in (the API sends them as an object). */
export const SETTING_KEYS = ['hour', 'discuss', 'vote']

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
  if (name === 'dusk') return { time: 'night', hour: 0, cheese: 'covered', awake: false }
  if (name === 'night') return { time: 'night', hour: phase.hour, cheese: 'covered', awake: false }
  if (name === 'pick') return { time: 'night', hour: 7, cheese: 'covered', awake: false }
  if (['dawn', 'recheck', 'discuss', 'vote'].includes(name)) return { time: 'dawn', hour: 7, cheese: 'gone', awake: true }
  if (name === 'result') return { time: 'dawn', hour: 7, cheese: 'stolen', awake: true }
  return { time: 'evening', hour: 0, cheese: 'open', awake: false }
}

/** Where a voiced phase (a night hour, the accomplice step) is on the
 *  server's clock: the opening call, the time to act, or the closing call.
 *  Worked out locally between polls so the voice starts on the second. */
export function stepAt(phase, offsetMs, nowMs) {
  if (!phase || phase.act_starts_at == null || phase.act_ends_at == null) return null
  const t = (nowMs + offsetMs) / 1000
  return t < phase.act_starts_at ? 'call' : t < phase.act_ends_at ? 'act' : 'close'
}

/** The line being called right now, as a key under `say.`; null when the
 *  phase has none. Sixteen lines in all: dusk, six "open", six "close", the
 *  thief's two, dawn. It depends on the clock alone, never on who is awake. */
export function cueFor(phase, step) {
  const name = phase?.name
  if (name === 'dusk' || name === 'dawn') return name
  if (name === 'night' && step) return `${step === 'close' ? 'close' : 'open'}${phase.hour}`
  if (name === 'pick' && step) return step === 'close' ? 'pickClose' : 'pickOpen'
  return null
}

/** The next value of a setting one step up or down, or null at the limit. */
export function stepValue(limit, value, dir) {
  if (!limit) return null
  const next = value + dir * limit.step
  return next < limit.min || next > limit.max ? null : next
}

/** Talk time reads in minutes, the other two in seconds. */
export function fmtSetting(key, seconds) {
  return key === 'discuss' ? { n: seconds / 60, unit: 'minutes' } : { n: seconds, unit: 'seconds' }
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
