/* Cheese Thief — the parts of the page that are arithmetic.
   No React, no DOM: unit-tested in __tests__/cheeseThief.test.js. */

/** The order the settings are shown in (the API sends them as an object). */
export const SETTING_KEYS = ['advanced', 'hour', 'discuss', 'vote']

/** How often to ask the server. The waiting room, the talk and the result
 *  change on other people's time; the night and the vote change by the second. */
export function pollMs(phaseName) {
  return ['lobby', 'discuss', 'result', 'playing'].includes(phaseName) ? 3000 : 1000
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

/** Talk time reads in minutes, the other two times in seconds; plain or
 *  advanced is a word (`settings.mode0` / `settings.mode1`). */
export function fmtSetting(key, value) {
  if (key === 'advanced') return { n: value, unit: `mode${value}` }
  return key === 'discuss' ? { n: value / 60, unit: 'minutes' } : { n: value, unit: 'seconds' }
}

/** A player's look (0 to 63) as the coat and accessory to draw. */
export function lookOf(look = 0) {
  return { coat: look % 8, accessory: Math.floor(look / 8) }
}

/** Did the viewer's side win? `role` is thief / accomplice / sleepy / scapegoat;
 *  a scapegoat is a side of its own. */
export function iWon(result, username) {
  const me = result?.players?.find(p => p.username === username)
  if (!me) return null
  if (me.role === 'scapegoat' || result.winner === 'scapegoat') return me.role === result.winner
  return (me.role === 'sleepy') === (result.winner === 'sleepy')
}

/** The thief's choice after one more tap: a chosen tile is let go, a new one is
 *  added, and with `need` already chosen it takes the place of the oldest. */
export function toggleChoice(chosen, target, need) {
  return chosen.includes(target) ? chosen.filter(u => u !== target) : [...chosen, target].slice(-need)
}

/** A stable key for "this hour of this round", used to forget a tap when the
 *  clock moves on. */
export function tapKey(room) {
  const ph = room?.phase
  return `${room?.code}:${room?.round}:${ph?.name}:${ph?.hour ?? ''}`
}
