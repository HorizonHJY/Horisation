import { createBgm } from './bgm.js'

// Short synthesized cues: Web Audio only, no audio files. A page describes its
// cues and gets a player; the on / off choice is remembered under `key`.
// Nothing is created until a user gesture calls unlock().
//
// A cue is a list of [type, startHz, endHz, offsetSeconds, durationSeconds, gain].
// `music` ({ src, seconds, gain }, see bgm.js) loops under them, from the first tap until mute or close().

export const cueSeconds = cue => Math.max(0, ...(cue || []).map(([, , , at, length]) => at + length))

export function loadOn(key) {
  try { return localStorage.getItem(key) !== 'off' } catch { return true }
}
export function saveOn(key, on) {
  try { localStorage.setItem(key, on ? 'on' : 'off') } catch { /* Session-only preference. */ }
}

export function createSound({ key, cues, music, AudioContextClass = globalThis.AudioContext || globalThis.webkitAudioContext }) {
  let context = null, on = loadOn(key), held = null
  const bgm = music && createBgm(music, AudioContextClass)
  return {
    get on() { return on },
    setOn(value) { on = !!value; saveOn(key, on); if (!on) bgm?.stop() },
    /** Call synchronously inside a click handler; browsers refuse audio otherwise. */
    unlock() {
      if (!on || !AudioContextClass) return
      try {
        context = context || new AudioContextClass()
        // 'suspended' before the first gesture, 'interrupted' on iOS after a call or a lock.
        if (context.state !== 'running' && context.state !== 'closed') context.resume()?.catch?.(() => {})
      } catch { context = null }
      try { bgm?.play() } catch { /* the cues go on without music */ }
    },
    /** `wait` seconds from now. */
    play(name, wait = 0) {
      const cue = cues[name]
      if (!on || !context || !cue) return false
      try {
        if (context.state !== 'running') {         // the tap that unlocks is heard as well, as soon as it may; of several only the last
          const asked = held = { at: Date.now() }
          context.resume()?.then?.(() => held === asked && context?.state === 'running' && Date.now() - asked.at < 300 && this.play(name)).catch(() => {})
          return false
        }
        const start = context.currentTime + 0.01 + wait
        for (const [type, from, to, at, length, gain] of cue) {
          const oscillator = context.createOscillator(), envelope = context.createGain()
          oscillator.type = type
          oscillator.frequency.setValueAtTime(from, start + at)
          if (to !== from) oscillator.frequency.exponentialRampToValueAtTime(to, start + at + length)
          envelope.gain.setValueAtTime(0.0001, start + at)
          envelope.gain.exponentialRampToValueAtTime(gain, start + at + Math.min(0.012, length / 4))
          envelope.gain.exponentialRampToValueAtTime(0.0001, start + at + length)
          oscillator.connect(envelope).connect(context.destination)
          oscillator.start(start + at)
          oscillator.stop(start + at + length + 0.02)
        }
        return true
      } catch { return false }
    },
    close() { try { context?.close() } catch { /* already closed */ } context = null; bgm?.close() },
  }
}
