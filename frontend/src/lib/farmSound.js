// Four very short synthesized cues for the farm. No audio files: Web Audio
// oscillators only. Nothing is created until a user gesture calls unlock().

export const SOUND_KEY = 'farm.sound.v1'
export function loadSoundOn() {
  try { return localStorage.getItem(SOUND_KEY) !== 'off' } catch { return true }
}
export function saveSoundOn(on) {
  try { localStorage.setItem(SOUND_KEY, on ? 'on' : 'off') } catch { /* Session-only preference. */ }
}

// [type, startHz, endHz, offsetSeconds, durationSeconds, gain]
export const CUES = {
  plant: [['sine', 520, 330, 0, 0.11, 0.16], ['sine', 392, 392, 0.07, 0.09, 0.1]],
  harvest: [['triangle', 660, 660, 0, 0.08, 0.14], ['triangle', 880, 880, 0.07, 0.08, 0.14], ['triangle', 1320, 1320, 0.14, 0.12, 0.12]],
  uproot: [['sawtooth', 180, 70, 0, 0.16, 0.1], ['sine', 120, 60, 0.03, 0.14, 0.14]],
  sell: [['square', 988, 988, 0, 0.05, 0.07], ['square', 1319, 1319, 0.06, 0.14, 0.07]],
}
export const cueLength = name => Math.max(0, ...(CUES[name] || []).map(([, , , at, length]) => at + length))

export function createFarmSound(AudioContextClass = globalThis.AudioContext || globalThis.webkitAudioContext) {
  let context = null, on = loadSoundOn()
  return {
    get on() { return on },
    setOn(value) { on = !!value; saveSoundOn(on) },
    /** Call synchronously inside a click handler; browsers refuse audio otherwise. */
    unlock() {
      if (!on || !AudioContextClass) return
      try {
        context = context || new AudioContextClass()
        // 'suspended' before the first gesture, 'interrupted' on iOS after a call or a lock.
        if (context.state !== 'running' && context.state !== 'closed') context.resume()?.catch?.(() => {})
      } catch { context = null }
    },
    play(name) {
      const cue = CUES[name]
      if (!on || !context || !cue || context.state !== 'running') return false
      try {
        const start = context.currentTime + 0.01
        for (const [type, from, to, at, length, gain] of cue) {
          const oscillator = context.createOscillator(), envelope = context.createGain()
          oscillator.type = type
          oscillator.frequency.setValueAtTime(from, start + at)
          if (to !== from) oscillator.frequency.exponentialRampToValueAtTime(to, start + at + length)
          envelope.gain.setValueAtTime(0.0001, start + at)
          envelope.gain.exponentialRampToValueAtTime(gain, start + at + 0.012)
          envelope.gain.exponentialRampToValueAtTime(0.0001, start + at + length)
          oscillator.connect(envelope).connect(context.destination)
          oscillator.start(start + at)
          oscillator.stop(start + at + length + 0.02)
        }
        return true
      } catch { return false }
    },
    close() { try { context?.close() } catch { /* already closed */ } context = null },
  }
}
