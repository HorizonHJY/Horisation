/* Cheese Thief — the host's phone is the only one that makes a sound, and it
   leads the night: a synthesized bell (Web Audio, no files) and each call
   read out by the browser's own speech voice. `call()` is the one place a
   line is voiced, so recorded clips can replace the speech there later. Browsers only allow sound after a tap, so
   `unlock()` is called inside the host's click on Start; if the page is
   reloaded mid-round the page shows a button that calls it again.
   Speech is optional: where it is missing or silent, the bell still rings. */

const KEY = 'cheeseThief.sound.v1'

let ctx = null
let unlocked = false

export function isMuted() {
  try { return localStorage.getItem(KEY) === 'off' } catch { return false }
}

export function setMuted(muted) {
  try { localStorage.setItem(KEY, muted ? 'off' : 'on') } catch { /* private mode */ }
  if (muted) stopSpeech()
}

export function isUnlocked() { return unlocked }

export function speechAvailable() {
  return typeof window !== 'undefined' && 'speechSynthesis' in window && typeof window.SpeechSynthesisUtterance === 'function'
}

/** Must run inside a user gesture. Safe to call more than once. */
export function unlock() {
  if (typeof window === 'undefined') return false
  try {
    const AC = window.AudioContext || window.webkitAudioContext
    if (AC) {
      if (!ctx) ctx = new AC()
      if (ctx.state === 'suspended') ctx.resume()
      // one silent sample: iOS wants a node started inside the gesture
      const src = ctx.createBufferSource()
      src.buffer = ctx.createBuffer(1, 1, 22050)
      src.connect(ctx.destination)
      src.start(0)
    }
    if (speechAvailable()) {
      const u = new window.SpeechSynthesisUtterance(' ')
      u.volume = 0
      window.speechSynthesis.speak(u)
    }
    unlocked = true
  } catch { unlocked = false }
  return unlocked
}

/** A small struck bell: a few decaying partials. `strikes` rings in a row. */
export function bell(strikes = 1) {
  if (!ctx || isMuted()) return
  try {
    const t0 = ctx.currentTime + 0.02
    for (let k = 0; k < strikes; k++) {
      const at = t0 + k * 0.42
      for (const [freq, gain, len] of [[784, 0.22, 1.5], [1568, 0.1, 0.9], [2352, 0.05, 0.5], [392, 0.06, 1.8]]) {
        const osc = ctx.createOscillator()
        const g = ctx.createGain()
        osc.type = 'sine'
        osc.frequency.value = freq
        g.gain.setValueAtTime(0.0001, at)
        g.gain.exponentialRampToValueAtTime(gain, at + 0.012)
        g.gain.exponentialRampToValueAtTime(0.0001, at + len)
        osc.connect(g).connect(ctx.destination)
        osc.start(at)
        osc.stop(at + len + 0.05)
      }
    }
  } catch { /* a blocked context is not worth an error */ }
}

export function stopSpeech() {
  try { if (speechAvailable()) window.speechSynthesis.cancel() } catch { /* nothing to stop */ }
}

/** Read a line aloud in the page language. Returns false when the browser
 *  has no voice to do it with. */
export function say(text, lang) {
  if (isMuted() || !speechAvailable() || !text) return false
  try {
    const u = new window.SpeechSynthesisUtterance(text)
    u.lang = lang === 'zh' ? 'zh-CN' : 'en-US'
    u.rate = 0.95
    window.speechSynthesis.cancel()
    window.speechSynthesis.speak(u)
    return true
  } catch { return false }
}

/** One call of the night. With a voice: one bell (only when `ring`), then
 *  the words. Without one: the bell alone carries it, `strikes` rings for an
 *  opening call and a single one for a closing call; the page shows the
 *  words in large type either way. */
export function call(text, lang, strikes = 1, ring = true) {
  if (isMuted()) return
  if (!speechAvailable()) { bell(ring ? strikes : 1); return }
  if (ring) bell(1)
  if (text) setTimeout(() => say(text, lang), ring ? 350 : 0)
}
