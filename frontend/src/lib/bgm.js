// One looping track under a game's cues. sound.js drives it, so it follows the same taps and the same mute.
// It is fetched on the first tap with sound on; if that fails, the game simply has no music.
//
// The file is the loop with PAD seconds of itself wrapped round both ends: what a decoder adds or trims never reaches the seam.

const PAD = 0.1, FADE = 0.6

export function createBgm({ src, seconds, gain }, AudioContextClass) {
  let context = null, level, loaded, on, target, timer
  const quiet = promise => promise?.catch?.(() => {})
  const update = () => {
    const audible = on && !document.hidden, next = audible && loaded ? gain : 0
    clearTimeout(timer)
    if (next !== target) {
      // A hidden page is paused at once, so there is no time left to fade.
      if (document.hidden) level.gain.setValueAtTime(0, context.currentTime)
      else level.gain.setTargetAtTime(next, context.currentTime, FADE / 4)
      target = next
    }
    if (audible) quiet(context.resume())
    else if (document.hidden) quiet(context.suspend())
    else timer = setTimeout(() => quiet(context.suspend()), FADE * 1000)
  }
  async function load() {
    const own = context
    try {
      const file = await (await fetch(src)).arrayBuffer()
      if (own !== context) return
      const buffer = await new Promise((resolve, reject) => quiet(own.decodeAudioData(file, resolve, reject))) // Safari 14 has no promise form
      if (own !== context) return
      const track = own.createBufferSource()
      Object.assign(track, { buffer, loop: true, loopStart: PAD, loopEnd: PAD + seconds })
      track.connect(level)
      track.start(0, PAD)
      loaded = true
      update()
    } catch { /* no music */ }
  }
  return {
    /** Inside a tap, like the cues' unlock(). Again on every tap: iOS may refuse the first, or stop it for a call. */
    play() {
      on = true
      if (!context) {
        context = new AudioContextClass()
        level = context.createGain()
        level.gain.value = target = 0
        level.connect(context.destination)
        loaded = false
        document.addEventListener('visibilitychange', update)
        load()
      }
      update()
    },
    stop() { on = false; if (context) update() },
    close() {
      if (!context) return
      const own = context
      clearTimeout(timer)
      document.removeEventListener('visibilitychange', update)
      level.gain.setTargetAtTime(0, own.currentTime, FADE / 4)
      setTimeout(() => quiet(own.close()), FADE * 1000)
      context = null
    },
  }
}
