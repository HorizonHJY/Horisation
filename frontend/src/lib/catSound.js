// Five cues and the music for the cat puzzle. The player is lib/sound.js.
import { createSound } from './sound.js'

export const SOUND_KEY = 'cat-puzzle.sound.v1'
export const CUES = {
  cross: [['triangle', 1900, 1300, 0, 0.022, 0.1], ['sine', 880, 620, 0, 0.06, 0.2]],
  clear: [['sine', 620, 930, 0, 0.07, 0.16], ['triangle', 1500, 2100, 0.012, 0.03, 0.05]],
  // Two clear bells.
  cat: [['sine', 784, 784, 0, 0.3, 0.2], ['sine', 1568, 1568, 0, 0.16, 0.06], ['sine', 1175, 1175, 0.1, 0.55, 0.22], ['sine', 2350, 2350, 0.1, 0.28, 0.07], ['sine', 3525, 3525, 0.1, 0.14, 0.025]],
  miss: [['triangle', 440, 330, 0, 0.16, 0.2], ['sine', 220, 165, 0, 0.18, 0.16], ['triangle', 349, 233, 0.15, 0.3, 0.2], ['sine', 175, 117, 0.15, 0.3, 0.16]],
  done: [523, 659, 784, 1047, 1319].flatMap((hz, i, { length }) => [
    ['sine', hz, hz, i * 0.1, i === length - 1 ? 0.9 : 0.34, 0.17], ['sine', hz * 2, hz * 2, i * 0.1, i === length - 1 ? 0.4 : 0.18, 0.05]]),
}
// 32 bars at 108 beats a minute; at this gain the music sits about 10 dB under a cross.
const MUSIC = { src: new URL('../assets/cat-bgm.mp3', import.meta.url).href, seconds: 640 / 9, gain: 0.12 }
export const createCatSound = AudioContextClass => createSound({ key: SOUND_KEY, cues: CUES, music: MUSIC, AudioContextClass })
