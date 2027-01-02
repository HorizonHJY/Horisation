// A stone on a wooden board, four other cues and the music. The player is lib/sound.js.
import { createSound } from './sound.js'

export const SOUND_KEY = 'gomoku.sound.v1'
export const CUES = {
  // A hard click on top of the board's short, low knock.
  stone: [['triangle', 2600, 1500, 0, 0.018, 0.16], ['sine', 760, 420, 0, 0.05, 0.26], ['sine', 230, 150, 0.004, 0.11, 0.2]],
  start: [['sine', 196, 194, 0, 1.1, 0.2], ['sine', 392, 390, 0, 0.8, 0.09], ['sine', 587, 585, 0.02, 0.5, 0.05]],
  undo: [['sine', 420, 640, 0, 0.09, 0.12], ['sine', 640, 820, 0.08, 0.08, 0.08]],
  win: [['triangle', 523, 523, 0, 0.18, 0.13], ['triangle', 659, 659, 0.13, 0.18, 0.13], ['triangle', 784, 784, 0.26, 0.18, 0.13], ['triangle', 1047, 1047, 0.39, 0.42, 0.14]],
  lose: [['sine', 392, 388, 0, 0.26, 0.13], ['sine', 311, 306, 0.22, 0.42, 0.12]],
}
// 28 bars; at this gain the music sits about 12 dB under a stone.
const MUSIC = { src: new URL('../assets/gomoku-bgm.mp3', import.meta.url).href, seconds: 84, gain: 0.16 }
export const createGomokuSound = AudioContextClass => createSound({ key: SOUND_KEY, cues: CUES, music: MUSIC, AudioContextClass })
