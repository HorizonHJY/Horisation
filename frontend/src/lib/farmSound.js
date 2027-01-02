// Five very short synthesized cues for the farm. The player is lib/sound.js.
import { createSound, cueSeconds, loadOn, saveOn } from './sound.js'

export const SOUND_KEY = 'farm.sound.v1'
export const loadSoundOn = () => loadOn(SOUND_KEY)
export const saveSoundOn = on => saveOn(SOUND_KEY, on)

export const CUES = {
  plant: [['sine', 520, 330, 0, 0.11, 0.16], ['sine', 392, 392, 0.07, 0.09, 0.1]],
  harvest: [['triangle', 660, 660, 0, 0.08, 0.14], ['triangle', 880, 880, 0.07, 0.08, 0.14], ['triangle', 1320, 1320, 0.14, 0.12, 0.12]],
  uproot: [['sawtooth', 180, 70, 0, 0.16, 0.1], ['sine', 120, 60, 0.03, 0.14, 0.14]],
  help: [['triangle', 1180, 620, 0, 0.07, 0.08], ['triangle', 990, 520, 0.05, 0.07, 0.07], ['sine', 523, 784, 0.12, 0.14, 0.14]],
  sell: [['square', 988, 988, 0, 0.05, 0.07], ['square', 1319, 1319, 0.06, 0.14, 0.07]],
}
export const cueLength = name => cueSeconds(CUES[name])
export const createFarmSound = AudioContextClass => createSound({ key: SOUND_KEY, cues: CUES, AudioContextClass })
