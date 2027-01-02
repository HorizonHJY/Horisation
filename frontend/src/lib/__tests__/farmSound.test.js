import { test } from 'node:test'
import assert from 'node:assert/strict'
import { CUES, cueLength, createFarmSound, SOUND_KEY } from '../farmSound.js'

const store = new Map()
globalThis.localStorage = { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) }
function fakeAudio() {
  const made = { contexts: 0, oscillators: 0, resumed: 0 }
  const param = { setValueAtTime() {}, exponentialRampToValueAtTime() {} }
  class Context {
    constructor() { made.contexts++; this.state = 'suspended'; this.currentTime = 0; this.destination = {} }
    resume() { made.resumed++; this.state = 'running'; return Promise.resolve() }
    createOscillator() { made.oscillators++; return { frequency: param, connect: node => node, start() {}, stop() {} } }
    createGain() { return { gain: param, connect: node => node } }
    close() { this.state = 'closed' }
  }
  return { Context, made }
}
test('five cues, all very short', () => {
  assert.deepEqual(Object.keys(CUES).sort(), ['harvest', 'help', 'plant', 'sell', 'uproot'])
  for (const name of Object.keys(CUES)) assert.ok(cueLength(name) > 0 && cueLength(name) <= 0.3, name)
  assert.equal(cueLength('nope'), 0)
})
test('nothing is created before a user gesture, and mute is remembered', () => {
  store.clear()
  const { Context, made } = fakeAudio()
  const sound = createFarmSound(Context)
  assert.equal(sound.on, true, 'on by default')
  assert.equal(sound.play('plant'), false)
  assert.equal(made.contexts, 0)
  sound.unlock()
  assert.deepEqual([made.contexts, made.resumed], [1, 1])
  assert.equal(sound.play('plant'), true)
  assert.equal(made.oscillators, CUES.plant.length)
  assert.equal(sound.play('nope'), false)
  sound.setOn(false)
  assert.equal(store.get(SOUND_KEY), 'off')
  assert.equal(sound.play('harvest'), false)
  assert.equal(made.oscillators, CUES.plant.length)
  const muted = createFarmSound(Context)
  assert.equal(muted.on, false)
  muted.unlock()
  assert.equal(made.contexts, 1, 'a muted page never opens an audio context')
})
test('a browser without Web Audio stays silent instead of throwing', () => {
  store.clear()
  const sound = createFarmSound(undefined)
  sound.unlock()
  assert.equal(sound.play('sell'), false)
  sound.close()
})
