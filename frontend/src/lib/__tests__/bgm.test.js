import { beforeEach, mock, test } from 'node:test'
import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { createSound } from '../sound.js'
import { createCatSound } from '../catSound.js'
import { createGomokuSound } from '../gomokuSound.js'

const MUSIC = { src: '/loop.mp3', seconds: 8, gain: 0.2 }
const store = new Map(), listeners = new Set()
let contexts, fetched, answer

globalThis.localStorage = { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) }
globalThis.document = { hidden: false, addEventListener: (_, fn) => listeners.add(fn), removeEventListener: (_, fn) => listeners.delete(fn) }
globalThis.fetch = async src => { fetched.push(src); return answer() }

class Context {
  constructor() { this.state = 'suspended'; this.currentTime = 0; this.destination = {}; this.tracks = []; this.levels = []; contexts.push(this) }
  async resume() { this.state = 'running' }
  async suspend() { this.state = 'suspended' }
  async close() { this.state = 'closed' }
  decodeAudioData(file, done, failed) {                                                        // calls back and returns a promise, as browsers do
    this.decoded = true
    if (file !== 'broken') return Promise.resolve(done({ file }))
    failed(new Error('not audio'))
    return Promise.reject(new Error('not audio'))
  }
  createGain() {
    const gain = { value: 1, setValueAtTime(v) { gain.value = v; gain.faded = false }, setTargetAtTime(v) { gain.value = v; gain.faded = true }, exponentialRampToValueAtTime() {} }
    this.levels.push(gain)
    return { gain, connect: node => node }
  }
  createBufferSource() { const track = { connect() {}, start(...at) { track.started = at } }; this.tracks.push(track); return track }
}
const settle = () => new Promise(resolve => setImmediate(resolve))
const hide = (hidden) => { document.hidden = hidden; for (const fn of listeners) fn() }
const make = () => createSound({ key: 'k', cues: {}, music: MUSIC, AudioContextClass: Context })
const music = () => contexts[1]                                                                // 0 is the cues'

beforeEach(() => {
  mock.timers.reset(); mock.timers.enable({ apis: ['setTimeout'] })
  store.clear(); listeners.clear(); document.hidden = false
  contexts = []; fetched = []; answer = () => ({ arrayBuffer: async () => 'music' })
})

test('nothing loads before a tap; then one track loops over exactly its own length', async () => {
  const sound = make()
  await settle()
  assert.deepEqual([fetched.length, contexts.length], [0, 0])
  sound.unlock(); sound.unlock()                                                               // pointerdown, pointerup
  assert.equal(music().levels[0].value, 0, 'silent until there is a track to fade in')
  await settle(); sound.unlock()
  assert.deepEqual([fetched, contexts.length, music().tracks.length], [['/loop.mp3'], 2, 1])
  const [track] = music().tracks
  assert.equal(track.loop, true)
  assert.ok(Math.abs(track.loopEnd - track.loopStart - MUSIC.seconds) < 1e-9)
  assert.equal(track.loopStart, 0.1, 'what the files carry on each side')
  assert.deepEqual(track.started, [0, track.loopStart])
  assert.deepEqual([music().levels[0].value, music().levels[0].faded], [MUSIC.gain, true])
})
test('the first tap, before the browser allows sound: its cue is heard once and the music starts once', async () => {
  const heard = [], waiting = []
  class Locked extends Context {
    resume() { return new Promise(done => waiting.push(() => { this.state = 'running'; done() })) }
    createOscillator() { heard.push(contexts.indexOf(this)); return { frequency: { setValueAtTime() {} }, connect: node => node, start() {}, stop() {} } }
  }
  const sound = createSound({ key: 'k', cues: { hit: [['sine', 440, 440, 0, 0.1, 0.1]] }, music: MUSIC, AudioContextClass: Locked })
  sound.unlock(); sound.play('hit'); sound.unlock()
  await settle()
  assert.deepEqual([heard, contexts.length], [[], 2])
  waiting.forEach(allow => allow()); await settle()
  assert.deepEqual([heard, contexts.length, music().tracks.length, music().state, music().levels[0].value], [[0], 2, 1, 'running', MUSIC.gain])
})
test('the mute button stops it after the fade and starts the same track again', async () => {
  const sound = make()
  sound.unlock(); await settle()
  sound.setOn(false)
  assert.deepEqual([music().levels[0].value, music().levels[0].faded, music().state], [0, true, 'running'])
  mock.timers.tick(1000)
  assert.equal(music().state, 'suspended')
  sound.setOn(true); sound.unlock(); mock.timers.tick(1000)
  assert.deepEqual([music().levels[0].value, music().state, music().tracks.length, fetched.length], [MUSIC.gain, 'running', 1, 1])
  sound.setOn(false); mock.timers.tick(300); sound.setOn(true); sound.unlock(); mock.timers.tick(1000)
  assert.equal(music().state, 'running', 'a quick off and on')
})
test('a muted player downloads nothing', async () => {
  store.set('k', 'off')
  make().unlock(); await settle()
  assert.deepEqual([fetched.length, contexts.length], [0, 0])
})
test('muted while it was still loading: no sound when it arrives', async () => {
  const sound = make()
  sound.unlock(); sound.setOn(false); await settle(); mock.timers.tick(1000)
  assert.deepEqual([music().levels[0].value, music().state], [0, 'suspended'])
})
test('a hidden page pauses at once and goes on when it is back, unless muted', async () => {
  const sound = make()
  sound.unlock(); await settle()
  hide(true)
  assert.deepEqual([music().state, music().levels[0].faded], ['suspended', false])
  hide(false)
  assert.deepEqual([music().state, music().levels[0].value], ['running', MUSIC.gain])
  sound.setOn(false); mock.timers.tick(1000); hide(true); hide(false); mock.timers.tick(1000)
  assert.equal(music().state, 'suspended')
})
test('a tap brings it back after the system stopped it', async () => {
  const sound = make()
  sound.unlock(); await settle()
  music().state = 'interrupted'
  sound.unlock()
  assert.equal(music().state, 'running')
})
test('leaving closes it for good, also in the middle of loading', async () => {
  const sound = make()
  sound.unlock(); await settle(); sound.close(); mock.timers.tick(1000)
  assert.deepEqual([music().state, music().levels[0].value, music().levels[0].faded, listeners.size], ['closed', 0, true, 0])
  contexts = []
  sound.unlock(); sound.close(); await settle()
  assert.deepEqual([music().tracks.length, music().decoded], [0, undefined])
  contexts = []
  sound.unlock(); sound.close(); sound.unlock(); await settle()
  assert.deepEqual(contexts.map(c => c.tracks.length), [0, 0, 0, 1], 'opened again while loading: one copy')
  sound.close(); sound.unlock()
  assert.equal(contexts.at(-1).levels[0].value, 0, 'the next one waits for its own track')
  await settle(); sound.setOn(false); sound.close(); mock.timers.tick(2000)
  assert.equal(contexts.at(-1).state, 'closed', 'muted, then left')
})
test('a track that does not load or decode leaves the cues alone', async () => {
  for (const bad of [() => { throw new Error('offline') }, () => ({ arrayBuffer: async () => 'broken' })]) {
    contexts = []; answer = bad
    const sound = make()
    sound.unlock(); await settle(); sound.unlock()
    assert.deepEqual([contexts.length, contexts[0].state, music().tracks.length], [2, 'running', 0])
    sound.close()
  }
})
test('both games have their own track in the repository', async () => {
  createGomokuSound(Context).unlock(); createCatSound(Context).unlock(); await settle()
  assert.equal(new Set(fetched).size, 2)
  for (const src of fetched) assert.ok(existsSync(new URL(src)), src)
})
