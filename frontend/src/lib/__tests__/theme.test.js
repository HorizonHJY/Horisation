import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { readSetting, writeSetting, syncSettings } from '../displaySettings.js'

const THEME = 'archbay.theme'
const UNIT = 'archbay.weather.tempUnit'
const store = (init = {}) => ({
  data: { ...init },
  getItem(k) { return this.data[k] ?? null },
  setItem(k, v) { this.data[k] = String(v) },
  removeItem(k) { delete this.data[k] },
})
// A fresh browser with nobody signed in; `sent` collects what goes to the account.
let sent
function browser(init) {
  syncSettings(null)
  sent = []
  globalThis.fetch = async (path, options) => {
    sent.push([options.method, path, JSON.parse(options.body)])
    return new Response('{"ok":true}', { headers: { 'content-type': 'application/json' } })
  }
  return (globalThis.localStorage = store(init)).data
}
const user = (username, theme = '', temp_unit = '') => ({ username, theme, temp_unit })
const patch = (body) => ['PATCH', '/api/auth/me/settings', body]
const look = () => [readSetting('theme'), readSetting('temp_unit')]

test('no choice is light and Celsius; a light written by an older build is no choice', () => {
  for (const init of [{}, { theme: 'light' }, { [THEME]: 'nope', [UNIT]: 'k' }]) {
    browser(init)
    assert.deepEqual(look(), ['light', 'c'])
  }
})

test('dark chosen with the old lever stays, until something else is chosen', () => {
  browser({ theme: 'dark' })
  assert.equal(readSetting('theme'), 'dark')
  for (const theme of ['light', 'system', 'dark']) {
    writeSetting('theme', theme)
    assert.equal(readSetting('theme'), theme)
  }
  writeSetting('theme', 'pink')
  assert.equal(readSetting('theme'), 'dark')
})

test('a tap while signed out stays in this browser', () => {
  const data = browser()
  writeSetting('theme', 'dark')
  writeSetting('temp_unit', 'f')
  assert.deepEqual(look(), ['dark', 'f'])
  assert.deepEqual(data, { [THEME]: 'dark', [UNIT]: 'f' })
  assert.deepEqual(sent, [])
})

test('a tap while signed in is saved on the account, that setting only', () => {
  browser()
  syncSettings(user('a'))
  writeSetting('temp_unit', 'f')
  assert.deepEqual(sent, [patch({ temp_unit: 'f' })])
})

test('the cat roams until its owner switches it off, saved like the others', () => {
  browser()
  syncSettings(user('a'))
  assert.equal(readSetting('pet_roam'), 'on')
  writeSetting('pet_roam', 'off')
  assert.deepEqual(sent, [patch({ pet_roam: 'off' })])
  syncSettings({ ...user('a'), pet_roam: 'on' })
  assert.equal(readSetting('pet_roam'), 'on')
})

test('the account wins over this browser', () => {
  const data = browser({ [THEME]: 'dark', [UNIT]: 'f' })
  syncSettings(user('a', 'system', 'c'))
  assert.deepEqual(look(), ['system', 'c'])
  assert.equal(data[THEME + '.by'], 'a')
  assert.deepEqual(sent, [])
})

test('never chose anywhere: nothing is written or uploaded', () => {
  const data = browser({ theme: 'light' })
  syncSettings(user('a'))
  assert.deepEqual(look(), ['light', 'c'])
  assert.deepEqual(data, { theme: 'light' })
  assert.deepEqual(sent, [])
})

test('a guest who chose, then signs in to an account with no choice, brings it along in one request', () => {
  browser({ theme: 'dark', [UNIT]: 'f' })
  syncSettings(user('a'))
  assert.deepEqual(look(), ['dark', 'f'])
  assert.deepEqual(sent, [patch({ theme: 'dark', temp_unit: 'f' })])
  // It is a's now: b does not get it.
  syncSettings(null)
  syncSettings(user('b'))
  assert.deepEqual(look(), ['light', 'c'])
  assert.equal(sent.length, 1)
  // Only what the account lacks.
  browser({ [THEME]: 'dark', [UNIT]: 'f' })
  syncSettings(user('a', 'light'))
  assert.deepEqual(look(), ['light', 'f'])
  assert.deepEqual(sent, [patch({ temp_unit: 'f' })])
})

test('A signs out and B signs in: B never gets A\'s choice', () => {
  const data = browser({ theme: 'dark' })
  syncSettings(user('a', 'dark', 'f'))
  syncSettings(null)
  assert.deepEqual(look(), ['dark', 'f']) // signed out keeps the look
  syncSettings(user('b'))
  assert.deepEqual(look(), ['light', 'c'])
  assert.deepEqual(data, {})
  assert.deepEqual(sent, [])
  // B taps: saved for B. A comes back to A's own.
  writeSetting('theme', 'system')
  assert.deepEqual(sent, [patch({ theme: 'system' })])
  syncSettings(null)
  syncSettings(user('a', 'dark', 'f'))
  assert.deepEqual(look(), ['dark', 'f'])
  syncSettings(user('b', 'system'))
  assert.deepEqual(look(), ['system', 'c'])
  assert.equal(sent.length, 1)
})

test('A\'s session ends, the page reloads signed out, then B signs in', () => {
  const saved = browser()
  syncSettings(user('a'))
  writeSetting('theme', 'dark')
  browser(saved) // reload: nobody signed in, storage as A left it
  assert.equal(readSetting('theme'), 'dark')
  syncSettings(user('b'))
  assert.equal(readSetting('theme'), 'light')
  assert.deepEqual(sent, [])
})

test('a choice made signed out after someone left is the guest\'s own', () => {
  browser()
  syncSettings(user('a', 'dark'))
  syncSettings(null)
  writeSetting('theme', 'system')
  syncSettings(user('b'))
  assert.equal(readSetting('theme'), 'system')
  assert.deepEqual(sent, [patch({ theme: 'system' })])
})

test('a choice the account never received is sent again by the same person, never by another', () => {
  const saved = browser()
  syncSettings(user('a'))
  writeSetting('theme', 'dark') // say this request was lost
  browser(saved)
  syncSettings(user('a'))
  assert.equal(readSetting('theme'), 'dark')
  assert.deepEqual(sent, [patch({ theme: 'dark' })])
})

test('a stale copy of the same user does not undo a tap, a signed-in object without the fields uploads nothing new', () => {
  browser()
  const a = user('a', 'light')
  syncSettings(a)
  writeSetting('theme', 'dark')
  syncSettings({ username: 'a' })
  assert.equal(readSetting('theme'), 'dark')
  assert.deepEqual(sent, [patch({ theme: 'dark' }), patch({ theme: 'dark' })])
})

test('App lines the browser up with the signed-in user, keyed on every value', () => {
  const app = readFileSync(new URL('../../App.jsx', import.meta.url), 'utf8')
  assert.match(app, /useLayoutEffect\(\(\) => \{ syncSettings\(user\) \}, \[user\?\.username, user\?\.theme, user\?\.temp_unit, user\?\.pet_roam\]\)/)
})

test('the first-frame script in index.html agrees with readSetting', () => {
  const html = readFileSync(new URL('../../../index.html', import.meta.url), 'utf8')
  const script = html.match(/<script>([^<]*archbay\.theme[^<]*)<\/script>/)[1]
  const run = new Function('localStorage', 'matchMedia', 'document', script)
  const values = [undefined, 'light', 'dark', 'system', 'nope']
  for (const now of values) for (const old of values) for (const deviceDark of [false, true]) {
    const init = {}
    if (now) init[THEME] = now
    if (old) init.theme = old
    browser(init)
    const html = { dataset: {} }
    run(globalThis.localStorage, () => ({ matches: deviceDark }), { documentElement: html })
    const theme = readSetting('theme')
    const dark = theme === 'system' ? deviceDark : theme === 'dark'
    assert.equal(html.dataset.theme === 'dark', dark, JSON.stringify({ init, deviceDark }))
    assert.equal(html.dataset.bsTheme, html.dataset.theme)
  }
  // No choice is light whatever the device uses.
  browser()
  const page = { dataset: {} }
  run(globalThis.localStorage, () => ({ matches: true }), { documentElement: page })
  assert.deepEqual(page.dataset, {})
})

test('a localStorage that throws: the choice lasts for the visit', () => {
  browser()
  globalThis.localStorage = { getItem() { throw new Error('denied') }, setItem() { throw new Error('denied') }, removeItem() { throw new Error('denied') } }
  assert.deepEqual(look(), ['light', 'c'])
  writeSetting('temp_unit', 'f')
  writeSetting('theme', 'dark')
  assert.deepEqual(look(), ['dark', 'f'])
})
