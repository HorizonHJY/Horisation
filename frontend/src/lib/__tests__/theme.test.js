import test from 'node:test'
import assert from 'node:assert/strict'
import { savedTheme, saveTheme } from '../theme.js'

const store = (init = {}) => ({
  data: { ...init },
  getItem(k) { return this.data[k] ?? null },
  setItem(k, v) { this.data[k] = v },
})

test('no choice follows the device; a light written by an older build is no choice', () => {
  assert.equal(savedTheme(store()), 'system')
  assert.equal(savedTheme(store({ theme: 'light' })), 'system')
  assert.equal(savedTheme(store({ 'archbay.theme': 'nope' })), 'system')
})

test('dark chosen with the old lever stays, until something else is chosen', () => {
  const s = store({ theme: 'dark' })
  assert.equal(savedTheme(s), 'dark')
  for (const theme of ['light', 'system', 'dark']) {
    saveTheme(theme, s)
    assert.equal(savedTheme(s), theme)
  }
})
