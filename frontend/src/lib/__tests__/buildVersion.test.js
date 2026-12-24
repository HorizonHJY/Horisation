// Run via `npm test`. The number stamped into the bundle (__APP_VERSION__,
// the fallback Settings shows and what crash reports carry) must be the
// repo-root release.json, the file the deploy records in app_releases.
// Before 2026-12-23 it came from frontend/package.json and sat at 1.0.1
// while the version history moved on to 1.0.76.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { loadConfigFromFile } from 'vite'

const FRONTEND = resolve(dirname(fileURLToPath(import.meta.url)), '../../..')
const json = (...parts) => JSON.parse(readFileSync(resolve(FRONTEND, ...parts), 'utf-8'))
const release = json('..', 'release.json')
const pkg = json('package.json')
const lock = json('package-lock.json')

test('the build is stamped with release.json, not package.json', async () => {
  const { config } = await loadConfigFromFile(
    { command: 'build', mode: 'production' }, resolve(FRONTEND, 'vite.config.js'), FRONTEND, 'silent')
  assert.match(release.version, /^\d+\.\d+\.\d{2}$/)
  assert.equal(config.define.__APP_VERSION__, JSON.stringify(release.version))
  assert.notEqual(config.define.__APP_VERSION__, JSON.stringify(pkg.version))
})

test('package.json carries a placeholder nobody can mistake for the site version', () => {
  assert.equal(pkg.version, '0.0.0')
  assert.equal(lock.version, '0.0.0')
  assert.equal(lock.packages[''].version, '0.0.0')
  assert.match(pkg.description, /release\.json/)
})

test('no source file reads the version from package.json', () => {
  for (const file of ['vite.config.js', 'src/pages/Profile.jsx', 'src/components/ErrorBoundary.jsx']) {
    const text = readFileSync(resolve(FRONTEND, file), 'utf-8')
    assert.doesNotMatch(text, /['"`]\.{1,2}\/(\.\.\/)*package\.json['"`]/, file)
    assert.doesNotMatch(text, /1\.0\.1(?!\d)/, file)
  }
})
