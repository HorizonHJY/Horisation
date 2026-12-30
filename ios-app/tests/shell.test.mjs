// What must stay true of the iOS shell, read from the files Xcode builds.
// No dependencies; runs with the site's `npm test` (frontend/package.json).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, existsSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const at = p => fileURLToPath(new URL(`../${p}`, import.meta.url))
const read = p => readFileSync(at(p), 'utf8')
const config = JSON.parse(read('capacitor.config.json'))
const plist = read('ios/App/App/Info.plist')
const project = read('ios/App/App.xcodeproj/project.pbxproj')

test('the shell opens the live site over https and nothing else', () => {
  assert.equal(config.server.url, 'https://horizonyhj.com')
  assert.equal(config.server.cleartext, false)
  assert.equal(config.server.allowNavigation, undefined)
  assert.doesNotMatch(plist, /NSAllowsArbitraryLoads/)
})

test('a failed load lands on the bundled offline page', () => {
  assert.equal(config.server.errorPath, 'offline.html')
  const page = read(`${config.webDir}/offline.html`)
  assert.match(page, /https:\/\/horizonyhj\.com\//)
  // Self-contained: no network is exactly when it is shown.
  assert.doesNotMatch(page, /<(script|link|img)[^>]+(src|href)=["']https?:/)
  assert.ok(existsSync(at(`${config.webDir}/index.html`)))
})

test('bundle id matches in the config and the project', () => {
  const ids = [...project.matchAll(/PRODUCT_BUNDLE_IDENTIFIER = ([^;]+);/g)].map(m => m[1])
  assert.ok(ids.length >= 2)
  for (const id of ids) assert.equal(id, config.appId)
})

test('Info.plist carries what App Store upload and photo pickers need', () => {
  for (const key of ['NSCameraUsageDescription', 'NSPhotoLibraryUsageDescription', 'NSPhotoLibraryAddUsageDescription']) {
    assert.match(plist, new RegExp(`<key>${key}</key>\\s*<string>[^<]{20,}</string>`), key)
  }
  assert.match(plist, /<key>ITSAppUsesNonExemptEncryption<\/key>\s*<false\/>/)
  assert.match(plist, new RegExp(`<key>CFBundleDisplayName</key>\\s*<string>${config.appName}</string>`))
})

test('privacy manifest is in the app target and declares no tracking', () => {
  const manifest = read('ios/App/App/PrivacyInfo.xcprivacy')
  assert.match(manifest, /<key>NSPrivacyTracking<\/key>\s*<false\/>/)
  assert.match(project, /PrivacyInfo\.xcprivacy in Resources \*\/,/)
})

test('app icon is one opaque 1024 px PNG', () => {
  const png = readFileSync(at('ios/App/App/Assets.xcassets/AppIcon.appiconset/AppIcon-512@2x.png'))
  assert.equal(png.readUInt32BE(16), 1024)
  assert.equal(png.readUInt32BE(20), 1024)
  assert.equal(png[25], 2, 'colour type 2 = RGB, no alpha (App Store rejects transparency)')
})
