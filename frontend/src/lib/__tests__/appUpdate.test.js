// Run via `npm test`. Pure-helper tests for PWA update detection.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  BUST_PARAM, TYPING_IDLE_MS, assetFromHtml, bustedHref, buildIdOf,
  decideUpdateAction, hasDraft, isEditable, isNewBuild,
  isTypingInto, nextHref, shellProbeUrl,
} from '../appUpdate.js'

const INDEX = `<!DOCTYPE html><html><head>
  <link rel="stylesheet" href="/assets/index-ZZZ999.css">
  </head><body><div id="root"></div>
  <script type="module" crossorigin src="/assets/index-Ab12Cd_-.js"></script>
  </body></html>`

test('assetFromHtml picks the hashed entry script out of a built index.html', () => {
  assert.equal(assetFromHtml(INDEX), '/assets/index-Ab12Cd_-.js')
  // Also used on the live document's script src, which is absolute.
  assert.equal(assetFromHtml('https://archbay.app/assets/index-Qw9.js'), '/assets/index-Qw9.js')
  // A dev-server index has no hashed entry, and neither does junk.
  assert.equal(assetFromHtml('<script type="module" src="/src/main.jsx"></script>'), null)
  assert.equal(assetFromHtml(''), null)
  assert.equal(assetFromHtml(null), null)
  assert.equal(assetFromHtml(undefined), null)
})

test('buildIdOf returns the hash, and nothing for anything else', () => {
  assert.equal(buildIdOf('/assets/index-Ab12Cd.js'), 'Ab12Cd')
  assert.equal(buildIdOf('/assets/index-a_b-c.js'), 'a_b-c')
  assert.equal(buildIdOf('/src/main.jsx'), null)
  assert.equal(buildIdOf('/assets/index-Ab12Cd.js.map'), null)
  assert.equal(buildIdOf(null), null)
  assert.equal(buildIdOf(42), null)
})

test('isNewBuild needs both sides known: a failed probe is not an update', () => {
  assert.equal(isNewBuild('/assets/index-A.js', '/assets/index-B.js'), true)
  assert.equal(isNewBuild('/assets/index-A.js', '/assets/index-A.js'), false)
  assert.equal(isNewBuild('/assets/index-A.js', null), false)
  assert.equal(isNewBuild(null, '/assets/index-B.js'), false)
  assert.equal(isNewBuild(null, null), false)
})

const A = '/assets/index-AAA.js'
const B = '/assets/index-BBB.js'

test('decideUpdateAction refreshes a visible, idle app exactly once per build', () => {
  assert.equal(decideUpdateAction({ current: A, latest: B, pending: null }), 'reload')
  // The same build again after the reload marker was written: stop, show the
  // banner. This is the reload-loop guard.
  assert.equal(decideUpdateAction({ current: A, latest: B, pending: B }), 'banner')
  // A marker for some other build does not block the current one.
  assert.equal(decideUpdateAction({ current: A, latest: B, pending: '/assets/index-OLD.js' }), 'reload')
})

test('decideUpdateAction holds back while hidden or typing, and does nothing without news', () => {
  assert.equal(decideUpdateAction({ current: A, latest: B, pending: null, visible: false }), 'hold')
  assert.equal(decideUpdateAction({ current: A, latest: B, pending: null, typing: true }), 'hold')
  // Hidden/typing never beats the loop guard.
  assert.equal(decideUpdateAction({ current: A, latest: B, pending: B, typing: true }), 'banner')
  assert.equal(decideUpdateAction({ current: A, latest: A, pending: null }), 'none')
  assert.equal(decideUpdateAction({ current: A, latest: null, pending: null }), 'none')
  assert.equal(decideUpdateAction({ current: null, latest: B, pending: null }), 'none')
})

test('isEditable covers text fields and contenteditable, not toggles and buttons', () => {
  assert.equal(isEditable({ tagName: 'INPUT', type: 'text' }), true)
  assert.equal(isEditable({ tagName: 'input', type: 'search' }), true)
  assert.equal(isEditable({ tagName: 'INPUT' }), true)              // type defaults to text
  assert.equal(isEditable({ tagName: 'TEXTAREA' }), true)
  assert.equal(isEditable({ tagName: 'DIV', isContentEditable: true }), true)
  assert.equal(isEditable({ tagName: 'INPUT', type: 'checkbox' }), false)
  assert.equal(isEditable({ tagName: 'INPUT', type: 'file' }), false)
  assert.equal(isEditable({ tagName: 'SELECT' }), false)
  assert.equal(isEditable({ tagName: 'BUTTON' }), false)
  assert.equal(isEditable({ tagName: 'BODY', isContentEditable: false }), false)
  assert.equal(isEditable(null), false)
})

test('hasDraft is unsent text, in a field or in a contenteditable', () => {
  assert.equal(hasDraft({ tagName: 'TEXTAREA', value: 'half a sentence' }), true)
  assert.equal(hasDraft({ tagName: 'TEXTAREA', value: '' }), false)
  assert.equal(hasDraft({ tagName: 'DIV', isContentEditable: true, textContent: 'hi' }), true)
  assert.equal(hasDraft({ tagName: 'DIV', isContentEditable: true, textContent: ' \n ' }), false)
  assert.equal(hasDraft({ tagName: 'BUTTON', value: 'Send' }), false)
})

test('isTypingInto means a live keystroke or unsent text, not mere focus', () => {
  const NOW = 1_700_000_000_000
  const field = (value = '') => ({ tagName: 'TEXTAREA', value })
  // The case that caused the complaint: a page auto-focuses its first field
  // and nothing is typed. That must not postpone the update.
  assert.equal(isTypingInto(field(), { now: NOW }), false)
  assert.equal(isTypingInto(field(), { lastKeyAt: NOW - 1000, now: NOW }), true)
  assert.equal(isTypingInto(field(), { lastKeyAt: NOW - TYPING_IDLE_MS - 1, now: NOW }), false)
  // Stopped typing a while ago, but the text is still unsent.
  assert.equal(isTypingInto(field('draft'), { lastKeyAt: NOW - 60_000, now: NOW }), true)
  // Typing somewhere else entirely: focus is on no field at all.
  assert.equal(isTypingInto({ tagName: 'BODY' }, { lastKeyAt: NOW, now: NOW }), false)
  assert.equal(isTypingInto(null, { lastKeyAt: NOW, now: NOW }), false)
})

test('shellProbeUrl hits the no-store shell route, unique every call', () => {
  assert.equal(shellProbeUrl(1700000000000), '/?shell=1700000000000')
  assert.notEqual(shellProbeUrl(1), shellProbeUrl(2))
})

test('bustedHref keeps path, query and hash, and never stacks up markers', () => {
  assert.equal(
    bustedHref('https://archbay.app/market?tab=mine#top', 'BBB'),
    'https://archbay.app/market?tab=mine&_v=BBB#top',
  )
  // Refreshing twice replaces the marker instead of appending another one.
  const once = bustedHref('https://archbay.app/market', 'BBB')
  const twice = bustedHref(once, 'CCC')
  assert.equal(twice, 'https://archbay.app/market?_v=CCC')
  assert.equal((twice.match(new RegExp(`${BUST_PARAM}=`, 'g')) || []).length, 1)
  // Garbage in, same string out — the caller still gets a usable href.
  assert.equal(bustedHref('not a url', 'BBB'), 'not a url')
})

test('nextHref tags the target build and always produces a different URL', () => {
  assert.equal(nextHref('https://archbay.app/', B, 777), 'https://archbay.app/?_v=BBB')
  // No target (manual refresh from Settings): fall back to the clock.
  assert.equal(nextHref('https://archbay.app/', null, 777), 'https://archbay.app/?_v=777')
  // Retrying the same build from the same URL must still navigate somewhere new.
  assert.equal(nextHref('https://archbay.app/?_v=BBB', B, 777), 'https://archbay.app/?_v=777')
})
