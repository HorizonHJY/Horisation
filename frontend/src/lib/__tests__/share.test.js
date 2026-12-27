import test from 'node:test'
import assert from 'node:assert/strict'
import { shareLink } from '../share.js'

const page = { title: 'Mia', url: 'https://x.test/u/mia' }
const failWith = name => () => Promise.reject(Object.assign(new Error(name), { name }))

/** Run shareLink in a browser with this share() and clipboard; say what it did. */
async function run(share, writeText) {
  const copied = []
  const navigator = { share, clipboard: writeText === null ? undefined : { writeText: writeText || (async v => { copied.push(v) }) } }
  Object.defineProperty(globalThis, 'navigator', { value: navigator, configurable: true })
  return [await shareLink(page), copied]
}

test('the share sheet gets the title and the link, never a text', async () => {
  const seen = []
  assert.deepEqual(await run(async v => { seen.push(v) }), ['shared', []])
  assert.deepEqual(seen, [page])
})

test('closing the sheet, or tapping twice, copies nothing', async () => {
  for (const name of ['AbortError', 'InvalidStateError']) assert.deepEqual(await run(failWith(name)), ['cancelled', []])
})

test('no share sheet, or one the browser refuses: the link is copied', async () => {
  assert.deepEqual(await run(undefined), ['copied', [page.url]])
  assert.deepEqual(await run(failWith('NotAllowedError')), ['copied', [page.url]])
})

test('no clipboard either', async () => {
  assert.deepEqual(await run(undefined, failWith('NotAllowedError')), ['failed', []])
  assert.deepEqual(await run(undefined, null), ['failed', []])
})
