// Run with: npm test (from frontend/) — plain ES modules, no bundler needed.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { PENDING_KEY, pendingKey, readPending, writePending, clearPending, resolveRevealed } from '../dailyReveal.js'

const TODAY = '2026-12-12'
const YESTERDAY = '2026-12-11'
const KEY = pendingKey({ username: 'alice', day: TODAY, card: 'fool' })

function fakeStorage(initial = {}) {
  const m = new Map(Object.entries(initial))
  return {
    getItem: k => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => m.set(k, String(v)),
    removeItem: k => m.delete(k),
    _map: m,
  }
}

test('pendingKey names the person, the day and the card; any gap means no key', () => {
  assert.equal(KEY, 'alice:2026-12-12:fool')
  assert.equal(pendingKey({ username: '', day: TODAY, card: 'fool' }), null)
  assert.equal(pendingKey({ username: 'alice', day: undefined, card: 'fool' }), null)
  assert.equal(pendingKey({ username: 'alice', day: TODAY, card: null }), null)
})

test('server says revealed: face up, nothing to resend, local marker dropped', () => {
  for (const local of [null, KEY, 'bob:2026-12-12:fool']) {
    assert.deepEqual(resolveRevealed({ server: true, local, key: KEY }),
      { revealed: true, resync: false, keepLocal: false })
  }
})

test('server says not revealed and nothing pending here: face down', () => {
  assert.deepEqual(resolveRevealed({ server: false, local: null, key: KEY }),
    { revealed: false, resync: false, keepLocal: false })
})

test('server says not revealed but this device flipped this card today: face up and resend once', () => {
  assert.deepEqual(resolveRevealed({ server: false, local: KEY, key: KEY }),
    { revealed: true, resync: true, keepLocal: true })
})

test("yesterday's unsynced flip does not open today's card; marker is stale", () => {
  const old = pendingKey({ username: 'alice', day: YESTERDAY, card: 'fool' })
  assert.deepEqual(resolveRevealed({ server: false, local: old, key: KEY }),
    { revealed: false, resync: false, keepLocal: false })
})

test('account switch on a shared browser: another person\'s unsent flip never opens or reports my card', () => {
  const alices = pendingKey({ username: 'alice', day: TODAY, card: 'fool' })
  const bobs = pendingKey({ username: 'bob', day: TODAY, card: 'tower' })
  // Alice flipped, the POST failed, she signed out; Bob signs in on the same browser.
  for (const server of [false, null]) {
    assert.deepEqual(resolveRevealed({ server, local: alices, key: bobs }),
      { revealed: false, resync: false, keepLocal: false }, `server=${server}`)
  }
  // Same person, same day, but the server dealt a different card: not the same flip.
  assert.deepEqual(resolveRevealed({ server: false, local: alices, key: pendingKey({ username: 'alice', day: TODAY, card: 'tower' }) }),
    { revealed: false, resync: false, keepLocal: false })
})

test('server unknown (offline): only this person\'s own flip of this card today counts', () => {
  assert.deepEqual(resolveRevealed({ server: null, local: KEY, key: KEY }),
    { revealed: true, resync: false, keepLocal: true })
  assert.deepEqual(resolveRevealed({ server: undefined, local: pendingKey({ username: 'alice', day: YESTERDAY, card: 'fool' }), key: KEY }),
    { revealed: false, resync: false, keepLocal: false })
  assert.deepEqual(resolveRevealed({ server: null, local: null, key: KEY }),
    { revealed: false, resync: false, keepLocal: false })
  // No key at all (signed out, malformed response): never face up from local alone.
  assert.deepEqual(resolveRevealed({ server: null, local: KEY, key: null }),
    { revealed: false, resync: false, keepLocal: false })
})

test('pending marker round-trips through storage and survives a broken storage', () => {
  const s = fakeStorage()
  assert.equal(readPending(s), null)
  writePending(s, KEY)
  assert.equal(s._map.get(PENDING_KEY), KEY)
  assert.equal(readPending(s), KEY)
  clearPending(s)
  assert.equal(readPending(s), null)
  writePending(s, null)                 // no key: nothing written
  assert.equal(readPending(s), null)

  const broken = { getItem() { throw new Error('private mode') }, setItem() { throw new Error('x') }, removeItem() { throw new Error('x') } }
  assert.equal(readPending(broken), null)
  assert.doesNotThrow(() => writePending(broken, KEY))
  assert.doesNotThrow(() => clearPending(broken))
  assert.equal(readPending(null), null)
  assert.doesNotThrow(() => clearPending(undefined))
})
