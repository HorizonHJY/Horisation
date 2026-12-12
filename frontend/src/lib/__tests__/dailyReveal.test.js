// Run with: npm test (from frontend/) — plain ES modules, no bundler needed.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { PENDING_KEY, readPending, writePending, clearPending, resolveRevealed } from '../dailyReveal.js'

const TODAY = '2026-12-12'
const YESTERDAY = '2026-12-11'

function fakeStorage(initial = {}) {
  const m = new Map(Object.entries(initial))
  return {
    getItem: k => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => m.set(k, String(v)),
    removeItem: k => m.delete(k),
    _map: m,
  }
}

test('server says revealed: face up, nothing to resend, local marker dropped', () => {
  for (const local of [null, TODAY, YESTERDAY]) {
    assert.deepEqual(resolveRevealed({ server: true, local, day: TODAY }),
      { revealed: true, resync: false, keepLocal: false })
  }
})

test('server says not revealed and nothing pending here: face down', () => {
  assert.deepEqual(resolveRevealed({ server: false, local: null, day: TODAY }),
    { revealed: false, resync: false, keepLocal: false })
})

test('server says not revealed but this device flipped today: face up and resend once', () => {
  assert.deepEqual(resolveRevealed({ server: false, local: TODAY, day: TODAY }),
    { revealed: true, resync: true, keepLocal: true })
})

test("yesterday's unsynced flip does not open today's card; marker is stale", () => {
  assert.deepEqual(resolveRevealed({ server: false, local: YESTERDAY, day: TODAY }),
    { revealed: false, resync: false, keepLocal: false })
})

test('server unknown (offline): only a flip from today on this device counts', () => {
  assert.deepEqual(resolveRevealed({ server: null, local: TODAY, day: TODAY }),
    { revealed: true, resync: false, keepLocal: true })
  assert.deepEqual(resolveRevealed({ server: undefined, local: YESTERDAY, day: TODAY }),
    { revealed: false, resync: false, keepLocal: false })
  assert.deepEqual(resolveRevealed({ server: null, local: null, day: TODAY }),
    { revealed: false, resync: false, keepLocal: false })
  // No day at all (malformed response): never face up from local alone.
  assert.deepEqual(resolveRevealed({ server: null, local: TODAY, day: undefined }),
    { revealed: false, resync: false, keepLocal: false })
})

test('pending marker round-trips through storage and survives a broken storage', () => {
  const s = fakeStorage()
  assert.equal(readPending(s), null)
  writePending(s, TODAY)
  assert.equal(s._map.get(PENDING_KEY), TODAY)
  assert.equal(readPending(s), TODAY)
  clearPending(s)
  assert.equal(readPending(s), null)
  writePending(s, '')                 // no day: nothing written
  assert.equal(readPending(s), null)

  const broken = { getItem() { throw new Error('private mode') }, setItem() { throw new Error('x') }, removeItem() { throw new Error('x') } }
  assert.equal(readPending(broken), null)
  assert.doesNotThrow(() => writePending(broken, TODAY))
  assert.doesNotThrow(() => clearPending(broken))
  assert.equal(readPending(null), null)
  assert.doesNotThrow(() => clearPending(undefined))
})
