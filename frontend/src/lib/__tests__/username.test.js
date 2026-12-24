import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { USERNAME_MIN, USERNAME_MAX, usernameProblem, usernameStatus, checkFromResponse } from '../username.js'
import { translate } from '../../i18n/dict.js'

const ZH_NAME = '\u5c0f\u660e\u540c\u5b66'

test('names inside the rule pass', () => {
  for (const name of ['abc', 'A_1', 'horizon_2026', '___', '123', 'a'.repeat(20)]) {
    assert.equal(usernameProblem(name), null, name)
  }
})

test('names outside the rule get the server codes', () => {
  const cases = [
    ['', 'USERNAME_REQUIRED'],
    [undefined, 'USERNAME_REQUIRED'],
    ['ab', 'USERNAME_TOO_SHORT'],
    ['a'.repeat(21), 'USERNAME_TOO_LONG'],
    [ZH_NAME, 'USERNAME_INVALID_CHARS'],
    ['two words', 'USERNAME_INVALID_CHARS'],
    [' abc', 'USERNAME_INVALID_CHARS'],
    ['abc\n', 'USERNAME_INVALID_CHARS'],
    ['a.b-c', 'USERNAME_INVALID_CHARS'],
    ['\uff41\uff42\uff43', 'USERNAME_INVALID_CHARS'],
    ['caf\u00e9', 'USERNAME_INVALID_CHARS'],
  ]
  for (const [name, code] of cases) assert.equal(usernameProblem(name)?.code, code, JSON.stringify(name))
  assert.deepEqual(usernameProblem('ab').params, { min: USERNAME_MIN })
  assert.deepEqual(usernameProblem('a'.repeat(30)).params, { max: USERNAME_MAX })
})

test('the limits match the server module', () => {
  const py = readFileSync(new URL('../../../../Backend/Service/username.py', import.meta.url), 'utf8')
  assert.equal(Number(py.match(/^USERNAME_MIN = (\d+)$/m)[1]), USERNAME_MIN)
  assert.equal(Number(py.match(/^USERNAME_MAX = (\d+)$/m)[1]), USERNAME_MAX)
  assert.ok(py.includes("r'[A-Za-z0-9_]+'"))
})

test('the line under the field: rule, problem, waiting, verdict', () => {
  assert.deepEqual(usernameStatus('', 'CODE', null),
    { tone: 'hint', key: 'auth.usernameRule', params: { min: USERNAME_MIN, max: USERNAME_MAX } })
  // A broken rule is said at once, with or without an invite code or an old answer.
  assert.equal(usernameStatus(ZH_NAME, '', null).key, 'errors.USERNAME_INVALID_CHARS')
  assert.equal(usernameStatus('ab', 'CODE', { state: 'available' }).tone, 'bad')
  assert.equal(usernameStatus('good_name', '', null).key, 'auth.usernameNeedsInvite')
  assert.equal(usernameStatus('good_name', 'CODE', null).key, 'auth.usernameChecking')
  assert.equal(usernameStatus('good_name', 'CODE', { state: 'checking' }).tone, 'wait')
  assert.deepEqual(usernameStatus('good_name', 'CODE', { state: 'available' }),
    { tone: 'ok', key: 'auth.usernameAvailable' })
  assert.deepEqual(usernameStatus('good_name', 'CODE', { state: 'unavailable', code: 'USERNAME_TAKEN' }),
    { tone: 'bad', key: 'errors.USERNAME_TAKEN', params: undefined })
  assert.equal(usernameStatus('good_name', 'CODE', { state: 'invite' }).key, 'auth.usernameNeedsValidInvite')
  assert.equal(usernameStatus('good_name', 'CODE', { state: 'limited' }).key, 'auth.usernameCheckLimited')
  assert.equal(usernameStatus('good_name', 'CODE', { state: 'offline' }).key, 'auth.usernameCheckOffline')
})

test('server answers become check states', () => {
  assert.deepEqual(checkFromResponse({ ok: true, available: true }), { state: 'available' })
  assert.deepEqual(checkFromResponse({ ok: true, available: false, code: 'USERNAME_TAKEN' }),
    { state: 'unavailable', code: 'USERNAME_TAKEN', params: undefined })
  assert.equal(checkFromResponse({ ok: false, status: 429, code: 'RATE_LIMITED' }).state, 'limited')
  assert.equal(checkFromResponse({ ok: false, status: 403, code: 'INVITE_INVALID' }).state, 'invite')
  assert.equal(checkFromResponse({ ok: false, error: 'Network error' }).state, 'offline')
  assert.equal(checkFromResponse(undefined).state, 'offline')
})

test('every key and code exists in both languages and is translated', () => {
  const keys = [
    'auth.usernameRule', 'auth.usernameNeedsInvite', 'auth.usernameNeedsValidInvite', 'auth.usernameChecking',
    'auth.usernameAvailable', 'auth.usernameCheckLimited', 'auth.usernameCheckOffline', 'auth.displayNameHint',
    'admin.create.usernameHint',
    ...['USERNAME_REQUIRED', 'USERNAME_TOO_SHORT', 'USERNAME_TOO_LONG', 'USERNAME_INVALID_CHARS', 'USERNAME_TAKEN',
      'INVITE_REQUIRED', 'INVITE_INVALID', 'SIGNUP_FIELDS_REQUIRED', 'CREDENTIALS_REQUIRED', 'INVALID_ROLE',
      'REGISTRATION_FAILED', 'RATE_LIMITED', 'INVALID_JSON'].map(c => `errors.${c}`),
  ]
  for (const k of keys) {
    const en = translate('en', k, { min: 3, max: 20 })
    const zh = translate('zh', k, { min: 3, max: 20 })
    assert.ok(en && en !== k, `en ${k} missing`)
    assert.ok(zh && zh !== k, `zh ${k} missing`)
    assert.notEqual(en, zh, `${k} is not translated`)
    assert.ok(!/[{}]/.test(en + zh), `${k} has an unfilled placeholder`)
  }
})
