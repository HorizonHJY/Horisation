import { test } from 'node:test'
import assert from 'node:assert/strict'
import { loginErrorKey } from '../loginError.js'
import { translate } from '../../i18n/dict.js'

test('server codes map to their own keys', () => {
  assert.equal(loginErrorKey({ ok: false, status: 401, code: 'INVALID_CREDENTIALS' }), 'auth.invalidCredentials')
  assert.equal(loginErrorKey({ ok: false, status: 400, code: 'CREDENTIALS_REQUIRED' }), 'auth.credentialsRequired')
  assert.equal(loginErrorKey({ ok: false, status: 500, code: 'LOGIN_FAILED' }), 'auth.loginFailed')
})

test('an older server without a code falls back on the status', () => {
  assert.equal(loginErrorKey({ ok: false, status: 401, error: 'Invalid username or password' }), 'auth.invalidCredentials')
  assert.equal(loginErrorKey({ ok: false, status: 502 }), 'auth.loginFailed')
})

test('no status means the request never got an answer', () => {
  assert.equal(loginErrorKey({ ok: false, error: 'Network error' }), 'auth.connectionError')
  assert.equal(loginErrorKey(undefined), 'auth.connectionError')
})

test('every key the helper can return exists in both languages', () => {
  const keys = ['auth.invalidCredentials', 'auth.credentialsRequired', 'auth.loginFailed', 'auth.connectionError', 'auth.attemptCount']
  for (const lang of ['en', 'zh']) {
    for (const k of keys) {
      const s = translate(lang, k, { n: 2 })
      assert.ok(s && s !== k, `${lang} ${k} missing`)
    }
  }
  assert.notEqual(translate('zh', 'auth.invalidCredentials'), translate('en', 'auth.invalidCredentials'))
})
