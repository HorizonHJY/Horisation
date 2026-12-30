import test from 'node:test'
import assert from 'node:assert/strict'
import { canDeleteAccount, deleteErrorKey } from '../deleteAccount.js'
import en from '../../i18n/en.js'
import zh from '../../i18n/zh.js'

test('needs the password and the exact word', () => {
  assert.equal(canDeleteAccount({ password: '', typed: 'DELETE', word: 'DELETE' }), false)
  assert.equal(canDeleteAccount({ password: 'x', typed: 'DELET', word: 'DELETE' }), false)
  assert.equal(canDeleteAccount({ password: 'x', typed: '', word: '' }), false)
  assert.equal(canDeleteAccount({ password: 'x', typed: ' delete ', word: 'DELETE' }), true)
  assert.equal(canDeleteAccount({ password: 'x', typed: en.profile.deleteAccount.confirmWord, word: en.profile.deleteAccount.confirmWord }), true)
  assert.equal(canDeleteAccount({ password: 'x', typed: zh.profile.deleteAccount.confirmWord, word: zh.profile.deleteAccount.confirmWord }), true)
})

test('every error code has copy in both languages', () => {
  assert.equal(deleteErrorKey('INVALID_PASSWORD'), 'profile.deleteAccount.errors.INVALID_PASSWORD')
  assert.equal(deleteErrorKey('WHATEVER'), 'profile.deleteAccount.errors.generic')
  for (const code of ['INVALID_PASSWORD', 'ROOT_ACCOUNT', 'TOO_MANY', 'generic']) {
    for (const dict of [en, zh]) assert.equal(typeof dict.profile.deleteAccount.errors[code], 'string', code)
  }
  for (const key of ['listings', 'readings', 'messages', 'shared', 'username']) {
    for (const dict of [en, zh]) assert.equal(typeof dict.profile.deleteAccount.bullet[key], 'string', key)
  }
})
