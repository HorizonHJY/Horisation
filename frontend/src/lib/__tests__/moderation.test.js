import test from 'node:test'
import assert from 'node:assert/strict'
import { actionsFor, blockItems, canModerate, chatBlockState, errorKey, reportAge, REPORT_REASONS } from '../moderation.js'
import en from '../../i18n/en.js'
import zh from '../../i18n/zh.js'

test('guests and authors get no report or block', () => {
  assert.equal(canModerate(null, 'amy'), false)
  assert.equal(canModerate({ isGuest: true, username: 'g' }, 'amy'), false)
  assert.equal(canModerate({ username: 'amy' }, 'amy'), false)
  assert.equal(canModerate({ username: 'bob' }, 'amy'), true)
  assert.equal(canModerate({ username: 'bob' }, undefined), true)
})

test('anonymous content can be reported, its author cannot be blocked', () => {
  assert.deepEqual(blockItems({ target: { type: 'message', id: 'm1' } }), ['report'])
  assert.deepEqual(blockItems({ target: { type: 'message', id: 'm1' }, owner: 'amy' }), ['report', 'block'])
  assert.deepEqual(blockItems({ target: { type: 'user', id: 'amy' }, owner: 'amy', blocked: true }), ['report', 'unblock'])
  assert.deepEqual(blockItems({ target: { type: 'user', id: 'horizon' }, owner: 'horizon' }), ['report'])
  assert.deepEqual(blockItems({ owner: 'amy' }), ['block'])
})

test('a report about a person offers ignore and suspend only', () => {
  assert.deepEqual(actionsFor('user'), ['ignore', 'suspend'])
  assert.deepEqual(actionsFor('listing'), ['ignore', 'hide', 'delete', 'suspend'])
})

test('unknown error codes fall back to the generic line', () => {
  assert.equal(errorKey('report', 'SELF_REPORT'), 'moderation.report.errors.SELF_REPORT')
  assert.equal(errorKey('report', 'WHATEVER'), 'moderation.report.errors.generic')
  assert.equal(errorKey('block', undefined), 'moderation.block.errors.generic')
  assert.equal(errorKey('resolve', 'REPORT_CLOSED'), 'admin.reports.errors.REPORT_CLOSED')
})

test('report age switches to days after two days', () => {
  assert.deepEqual(reportAge(0.4), { unit: 'now', count: 0 })
  assert.deepEqual(reportAge(47.9), { unit: 'hours', count: 47 })
  assert.deepEqual(reportAge(49), { unit: 'days', count: 2 })
  assert.deepEqual(reportAge('x'), { unit: 'now', count: 0 })
})

test('a blocked chat says whose block it is', () => {
  assert.equal(chatBlockState(false, 'amy', [{ username: 'amy' }]), null)
  assert.equal(chatBlockState(true, 'amy', [{ username: 'amy' }]), 'mine')
  assert.equal(chatBlockState(true, 'amy', []), 'theirs')
})

test('every reason, type, action and error code has copy in both languages', () => {
  const at = (dict, path) => path.split('.').reduce((o, k) => o?.[k], dict)
  const keys = [
    ...REPORT_REASONS.map(r => `moderation.report.reasons.${r}`),
    ...['listing', 'wanted', 'sublet', 'task', 'message', 'wall_post', 'private_message', 'group_message', 'review', 'user'].map(k => `admin.reports.types.${k}`),
    ...['ignore', 'hide', 'delete', 'suspend'].flatMap(a => [`admin.reports.actions.${a}`, `admin.reports.confirm.${a}`]),
    ...['SELF_REPORT', 'TARGET_NOT_FOUND', 'INVALID_REPORT', 'x'].map(c => errorKey('report', c)),
    ...['SELF_BLOCK', 'ROOT_ACCOUNT', 'USER_NOT_FOUND', 'x'].map(c => errorKey('block', c)),
    ...['REPORT_CLOSED', 'REPORT_NOT_FOUND', 'ROOT_ACCOUNT', 'TARGET_NOT_FOUND', 'INVALID_DAYS', 'INVALID_ACTION', 'x'].map(c => errorKey('resolve', c)),
  ]
  for (const key of keys) for (const dict of [en, zh]) assert.equal(typeof at(dict, key), 'string', key)
})
