import test from 'node:test'
import assert from 'node:assert/strict'
import { nearestScroll } from '../revealCaret.js'

test('a caret already in view leaves the field where it is', () => {
  assert.equal(nearestScroll(50, 100, 60, 90), 50)
  assert.equal(nearestScroll(0, 100, 0, 100), 0)
})

test('a caret past either edge comes just into view', () => {
  assert.equal(nearestScroll(0, 100, 280, 310), 210)
  assert.equal(nearestScroll(500, 100, 280, 310), 280)
})

test('at the start of the text there is nothing before it to show', () => {
  assert.equal(nearestScroll(40, 100, -20, 20), 0)
})

test('where both do not fit, the start wins', () => {
  assert.equal(nearestScroll(0, 20, 100, 150), 100)
})
