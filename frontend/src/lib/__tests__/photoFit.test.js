import test from 'node:test'
import assert from 'node:assert/strict'
import { photoFit, croppedShare } from '../photoFit.js'

test('phone portraits and squares fill the 4:5 frame', () => {
  for (const [w, h] of [[4, 5], [3, 4], [2, 3], [9, 16], [1, 1], [1080, 1350]]) {
    assert.equal(photoFit(w, h), 'cover', `${w}:${h}`)
  }
})

test('landscape photos are shown whole', () => {
  for (const [w, h] of [[4, 3], [3, 2], [16, 9], [4032, 3024], [2, 1]]) {
    assert.equal(photoFit(w, h), 'fit', `${w}:${h}`)
  }
})

test('a very long screenshot is shown whole too', () => {
  assert.equal(photoFit(1170, 2532), 'fit')      // 9:19.5
  assert.equal(photoFit(1, 4), 'fit')
})

test('the switch is where cover would hide a third of the picture', () => {
  assert.equal(photoFit(120, 100), 'cover')      // exactly 1/3 hidden
  assert.equal(photoFit(121, 100), 'fit')
  assert.ok(Math.abs(croppedShare(16, 9) - 0.55) < 1e-9)
  assert.equal(croppedShare(4, 5), 0)
})

test('unknown or broken sizes stay cover', () => {
  assert.equal(photoFit(0, 0), 'cover')
  assert.equal(photoFit(undefined, 300), 'cover')
  assert.equal(photoFit(NaN, NaN), 'cover')
})
