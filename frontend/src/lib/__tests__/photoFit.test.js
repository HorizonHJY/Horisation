import test from 'node:test'
import assert from 'node:assert/strict'
import { photoFit, croppedShare, COVER_ASPECT, COVER_MAX_CROPPED } from '../photoFit.js'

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

const coverFit = (w, h) => photoFit(w, h, COVER_ASPECT, COVER_MAX_CROPPED)

test('a 16:9 cover frame is filled by 16:9 photos, the upload crop included', () => {
  for (const [w, h] of [[16, 9], [1600, 900], [600, 338], [1920, 1080], [1280, 719]]) {
    assert.equal(coverFit(w, h), 'cover', `${w}×${h}`)
  }
})

test('4:3, square and portrait covers are shown whole in a 16:9 frame', () => {
  for (const [w, h] of [[4, 3], [1, 1], [2, 3], [600, 900], [3, 2], [21, 9]]) {
    assert.equal(coverFit(w, h), 'fit', `${w}×${h}`)
  }
})

test('a cover frame switches where filling would hide a tenth', () => {
  assert.equal(coverFit(1600, 1000), 'cover')    // 16:10 hides exactly 10 %
  assert.equal(coverFit(1600, 1001), 'fit')
  assert.equal(photoFit(1, 1, COVER_ASPECT), 'fit')            // limit left at the default third
  assert.equal(photoFit(4, 3, COVER_ASPECT), 'cover')
})

test('unknown or broken sizes stay cover', () => {
  assert.equal(photoFit(0, 0), 'cover')
  assert.equal(photoFit(undefined, 300), 'cover')
  assert.equal(photoFit(NaN, NaN), 'cover')
  assert.equal(coverFit(0, 0), 'cover')
})
