import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fmtCountdown } from '../countdown.js'

test('fmtCountdown keeps hours past 24 and pads minutes/seconds', () => {
  assert.equal(fmtCountdown(604800), '168:00:00')
  assert.equal(fmtCountdown(604799), '167:59:59')
  assert.equal(fmtCountdown(3661), '1:01:01')
  assert.equal(fmtCountdown(59), '0:00:59')
  assert.equal(fmtCountdown(0), '0:00:00')
})

test('fmtCountdown floors fractions and clamps junk to zero', () => {
  assert.equal(fmtCountdown(61.9), '0:01:01')
  assert.equal(fmtCountdown(-5), '0:00:00')
  assert.equal(fmtCountdown(undefined), '0:00:00')
  assert.equal(fmtCountdown('abc'), '0:00:00')
})
