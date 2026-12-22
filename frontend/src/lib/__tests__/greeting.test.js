import test from 'node:test'
import assert from 'node:assert/strict'
import * as m from '../greeting.js'
test('greeting', () => {
  for (const h of [0, 11, 12, 17, 18, 23])
    assert.equal(
      m.greetingKey(h),
      'weather.greeting' + (h < 12 ? 'Morning' : h < 18 ? 'Afternoon' : 'Evening'),
    )
})
