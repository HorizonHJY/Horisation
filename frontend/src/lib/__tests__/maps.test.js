import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mapsUrl } from '../maps.js'

test('address becomes an encoded Google Maps search', () => {
  assert.equal(mapsUrl('8 Main St #2, St. Louis & é'),
    'https://www.google.com/maps/search/?api=1&query=8%20Main%20St%20%232%2C%20St.%20Louis%20%26%20%C3%A9')
})
