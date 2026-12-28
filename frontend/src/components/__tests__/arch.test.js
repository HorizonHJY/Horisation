import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { seasonAt } from '../arch/season.js'

const cases = JSON.parse(readFileSync(new URL('../../../../tests/arch_dates.json', import.meta.url)))
for (const [instant, search, expected] of cases) {
  test(`arch ${instant} ${search}`, () => {
    assert.equal(seasonAt({ now: new Date(instant), search }), expected)
  })
}

test('login restores only the season from a local next, with direct parameters and holidays first', () => {
  const now = new Date('2027-07-01T12:00:00Z')
  const preview = search => seasonAt({ now, search, login: true })
  assert.equal(preview('?next=%2Fmarket%3Fseason%3Dspring'), 'spring')
  assert.equal(preview('?next=%2Fmarket%3Fseason%3Dspring&season=none'), null)
  assert.equal(preview('?next=%2Fmarket%3Fseason%3Dspring&holiday=christmas'), null)
  assert.equal(preview('?next=https://example.com/?season=autumn'), 'summer')
})
