import test from 'node:test'
import assert from 'node:assert/strict'
import { cropField, FIELDS } from '../cropField.js'
import { fieldStage, SOWN_SHARE } from '../farm.js'

const CROPS = 'carrot wheat soybean corn rapeseed sunflower cotton strawberry watermelon grape mango durian'.split(' ')
const rows = [10, 35, 48, 60, 86] // the ridges of the soil picture, and 48: the furrow where a middle row of three stands

test('every crop has a field, and nothing stands on a bare or freshly sown plot', () => {
  assert.deepEqual(Object.keys(FIELDS).sort(), [...CROPS].sort())
  for (const crop of CROPS) {
    assert.deepEqual(cropField(crop, 'seed'), [])
    assert.deepEqual(cropField(crop, 'sown'), [])
    assert.ok(cropField(crop, 'ripe').length >= 1, crop)
  }
  assert.deepEqual(cropField('ghost', 'ripe'), [])
  assert.deepEqual(cropField(null, 'seed'), [])
})

test('every plant stands on a row, inside the diamond, and they are drawn back to front', () => {
  for (const crop of CROPS) for (const stage of ['sprout', 'growing', 'ripe']) {
    const plants = cropField(crop, stage)
    plants.forEach((plant, n) => {
      assert.ok(plant.tree || rows.some(v => Math.abs(v - plant.v) <= 3), `${crop} ${stage}: v ${plant.v} is a row`)
      assert.ok(plant.u >= 8 && plant.u <= 92, `${crop} ${stage}: u ${plant.u} is on the plot`)
      // Inside the diamond: |x - 50| + |y - 50| <= 50.
      assert.ok(Math.abs(plant.x - 50) + Math.abs(plant.y - 50) <= 50, `${crop} ${stage}: foot on the tile`)
      assert.equal(plant.n, n)
      if (n) assert.ok(plant.y >= plants[n - 1].y, `${crop} ${stage}: sorted by depth`)
    })
  }
})

test('seedlings are the same for every field crop; grown crops differ', () => {
  const seedlings = CROPS.filter(crop => !FIELDS[crop].tree).map(crop => JSON.stringify(cropField(crop, 'sprout')))
  assert.equal(new Set(seedlings).size, 1)
  assert.equal(cropField('carrot', 'sprout').length, 6)
  assert.equal(cropField('carrot', 'ripe').length, 9)
  assert.deepEqual(cropField('mango', 'ripe').map(p => [p.x, p.y, p.tree]), [[50, 50, true]])
  assert.equal(cropField(null, 'withered').length, 6)
})

test('field stage: the first share of the growth time is sown, then the art stage', () => {
  const now = Date.parse('2026-12-24T12:00:00Z'), hour = 3600000
  const grow = share => ({ crop: 'wheat', state: 'growing', planted_at: new Date(now - share * hour).toISOString(), ready_at: new Date(now + (1 - share) * hour).toISOString() })
  assert.equal(fieldStage(grow(0), now), 'sown')
  assert.equal(fieldStage(grow(SOWN_SHARE - .01), now), 'sown')
  assert.equal(fieldStage(grow(SOWN_SHARE + .01), now), 'sprout')
  assert.equal(fieldStage(grow(.5), now), 'growing')
  assert.equal(fieldStage({ crop: 'wheat', state: 'ripe' }, now), 'ripe')
  assert.equal(fieldStage({ crop: null, state: 'empty' }, now), 'seed')
  assert.equal(fieldStage({ crop: null, state: 'withered_cleared' }, now), 'withered')
  // A durian that has fruited stays a grown tree, never seeds again.
  assert.equal(fieldStage({ ...grow(0), crop: 'durian', durian: { fruits_taken: 1, next_fruit_at: new Date(now + hour).toISOString() } }, now), 'growing')
})
