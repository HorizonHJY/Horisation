import test from 'node:test'
import assert from 'node:assert/strict'
import { LOOKS, render } from '../cat3d.js'
import { CLIPS, ONCE, STAND, mix, poseAt } from '../catClips.js'

const look = LOOKS.tuxedo

test('every clip draws a whole cat, both ways, that never touches the canvas edge', () => {
  for (const clip of Object.keys(CLIPS)) for (const dir of [1, -1]) for (const share of [0, 0.3, 0.55, 0.8]) {
    const pose = poseAt(clip, share * (ONCE[clip] ?? 6), dir)
    for (const key of Object.keys(STAND)) assert.ok(Number.isFinite(pose[key]), `${clip}: ${key}`)
    const { data, w, h } = render(pose, look, 16)
    const at = `${clip} dir ${dir} at ${share}`
    let solid = 0, edge = 0
    for (let n = 0; n < w * h; n++) {
      if (data[n * 4 + 3] < 200) continue
      solid++
      if (n < w || n >= w * (h - 1) || n % w === 0 || n % w === w - 1) edge++
    }
    assert.ok(solid > w * h * 0.08, `${at}: ${solid} pixels`)
    assert.equal(edge, 0, at)
  }
})

test('facing left keeps the pose and swaps the sides', () => {
  const right = poseAt('groom', 1.5), left = poseAt('groom', 1.5, -1)
  assert.equal(left.by, right.ay)
  assert.equal(left.ay, right.by)
  assert.equal(left.yaw, -right.yaw)
  assert.equal(poseAt('sleep', 2, -1).marks[0][1], -poseAt('sleep', 2).marks[0][1])
})

test('a fade turns the short way round and ends on the second pose', () => {
  const spun = poseAt('spin', ONCE.spin), idle = poseAt('idle', 0)
  assert.ok(Math.abs(mix(spun, idle, 0.5).yaw - idle.yaw) < 0.1)
  for (const key of Object.keys(STAND)) assert.ok(Math.abs(mix(spun, idle, 1)[key] - idle[key]) < 1e-9, key)
})
