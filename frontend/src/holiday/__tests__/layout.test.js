import test from 'node:test'
import assert from 'node:assert/strict'
import { layoutFestival, lionPose, offstage, BAR_H, LIFT, LION } from '../springFestival/layout.js'

test('the posts run from one string of firecrackers to the other', () => {
  for (const [width, phone] of [[1100, false], [304, true]]) {
    const l = layoutFestival(width, phone)
    const left = l.posts[0].x - l.spacing / 2 - l.crackerW
    const right = width - l.crackerW - (l.posts[l.posts.length - 1].x + l.spacing / 2)
    assert.ok(left < l.spacing && right < l.spacing, `gap at an end: ${left}, ${right}`)
  }
})

test('the lion leaves on the right and comes in on the left, out of sight at both ends', () => {
  for (const [width, phone] of [[1100, false], [304, true], [62, true]]) {
    const l = layoutFestival(width, phone)
    const { enter, exit } = offstage(l)
    assert.ok(enter.x + l.lion.w <= 0)
    assert.ok(exit.x - (LION.chaser / LION.w) * l.lion.w >= width - 0.01, 'its firecrackers still show')
  }
})

test('a phone gap: smaller, still two lanterns', () => {
  const l = layoutFestival(62, true)
  assert.equal(l.mode, 'compact')
  assert.ok(l.posts.length >= 3, 'three posts, so there is one hop')
  assert.equal(l.lanterns.length, 2)
})

test('everything stays inside the track at every width', () => {
  for (let width = 0; width <= 1400; width += 3) {
    for (const phone of [true, false]) {
      const l = layoutFestival(width, phone)
      if (l.mode === 'none') continue
      const first = l.posts[0]
      const last = l.posts[l.posts.length - 1]
      assert.ok(first.x - l.spacing / 2 >= l.crackerW - 0.01, `posts under the left string at ${width}`)
      assert.ok(last.x + l.spacing / 2 <= width - l.crackerW + 0.01, `posts under the right string at ${width}`)
      for (const x of l.lanterns) assert.ok(x >= 0 && x + l.lanternW <= width, `lantern outside at ${width}`)
      // The lion on every pair of posts, at the top of a hop, is inside the bar.
      for (let i = 0; i + 1 < l.posts.length; i++) {
        const pose = lionPose(l, i)
        assert.ok(pose.x >= -0.01 && pose.x + l.lion.w <= width + 0.01, `lion outside at ${width}`)
        assert.ok(pose.y + l.lion.h + LIFT * l.scale <= BAR_H, `lion too high at ${width}`)
      }
    }
  }
})

test('no room means nothing is drawn', () => {
  assert.equal(layoutFestival(30, true).mode, 'none')
  assert.equal(layoutFestival(0, false).mode, 'none')
})

test('the lion tilts with the two posts it stands on', () => {
  const l = layoutFestival(1100, false)
  const up = lionPose(l, 0)      // 9 → 14: front is higher, so it leans back
  const down = lionPose(l, 1)    // 14 → 7
  assert.ok(up.tilt < 0 && down.tilt > 0)
  assert.equal(up.y, 11.5)
})
