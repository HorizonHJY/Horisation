import test from 'node:test'
import assert from 'node:assert/strict'
import { layoutFestival, lionPose, offstage, dancePlan, dancePose, BAR_H, LIFT, LION } from '../springFestival/layout.js'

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

test('the dancers land on pairs of posts and face the audience once per loop', () => {
  for (const [width, phone] of [[46, true], [62, true], [286, true], [1232, false]]) {
    const layout = layoutFestival(width, phone)
    const plan = dancePlan(layout)
    const landings = plan.hops.slice(0, -1)
    assert.equal(landings.filter(h => h.hold > 2).length, 1)
    for (const hop of landings) {
      const pose = dancePose(plan, hop.start + hop.flight)
      const post = Math.round((pose.x - lionPose(layout, 0).x) / layout.spacing)
      assert.ok(Math.abs(pose.y + pose.slope * plan.unit - layout.posts[post].h) < .01)
      assert.ok(Math.abs(pose.y - pose.slope * plan.unit - layout.posts[post + 1].h) < .01)
    }
    const face = dancePose(plan, plan.show + .51)
    assert.equal(face.turn, 0)
    assert.equal(face.blink, 1)
    assert.equal(dancePose(plan, plan.show + 1).x, face.x)
    assert.ok(dancePose(plan, plan.show + .72).shake > .5)
    assert.ok(dancePose(plan, plan.show + .87).shake < -.5)
    assert.equal(dancePose(plan, plan.show + 2.4).turn, 1)
  }
})

test('rightward at 60 fps, horn inside the bar, less than 300 ms offscreen', () => {
  for (const [width, phone] of [[46, true], [148, true], [286, true], [300, false], [1232, false]]) {
    const layout = layoutFestival(width, phone)
    const plan = dancePlan(layout)
    let previous = -Infinity
    let blank = 0
    for (let t = 0; t < plan.duration; t += 1 / 60) {
      const pose = dancePose(plan, t)
      assert.ok(pose.x >= previous)
      previous = pose.x
      const top = pose.y + (149 + Math.abs(pose.pitch) * 42 - pose.headY) * plan.unit
      assert.ok(top <= BAR_H)
      if (pose.x + layout.lion.w <= 0 || pose.x >= width) blank += 1000 / 60
    }
    assert.ok(blank < 300, `${width}px: ${blank}ms`)
    assert.deepEqual(dancePose(plan, plan.duration), dancePose(plan, 0))
  }
})
