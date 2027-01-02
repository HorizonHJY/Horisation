import test from 'node:test'
import assert from 'node:assert/strict'
import { cropRect, clampCenter, panBy, outputSize, drawBox, croppedName, clampZoom, minZoom, MAX_ZOOM } from '../cropMath.js'

const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} != ${b}`)

test('portrait photo into a 16:9 frame keeps full width, centred', () => {
  const r = cropRect({ nw: 3000, nh: 4000, aspect: 16 / 9 })
  near(r.sw, 3000); near(r.sh, 1687.5); near(r.sx, 0); near(r.sy, (4000 - 1687.5) / 2)
})

test('landscape photo into a square keeps full height', () => {
  const r = cropRect({ nw: 4000, nh: 3000, aspect: 1 })
  near(r.sw, 3000); near(r.sh, 3000); near(r.sx, 500); near(r.sy, 0)
})

test('from zoom 1 up the crop never leaves the picture', () => {
  for (const [cx, cy] of [[-1, -1], [2, 2], [0, 1], [1, 0]]) {
    for (const zoom of [1, 2.5, MAX_ZOOM, 99]) {
      const r = cropRect({ nw: 1200, nh: 1800, aspect: 16 / 9, zoom, cx, cy })
      assert.ok(r.sx >= 0 && r.sy >= 0)
      assert.ok(r.sx + r.sw <= 1200 + 1e-6 && r.sy + r.sh <= 1800 + 1e-6)
      near(r.sw / r.sh, 16 / 9)
    }
  }
})

const SHAPES = [[1200, 1200], [900, 1600], [1600, 900], [300, 4000], [4000, 300]]

test('fully zoomed out, the whole picture is in the middle of the frame', () => {
  for (const [nw, nh] of SHAPES) for (const aspect of [1, 16 / 9]) {
    const r = cropRect({ nw, nh, aspect, zoom: 0, cx: 0, cy: 1 })
    near(r.sx + r.sw / 2, nw / 2); near(r.sy + r.sh / 2, nh / 2)
    assert.ok(r.sw >= nw - 1e-6 && r.sh >= nh - 1e-6)
    near(r.sw / r.sh, aspect)
    near(Math.min(r.sw - nw, r.sh - nh), 0)        // and no smaller than that
  }
  assert.equal(minZoom({ nw: 1600, nh: 900, aspect: 16 / 9 }), 1)
})

test('fully zoomed out in a round frame, the corners are on the circle', () => {
  for (const [nw, nh] of SHAPES) {
    const r = cropRect({ nw, nh, aspect: 1, round: true, zoom: 0 })
    near(Math.hypot(nw, nh), r.sw)
    near(r.sx + r.sw / 2, nw / 2); near(r.sy + r.sh / 2, nh / 2)
  }
})

test('part way out, a tall picture still moves up and down', () => {
  const crop = { nw: 1000, nh: 4000, aspect: 1, zoom: 0.5 }
  assert.deepEqual(cropRect({ ...crop, cx: 0, cy: 0 }), { sx: -500, sy: 0, sw: 2000, sh: 2000 })
  near(panBy({ ...crop, cx: 0.5, cy: 0.5 }, 300, 100, 500).cx, 0.5)
  near(panBy({ ...crop, cx: 0.5, cy: 0.5 }, 300, 100, 500).cy, 0.5 - 400 / 4000)
})

test('from zoom 1 up the saved picture is covered to its last pixel', () => {
  for (const [nw, nh] of [[1711, 2279], [1170, 2532], ...SHAPES]) for (const aspect of [1, 16 / 9]) {
    for (const zoom of [1, 1.3, 2.468, 3.7]) for (const c of [0, 0.5, 1]) {
      const rect = cropRect({ nw, nh, aspect, zoom, cx: c, cy: c })
      const out = outputSize(rect, 1600)
      const [x, y, w, h] = drawBox({ nw, nh }, rect, out)
      assert.ok(x <= 0 && y <= 0 && x + w >= out.w && y + h >= out.h, `${nw}x${nh} ${aspect} ${zoom} ${c}`)
    }
  }
})

test('zoom is clamped and shrinks the source rectangle', () => {
  assert.equal(clampZoom(0.2), 1)
  assert.equal(clampZoom(0.2, 0.5), 0.5)
  assert.equal(clampZoom(50), MAX_ZOOM)
  assert.equal(clampZoom(NaN), 1)
  near(cropRect({ nw: 1000, nh: 1000, aspect: 1, zoom: 2 }).sw, 500)
})

test('clampCenter reports where the crop really is', () => {
  const c = clampCenter({ nw: 1000, nh: 2000, aspect: 1, zoom: 1, cx: 0.5, cy: 0 })
  near(c.cx, 0.5); near(c.cy, 0.25)
})

test('dragging the picture down reveals what is above, and stops at the edge', () => {
  const crop = { nw: 1000, nh: 2000, aspect: 1, zoom: 1, cx: 0.5, cy: 0.5 }
  const moved = panBy(crop, 0, 100, 500)          // 500 px frame shows 1000 src px
  near(moved.cy, 0.5 - 200 / 2000)
  near(moved.cx, 0.5)
  near(panBy(crop, 0, 99999, 500).cy, 0.25)
  near(panBy(crop, 0, -99999, 500).cy, 0.75)
})

test('output is capped at maxW and never upscaled', () => {
  assert.deepEqual(outputSize({ sw: 3000, sh: 1687.5 }, 1600), { w: 1600, h: 900 })
  assert.deepEqual(outputSize({ sw: 800, sh: 800 }, 1600), { w: 800, h: 800 })
  assert.deepEqual(outputSize({ sw: 0, sh: 0 }, 1600), { w: 0, h: 0 })
})

test('degenerate input yields an empty rectangle instead of NaN', () => {
  assert.deepEqual(cropRect({ nw: 0, nh: 0, aspect: 1 }), { sx: 0, sy: 0, sw: 0, sh: 0 })
})

test('exported file name always ends in .jpg', () => {
  assert.equal(croppedName('IMG_0012.PNG'), 'IMG_0012.jpg')
  assert.equal(croppedName('a.b.jpeg'), 'a.b.jpg')
  assert.equal(croppedName(''), 'image.jpg')
  assert.equal(croppedName('.png'), 'image.jpg')
})
