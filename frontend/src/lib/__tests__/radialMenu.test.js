import { test } from 'node:test'
import assert from 'node:assert/strict'
import { RADIAL, arc, toolPositions, minDistance, radialLayout, placeMenu } from '../radialMenu.js'

const angle = p => Math.round(Math.atan2(-p.y, p.x) * 180 / Math.PI)
test('seeds fan over the top from nine to three and the tools never move', () => {
  assert.deepEqual(arc(0, 140), [])
  assert.deepEqual(arc(1, 140).map(angle), [90])
  assert.deepEqual(arc(7, 140).map(angle), [180, 150, 120, 90, 60, 30, 0])
  assert.ok(arc(7, 140).every(p => p.y <= 0.001))
  const tools = toolPositions()
  assert.deepEqual([angle(tools.shovel), angle(tools.close), angle(tools.hand)], [-120, -90, -60])
  for (const seeds of [0, 1, 7, 12]) for (const width of [320, 360, 390, 1440]) assert.deepEqual(radialLayout({ seeds, width }).tools, tools)
})
test('1, 7, 8 and 12 seeds fit a 360 and a 390 screen without touching', () => {
  for (const width of [360, 390]) for (const seeds of [1, 7, 8, 12]) {
    const layout = radialLayout({ seeds, width })
    const label = seeds + ' seeds at ' + width
    assert.equal(layout.mode, 'ring', label)
    assert.equal(layout.seeds.length, seeds, label)
    const points = [...layout.seeds, ...Object.values(layout.tools)]
    assert.ok(minDistance(points) >= RADIAL.button + RADIAL.gap - 0.01, label + ' gap ' + minDistance(points))
    // Nothing covers the centre text and the whole menu is narrower than the screen.
    assert.ok(points.every(p => Math.hypot(p.x, p.y) - RADIAL.button / 2 >= layout.centre - 0.01), label + ' centre')
    assert.ok(layout.box.right - layout.box.left <= width - 2 * RADIAL.margin, label + ' width')
    assert.ok(points.every(p => p.x - 26 >= layout.box.left && p.x + 26 <= layout.box.right && p.y - 26 >= layout.box.top && p.y + 26 <= layout.box.bottom), label + ' box')
    assert.ok(RADIAL.button >= 44)
  }
  assert.equal(radialLayout({ seeds: 7, width: 390 }).seeds.filter(p => Math.hypot(p.x, p.y) > 100).length, 7)
  const two = radialLayout({ seeds: 12, width: 390 })
  assert.deepEqual([two.seeds.filter(p => Math.hypot(p.x, p.y) > 100).length, two.seeds.filter(p => Math.hypot(p.x, p.y) < 100).length], [7, 5])
})
test('a screen too narrow for the rings scrolls the seeds instead of overlapping them', () => {
  const narrow = radialLayout({ seeds: 12, width: 320 })
  assert.equal(narrow.mode, 'scroll')
  assert.ok(narrow.rowWidth <= 320 - 2 * RADIAL.margin)
  assert.ok(narrow.rowY + 26 <= -narrow.centre, 'row clears the centre')
  assert.equal(radialLayout({ seeds: 13, width: 390 }).mode, 'scroll')
  assert.equal(radialLayout({ seeds: 0, width: 280 }).mode, 'ring')
})
test('the menu is nudged inward at every edge and below the top bar', () => {
  const viewport = { width: 390, height: 844 }
  for (const seeds of [1, 12]) {
    const { box } = radialLayout({ seeds, width: 390 })
    for (const anchor of [{ x: 60, y: 200 }, { x: 330, y: 800 }, { x: 195, y: 30 }, { x: 195, y: 420 }]) {
      const at = placeMenu({ anchor, box, viewport, insets: { top: 64, bottom: 20 } })
      assert.ok(at.x + box.left >= 8 - 0.5 && at.x + box.right <= 390 - 8 + 0.5, 'x ' + JSON.stringify(at))
      assert.ok(at.y + box.top >= 64 - 0.5 && at.y + box.bottom <= 844 - 20 + 0.5, 'y ' + JSON.stringify(at))
    }
    // A plot with room around it keeps the menu exactly on it.
    const roomy = placeMenu({ anchor: { x: 720, y: 450 }, box, viewport: { width: 1440, height: 900 } })
    assert.deepEqual(roomy, { x: 720, y: 450 })
  }
  // Taller than the screen: centre it rather than pick a side.
  assert.equal(placeMenu({ anchor: { x: 100, y: 0 }, box: { left: -50, right: 50, top: -300, bottom: 300 }, viewport: { width: 390, height: 400 } }).y, 200)
})
