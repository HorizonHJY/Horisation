// Run via `npm test`. When the app goes to the maintenance page, and back.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { MAINTENANCE_PATH, isMaintenanceResponse, maintenanceHref, safeNext } from '../maintenance.js'

test('only nginx\'s HTML 503 means the site is updating', () => {
  assert.equal(isMaintenanceResponse(503, 'text/html'), true)
  assert.equal(isMaintenanceResponse(503, null), true)
  // Flask's own 503s (AI cap / disabled / no key, push not configured) are JSON.
  assert.equal(isMaintenanceResponse(503, 'application/json'), false)
  assert.equal(isMaintenanceResponse(503, 'application/json; charset=utf-8'), false)
  assert.equal(isMaintenanceResponse(502, 'text/html'), false)
  assert.equal(isMaintenanceResponse(200, 'text/html'), false)
})

test('safeNext keeps same-origin paths and drops everything else', () => {
  assert.equal(safeNext('/home'), '/home')
  assert.equal(safeNext('/market?cat=books#top'), '/market?cat=books#top')
  for (const bad of [null, undefined, '', 'home', 'https://evil.example/', '//evil.example', '/\\evil.example',
    MAINTENANCE_PATH, `${MAINTENANCE_PATH}?from=app`]) {
    assert.equal(safeNext(bad), '/', String(bad))
  }
})

test('maintenanceHref carries the page to come back to', () => {
  const href = maintenanceHref('/market', '?cat=books', '#x')
  assert.equal(href, '/maintenance.html?from=app&next=%2Fmarket%3Fcat%3Dbooks%23x')
  assert.equal(new URLSearchParams(href.split('?')[1]).get('next'), '/market?cat=books#x')
  assert.equal(maintenanceHref(MAINTENANCE_PATH, '?from=app'), '/maintenance.html?from=app&next=%2F')
})
