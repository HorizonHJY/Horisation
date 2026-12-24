// The travel planner groups by day, a bill by month, through one component.
import { test, after } from 'node:test'
import assert from 'node:assert/strict'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..')   // frontend/
const vite = await createServer({
  configFile: resolve(ROOT, 'vite.config.js'),
  root: ROOT,
  appType: 'custom',
  logLevel: 'error',
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true, include: [] },
})
after(() => vite.close())
const { default: ExpenseDateGroups } = await vite.ssrLoadModule('/src/components/ExpenseDateGroups.jsx')
const { LangProvider } = await vite.ssrLoadModule('/src/i18n/index.jsx')

const expenses = [
  { id: 'a', spentAt: '2026-12-01', amount: 4 }, { id: 'b', spentAt: '2026-12-03', amount: 5 },
  { id: 'c', spentAt: '2026-11-30', amount: 6 }, { id: 'd', spentAt: null, amount: 7 },
]
const render = (by, fold = {}) => {
  const html = renderToStaticMarkup(React.createElement(LangProvider, { user: null },
    React.createElement(ExpenseDateGroups, { expenses, by, ...fold, renderRow: e => React.createElement('b', { key: e.id }, e.id) })))
  return {
    labels: [...html.matchAll(/exp-date-group__date">([^<]*)</g)].map(m => m[1]),
    open: [...html.matchAll(/aria-expanded="(\w+)"/g)].map(m => m[1] === 'true'),
    rows: [...html.matchAll(/<b>(\w)<\/b>/g)].map(m => m[1]),
  }
}

test('by day (the default): one group per day, only the newest open', () => {
  assert.deepEqual(render(undefined), {
    labels: ['Dec 3, 2026', 'Dec 1, 2026', 'Nov 30, 2026', 'No date'],
    open: [true, false, false, false], rows: ['b'],
  })
})

test('by month: one group per month, only the newest open, newest day first', () => {
  assert.deepEqual(render('month'), {
    labels: ['December 2026', 'November 2026', 'No date'], open: [true, false, false], rows: ['b', 'a'],
  })
})

test('a page can hold the fold state: its choices win, the rest keep the default', () => {
  const setToggled = () => {}
  assert.deepEqual(render('month', { toggled: { '2026-11': true }, setToggled }).open, [true, true, false])
  assert.deepEqual(render('month', { toggled: { '2026-12': false }, setToggled }).open, [false, false, false])
})
