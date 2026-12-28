// Run with: npm test (from frontend/). The nav map (five sections, Fun in
// three groups) and the rules of the phone's bottom switcher. Pure: no DOM.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'

import { NAV_ITEMS, NAV_SECTIONS } from '../../nav.js'
import { navAllowed, holds, sectionFor, dockFor, isUnder, DOCK_MIN } from '../navDock.js'
import { translate } from '../../i18n/dict.js'

const user = (role) => ({ username: role, role })
const paths = (dock) => dock && dock.items.map(i => i.to)
const section = (key) => NAV_SECTIONS.find(s => s.key === key)
const group = (key) => NAV_ITEMS.find(i => i.key === key)
const GROUPS = ['/fun/tests', '/fun/games', '/fun/party']

test('the map: five sections, Home included', () => {
  assert.deepEqual(NAV_SECTIONS.map(s => s.key), ['main', 'community', 'social', 'fun', 'toolkit'])
  assert.deepEqual(section('community').items.map(i => i.to), ['/market', '/tasks', '/sublets', '/fx'])
  assert.deepEqual(section('social').items.map(i => i.to), ['/friends', '/groups', '/feedback', '/places'])
  assert.deepEqual(section('fun').items.map(i => i.to), GROUPS)
  assert.deepEqual(section('toolkit').items.map(i => i.to), ['/hormemo', '/travel', '/bill-split'])
  assert.deepEqual(group('tests').items.map(i => i.to), ['/tarot', '/bazi', '/mbti'])
  assert.deepEqual(group('games').items.map(i => i.to), ['/pet', '/farm', '/fun/gomoku-online'])
  assert.deepEqual(group('party').items.map(i => i.to), ['/fun/truth-or-dare', '/fun/undercover', '/fun/cheese-thief', '/fun/poker'])
})

test('the rules of the map: at most five sections, five entries in each, five pages in a group; every section has an icon', () => {
  assert.ok(NAV_SECTIONS.length <= 5)
  for (const box of [...NAV_SECTIONS, ...NAV_ITEMS.filter(i => i.items)]) {
    assert.ok(box.icon, box.key)
    assert.ok(box.items.length <= 5, `${box.key} has ${box.items.length} entries`)
  }
})

test('no page sits in two places', () => {
  assert.equal(new Set(NAV_ITEMS.map(i => i.to)).size, NAV_ITEMS.length)
})

test('every page in a group has its card: a picture, and a line in both languages', () => {
  for (const { card, to } of NAV_ITEMS.filter(i => i.items).flatMap(g => g.items)) {
    assert.ok(existsSync(new URL(`../../../public/fun/${card}.webp`, import.meta.url)), `${to}: public/fun/${card}.webp`)
    for (const lang of ['en', 'zh']) assert.notEqual(translate(lang, `nav.card.${card}`), `nav.card.${card}`, `${lang}: ${to}`)
  }
})

test('a dock name is part of the full name, so what is seen is also what is read out', () => {
  for (const item of NAV_ITEMS.filter(i => i.dockLabel)) for (const lang of ['en', 'zh'])
    assert.ok(translate(lang, item.label).includes(translate(lang, item.dockLabel)), `${lang}: ${item.to}`)
})

test('every title, label and dock label exists in both languages', () => {
  const keys = [...NAV_SECTIONS.map(s => s.title), ...NAV_ITEMS.flatMap(i => [i.label, i.dockLabel].filter(Boolean))]
  for (const lang of ['en', 'zh']) for (const k of keys) {
    const text = translate(lang, k)
    assert.ok(text && text !== k, `${lang}: ${k}`)
  }
})

test('isUnder matches the page and pages below it, not a look-alike prefix', () => {
  assert.ok(isUnder('/places', '/places'))
  assert.ok(isUnder('/places/42', '/places'))
  assert.ok(!isUnder('/marketing', '/market'))
})

test('sectionFor finds the section, or null outside every section', () => {
  assert.equal(sectionFor('/market').key, 'community')
  assert.equal(sectionFor('/market/u/mia').key, 'community')
  assert.equal(sectionFor('/tarot/history').key, 'fun')
  assert.equal(sectionFor('/fun/undercover').key, 'fun')
  assert.equal(sectionFor('/fun/party').key, 'fun')
  assert.equal(sectionFor('/home').key, 'main')
  for (const p of ['/profile', '/admin', '/u/mia', '/login', '/']) assert.equal(sectionFor(p), null, p)
})

test('a group holds its pages: Farm lights Games, and nothing else', () => {
  assert.deepEqual(section('fun').items.filter(i => holds(i, '/farm')).map(i => i.key), ['games'])
  assert.deepEqual(section('fun').items.filter(i => holds(i, '/tarot/history')).map(i => i.key), ['tests'])
  assert.deepEqual(section('fun').items.filter(i => holds(i, '/fun/games')).map(i => i.key), ['games'])
})

test('horizon sees every page of every section and group, in menu order, current one marked', () => {
  const h = user('horizon')
  for (const box of [...NAV_SECTIONS.filter(s => s.key !== 'main'), ...NAV_ITEMS.filter(i => i.items)]) box.items.forEach((item, i) => {
    const d = dockFor(item.to, h)
    assert.equal(d.key, box.key, item.to)
    assert.equal(d.title, box.title || box.label, item.to)
    assert.deepEqual(paths(d), box.items.map(x => x.to), item.to)
    assert.equal(d.activeIndex, i, item.to)
  })
  assert.equal(dockFor('/fun', h), null)
  assert.equal(dockFor('/places/42', h).activeIndex, 3, 'a page below counts as its parent')
})

test('no bar on Home or outside the groups', () => {
  for (const p of ['/home', '/profile', '/admin', '/admin/system', '/u/mia'])
    assert.equal(dockFor(p, user('horizon')), null, p)
})

test('pages the viewer may not open are dropped, by the sidebar gate', () => {
  // Pet: horizon only
  assert.equal(dockFor('/farm', user('horizon')).items.length, 3)
  assert.deepEqual(paths(dockFor('/farm', user('admin'))), ['/farm', '/fun/gomoku-online'])
  // billSplit: vip and above
  assert.deepEqual(paths(dockFor('/hormemo', user('user'))), ['/hormemo', '/travel'])
  assert.equal(dockFor('/hormemo', user('user')).activeIndex, 0)
  assert.equal(dockFor('/travel', user('vip')).items.length, 3)
  for (const s of NAV_SECTIONS) for (const role of ['horizon', 'admin', 'svip', 'vip', 'user', null]) {
    const u = role && user(role)
    const d = dockFor(s.items[0].to, u)
    const menu = s.items.filter(i => navAllowed(i, u)).map(i => i.to)
    if (d) assert.deepEqual(paths(d), menu, `${role}, ${s.key}: the bar and the menu agree`)
  }
})

test('Online Gomoku is open to every signed-in role, and to no guest', () => {
  const item = NAV_ITEMS.find(i => i.to === '/fun/gomoku-online')
  for (const role of ['horizon', 'admin', 'svip', 'vip', 'user']) {
    assert.ok(navAllowed(item, user(role)), `${role}: in the menu`)
    const d = dockFor('/fun/gomoku-online', user(role))
    assert.deepEqual(paths(d), role === 'horizon' ? ['/pet', '/farm', '/fun/gomoku-online'] : ['/farm', '/fun/gomoku-online'], role)
    assert.equal(paths(d)[d.activeIndex], '/fun/gomoku-online', role)
  }
  assert.equal(navAllowed(item, null), false)
  assert.equal(dockFor('/fun/gomoku-online', null), null)
})

test('Farm is open to every signed-in role, and to no guest', () => {
  const item = NAV_ITEMS.find(i => i.to === '/farm')
  for (const role of ['horizon', 'admin', 'svip', 'vip', 'user']) assert.ok(navAllowed(item, user(role)), role)
  assert.deepEqual(paths(dockFor('/farm', user('user'))), ['/farm', '/fun/gomoku-online'])
  assert.equal(navAllowed(item, null), false)
})

test('a page the viewer may not open gets no bar at all', () => {
  assert.equal(dockFor('/pet', user('user')), null)
  assert.equal(dockFor('/farm', null), null)
  assert.equal(dockFor('/friends', null), null)
})

test('a guest: the community pages, the three tests, and of the groups only Tests', () => {
  assert.deepEqual(paths(dockFor('/market', null)), ['/market', '/tasks', '/sublets', '/fx'])
  assert.deepEqual(paths(dockFor('/tarot', null)), ['/tarot', '/bazi', '/mbti'])
  assert.deepEqual(GROUPS.filter(to => navAllowed(NAV_ITEMS.find(i => i.to === to), null)), ['/fun/tests'])
  assert.equal(dockFor('/fun/tests', null), null)
  assert.equal(dockFor('/feedback', null), null)
  assert.equal(dockFor('/fun/truth-or-dare', null), null)
})

test('fewer than two pages left means no bar; there is no upper limit', () => {
  const I = (to, extra) => ({ to, label: 'x', guest: true, ...extra })
  assert.equal(DOCK_MIN, 2)
  assert.equal(dockFor('/a', null, [{ key: 'k', title: 't', items: [I('/a'), I('/b', { roleOnly: 'horizon' })] }]), null)
  const seven = [{ key: 'k', title: 't', items: ['/a', '/b', '/c', '/d', '/e', '/f', '/g'].map(p => I(p)) }]
  assert.equal(dockFor('/a', null, seven).items.length, 7)
  assert.equal(dockFor('/g', null, seven).activeIndex, 6)
})

test('navAllowed: guest flag, feature flag, roleOnly', () => {
  assert.equal(navAllowed({ to: '/x' }, null), false)
  assert.equal(navAllowed({ to: '/x', guest: true }, null), true)
  assert.equal(navAllowed({ to: '/x', feature: 'billSplit' }, user('user')), false)
  assert.equal(navAllowed({ to: '/x', feature: 'billSplit' }, user('vip')), true)
  assert.equal(navAllowed({ to: '/x', roleOnly: 'horizon' }, user('admin')), false)
  assert.equal(navAllowed({ to: '/x', roleOnly: 'horizon' }, user('horizon')), true)
})
