// Run with: npm test (from frontend/). The nav map (five sections, Fun in
// three groups) and the rules of the phone's bottom bar. Pure: no DOM.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'

import { NAV_ITEMS, NAV_SECTIONS } from '../../nav.js'
import { navAllowed, holds, sectionsFor, dockFor, countIn, inSettings, isUnder, parentOf } from '../navDock.js'
import { translate } from '../../i18n/dict.js'

const user = (role) => ({ username: role, role })
const paths = (dock) => dock.items.map(i => i.to)
const rows = (dock) => dock.menu.map(i => i.key)
const section = (key) => NAV_SECTIONS.find(s => s.key === key)
const group = (key) => NAV_ITEMS.find(i => i.key === key)
const GROUPS = ['/fun/tests', '/fun/games', '/fun/party']
const SECTIONS = ['/market', '/friends', '/fun/tests', '/hormemo']   // where a tap on a section lands

test('the map: five sections, Home included', () => {
  assert.deepEqual(NAV_SECTIONS.map(s => s.key), ['main', 'community', 'social', 'fun', 'toolkit'])
  assert.deepEqual(section('community').items.map(i => i.to), ['/market', '/tasks', '/sublets', '/fx'])
  assert.deepEqual(section('social').items.map(i => i.to), ['/friends', '/feedback', '/places'])
  assert.deepEqual(section('fun').items.map(i => i.to), GROUPS)
  assert.deepEqual(section('toolkit').items.map(i => i.to), ['/hormemo', '/travel', '/bill-split'])
  assert.deepEqual(group('tests').items.map(i => i.to), ['/tarot', '/bazi', '/mbti'])
  assert.deepEqual(group('games').items.map(i => i.to), ['/pet', '/farm', '/fun/gomoku-online', '/fun/cat-puzzle'])
  assert.deepEqual(group('party').items.map(i => i.to), ['/fun/truth-or-dare', '/fun/undercover', '/fun/cheese-thief', '/fun/cat-king', '/fun/poker'])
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

test('the settings pages: Settings and the admin pages', () => {
  for (const p of ['/profile', '/admin', '/admin/system']) assert.ok(inSettings(p), p)
  for (const p of ['/home', '/u/mia', '/profiles']) assert.ok(!inSettings(p), p)
})

test('a group holds its pages: Farm lights Games, and nothing else', () => {
  assert.deepEqual(section('fun').items.filter(i => holds(i, '/farm')).map(i => i.key), ['games'])
  assert.deepEqual(section('fun').items.filter(i => holds(i, '/tarot/history')).map(i => i.key), ['tests'])
  assert.deepEqual(section('fun').items.filter(i => holds(i, '/fun/games')).map(i => i.key), ['games'])
})

test('in a section: its entries in menu order, the current one marked, its name under the logo', () => {
  const h = user('horizon')
  for (const s of NAV_SECTIONS.filter(s => s.key !== 'main')) s.items.forEach((item, i) => {
    const d = dockFor(item.to, h)
    assert.deepEqual([d.key, d.label, d.activeIndex], [s.key, s.title, i], item.to)
    assert.deepEqual(paths(d), s.items.map(x => x.to), item.to)
  })
  assert.equal(dockFor('/places/42', h).activeIndex, 2, 'a page below counts as its parent')
})

test('a test, a game or a party game shows the three groups, its own marked', () => {
  GROUPS.forEach((to, i) => {
    for (const page of NAV_ITEMS.find(x => x.to === to).items) {
      const d = dockFor(page.to, user('horizon'))
      assert.deepEqual([d.key, paths(d).join(), d.activeIndex], ['fun', GROUPS.join(), i], page.to)
    }
  })
  assert.equal(dockFor('/tarot/history', user('user')).activeIndex, 0)
})

test('outside every section: the four sections, none marked, each on its first page', () => {
  for (const [p, key] of [['/home', 'main'], ['/u/mia', null], ['/fun', null], ['/profile', 'settings'], ['/admin/system', 'settings']]) {
    const d = dockFor(p, user('horizon'))
    assert.deepEqual([d.key, paths(d).join(), d.activeIndex], [key, SECTIONS.join(), -1], p)
  }
  assert.equal(dockFor('/profile', user('user')).label, 'nav.settings')
})

test('the menu: Home, the sections, Settings last; a guest has no Settings', () => {
  assert.deepEqual(rows(dockFor('/market', user('user'))), ['main', 'community', 'social', 'fun', 'toolkit', 'settings'])
  assert.deepEqual(rows(dockFor('/market', null)), ['main', 'community', 'social', 'fun', 'toolkit'])
  for (const role of ['horizon', 'admin', 'svip', 'vip', 'user', null]) for (const row of dockFor('/home', role && user(role)).menu.filter(r => r.items))
    assert.ok(navAllowed(row.items.find(i => i.to === row.to), role && user(role)), `${role}: ${row.key} opens a page they may open`)
})

test('counts add up over a section, groups included', () => {
  const counts = { '/friends': 3, '/feedback': 2, '/farm': 4 }
  const at = (key) => countIn(sectionsFor(user('horizon')).find(s => s.key === key), counts)
  assert.deepEqual([at('social'), at('fun'), at('community')], [5, 4, 0])
  assert.equal(countIn({ to: '/friends' }, counts), 3)
})

test('entries the viewer may not open are dropped, by the sidebar gate', () => {
  // billSplit: vip and above
  assert.deepEqual(paths(dockFor('/hormemo', user('user'))), ['/hormemo', '/travel'])
  assert.equal(dockFor('/travel', user('vip')).items.length, 3)
  for (const role of ['horizon', 'admin', 'svip', 'vip', 'user', null]) {
    const u = role && user(role)
    for (const s of sectionsFor(u)) assert.deepEqual(s.items.map(i => i.to), section(s.key).items.filter(i => navAllowed(i, u)).map(i => i.to), `${role}, ${s.key}`)
  }
})

test('Pet, Farm and Online Gomoku are open to every signed-in role, none to a guest', () => {
  const item = (to) => NAV_ITEMS.find(i => i.to === to)
  for (const role of ['horizon', 'admin', 'svip', 'vip', 'user']) {
    for (const to of ['/pet', '/farm', '/fun/gomoku-online', '/fun/cat-puzzle']) assert.ok(navAllowed(item(to), user(role)), `${role}: ${to}`)
  }
  for (const to of ['/farm', '/fun/gomoku-online', '/pet']) assert.equal(navAllowed(item(to), null), false, to)
})

test('a guest: the community pages, the board, Travel, and of Fun only Tests', () => {
  assert.deepEqual(paths(dockFor('/market', null)), ['/market', '/tasks', '/sublets', '/fx'])
  assert.deepEqual(paths(dockFor('/feedback', null)), ['/feedback'])
  assert.deepEqual(paths(dockFor('/tarot', null)), ['/fun/tests'])
  assert.deepEqual(paths(dockFor('/travel', null)), ['/travel'])
})

test('navAllowed: guest flag, feature flag, roleOnly', () => {
  assert.equal(navAllowed({ to: '/x' }, null), false)
  assert.equal(navAllowed({ to: '/x', guest: true }, null), true)
  assert.equal(navAllowed({ to: '/x', feature: 'billSplit' }, user('user')), false)
  assert.equal(navAllowed({ to: '/x', feature: 'billSplit' }, user('vip')), true)
  assert.equal(navAllowed({ to: '/x', roleOnly: 'horizon' }, user('admin')), false)
  assert.equal(navAllowed({ to: '/x', roleOnly: 'horizon' }, user('horizon')), true)
})

test('the back button: a page under another one leads to it, a page on the dock leads nowhere', () => {
  const to = (path) => parentOf(path)?.to ?? null
  for (const i of NAV_ITEMS) {
    if (!i.items) assert.equal(to(i.to), NAV_ITEMS.find(g => g.items?.includes(i))?.to ?? null, i.to)
  }
  for (const path of [...GROUPS, '/home', '/profile', '/travel/guides', '/places', '/friends']) assert.equal(to(path), null, path)
  assert.equal(to('/tarot/history'), '/tarot')
  assert.equal(to('/tarot/deck'), '/tarot')
  assert.equal(to('/tarot/album'), '/tarot/deck')
  assert.equal(to('/places/42'), '/places')
  assert.equal(to('/hormemo/today'), '/hormemo')
  assert.equal(to('/travel/guides/AB12'), '/travel/guides')
  assert.equal(to('/t/AB12/journal'), '/t/AB12')
  assert.equal(to('/admin'), '/profile#admin')
  assert.equal(to('/admin/system'), '/profile#admin')
  for (const p of ['/u/lin', '/terms', '/privacy', '/market/swipe']) assert.deepEqual(parentOf(p), { to: '/home', previous: true })
})
