// Run with: npm test (from frontend/). The nav map split (Trade / Social) and
// the rules of the phone's bottom switcher. Pure: no DOM.
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { NAV_SECTIONS } from '../../nav.js'
import { navAllowed, sectionFor, dockFor, isUnder, DOCK_MAX, DOCK_MIN } from '../navDock.js'
import { translate } from '../../i18n/dict.js'

const user = (role) => ({ username: role, role })
const paths = (dock) => dock && dock.items.map(i => i.to)
const section = (key) => NAV_SECTIONS.find(s => s.key === key)

test('Community is split into Trade and Social; the other groups are untouched', () => {
  assert.deepEqual(NAV_SECTIONS.map(s => s.key), ['main', 'trade', 'social', 'fun', 'game', 'toolkit'])
  assert.deepEqual(section('trade').items.map(i => i.to), ['/market', '/tasks', '/sublets', '/fx'])
  assert.deepEqual(section('social').items.map(i => i.to), ['/friends', '/groups', '/feedback', '/places'])
  assert.deepEqual(section('fun').items.map(i => i.to), ['/tarot', '/bazi', '/mbti', '/pet', '/farm'])
  assert.deepEqual(section('game').items.map(i => i.to), ['/fun/gomoku-online', '/fun/truth-or-dare', '/fun/undercover', '/fun/cheese-thief'])
  assert.deepEqual(section('toolkit').items.map(i => i.to), ['/hormemo', '/travel', '/bill-split'])
})

test('no page sits in two groups', () => {
  const all = NAV_SECTIONS.flatMap(s => s.items.map(i => i.to))
  assert.equal(new Set(all).size, all.length)
})

test('each group names at most three dock pages, and they are the agreed ones', () => {
  const marked = Object.fromEntries(NAV_SECTIONS.map(s => [s.key, s.items.filter(i => i.dock).map(i => i.to)]))
  assert.deepEqual(marked, {
    main: [],
    trade: ['/market', '/tasks', '/sublets'],
    social: ['/friends', '/groups', '/feedback'],
    fun: ['/tarot', '/bazi', '/mbti'],
    game: ['/fun/gomoku-online', '/fun/truth-or-dare', '/fun/undercover'],
    toolkit: ['/hormemo', '/travel', '/bill-split'],
  })
  for (const list of Object.values(marked)) assert.ok(list.length <= DOCK_MAX)
})

test('FX and Places are in the menu but not on the bar', () => {
  for (const to of ['/fx', '/places']) {
    const item = NAV_SECTIONS.flatMap(s => s.items).find(i => i.to === to)
    assert.ok(item, `${to} is in the menu`)
    assert.ok(!item.dock, `${to} is not a dock page`)
  }
})

test('every title, label and dock label exists in both languages', () => {
  const keys = NAV_SECTIONS.flatMap(s => [s.title, ...s.items.flatMap(i => [i.label, i.dockLabel].filter(Boolean))])
  for (const lang of ['en', 'zh']) for (const k of keys) {
    const text = translate(lang, k)
    assert.ok(text && text !== k, `${lang}: ${k}`)
  }
  assert.equal(translate('zh', 'nav.trade'), '\u4ea4\u6613')
  assert.equal(translate('zh', 'nav.social'), '\u793e\u4ea4')
  assert.equal(translate('en', 'nav.trade'), 'Trade')
  assert.equal(translate('en', 'nav.social'), 'Social')
  assert.equal(translate('en', 'nav.community'), 'nav.community', 'the old group name is gone')
})

test('isUnder matches the page and pages below it, not a look-alike prefix', () => {
  assert.ok(isUnder('/places', '/places'))
  assert.ok(isUnder('/places/42', '/places'))
  assert.ok(!isUnder('/marketing', '/market'))
})

test('sectionFor finds the group, or null outside every group', () => {
  assert.equal(sectionFor('/market').key, 'trade')
  assert.equal(sectionFor('/market/u/mia').key, 'trade')
  assert.equal(sectionFor('/tarot/history').key, 'fun')
  assert.equal(sectionFor('/fun/undercover').key, 'game')
  assert.equal(sectionFor('/home').key, 'main')
  for (const p of ['/profile', '/admin', '/u/mia', '/login', '/']) assert.equal(sectionFor(p), null, p)
})

test('horizon sees three pages in every group, current one marked', () => {
  const h = user('horizon')
  const cases = [
    ['/market', 'trade', 0], ['/tasks', 'trade', 1], ['/sublets', 'trade', 2],
    ['/friends', 'social', 0], ['/groups', 'social', 1], ['/feedback', 'social', 2],
    ['/tarot', 'fun', 0], ['/bazi', 'fun', 1], ['/mbti', 'fun', 2],
    ['/fun/gomoku-online', 'game', 0], ['/fun/truth-or-dare', 'game', 1], ['/fun/undercover', 'game', 2],
    ['/hormemo', 'toolkit', 0], ['/travel', 'toolkit', 1], ['/bill-split', 'toolkit', 2],
  ]
  for (const [path, key, index] of cases) {
    const d = dockFor(path, h)
    assert.equal(d.key, key, path)
    assert.equal(d.items.length, 3, path)
    assert.equal(d.activeIndex, index, path)
  }
})

test('a group page that is not on the bar shows the bar with nothing selected', () => {
  const h = user('horizon')
  assert.deepEqual(paths(dockFor('/fx', h)), ['/market', '/tasks', '/sublets'])
  assert.equal(dockFor('/fx', h).activeIndex, -1)
  assert.equal(dockFor('/places/42', h).key, 'social')
  assert.equal(dockFor('/places/42', h).activeIndex, -1)
  assert.equal(dockFor('/farm', h).activeIndex, -1)
})

test('no bar on Home or outside the groups', () => {
  for (const p of ['/home', '/profile', '/admin', '/admin/system', '/u/mia'])
    assert.equal(dockFor(p, user('horizon')), null, p)
})

test('pages the viewer may not open are dropped, by the sidebar gate', () => {
  // billSplit: vip and above.
  assert.deepEqual(paths(dockFor('/hormemo', user('user'))), ['/hormemo', '/travel'])
  assert.equal(dockFor('/hormemo', user('user')).activeIndex, 0)
  assert.equal(dockFor('/travel', user('vip')).items.length, 3)
  for (const s of NAV_SECTIONS) for (const role of ['horizon', 'admin', 'svip', 'vip', 'user', null]) {
    const u = role && user(role)
    const d = dockFor(s.items[0].to, u)
    const menu = s.items.filter(i => navAllowed(i, u)).map(i => i.to)
    if (d) for (const to of paths(d)) assert.ok(menu.includes(to), `${role}: ${to} is on the bar but not in the menu`)
  }
})

test('Online Gomoku is open to every signed-in role, and to no guest', () => {
  const item = section('game').items.find(i => i.to === '/fun/gomoku-online')
  for (const role of ['horizon', 'admin', 'svip', 'vip', 'user']) {
    assert.ok(navAllowed(item, user(role)), `${role}: in the menu`)
    const d = dockFor('/fun/gomoku-online', user(role))
    assert.deepEqual(paths(d), ['/fun/gomoku-online', '/fun/truth-or-dare', '/fun/undercover'], role)
    assert.equal(d.activeIndex, 0, role)
  }
  assert.equal(navAllowed(item, null), false)
  assert.equal(dockFor('/fun/gomoku-online', null), null)
})

test('a page the viewer may not open gets no bar at all', () => {
  assert.equal(dockFor('/farm', user('user')), null)
  assert.equal(dockFor('/friends', null), null)
})

test('a guest: three trade pages, three fun pages, no social bar (one page left)', () => {
  assert.deepEqual(paths(dockFor('/market', null)), ['/market', '/tasks', '/sublets'])
  assert.deepEqual(paths(dockFor('/tarot', null)), ['/tarot', '/bazi', '/mbti'])
  assert.equal(dockFor('/feedback', null), null)
  assert.equal(dockFor('/fun/truth-or-dare', null), null)
})

test('fewer than two pages left means no bar; more than three are cut to three', () => {
  const I = (to, extra) => ({ to, label: 'x', guest: true, dock: true, ...extra })
  assert.equal(DOCK_MIN, 2)
  assert.equal(dockFor('/a', null, [{ key: 'k', title: 't', items: [I('/a'), I('/b', { roleOnly: 'horizon' })] }]), null)
  assert.equal(dockFor('/a', null, [{ key: 'k', title: 't', items: [I('/a'), I('/b', { dock: false })] }]), null)
  const five = [{ key: 'k', title: 't', items: ['/a', '/b', '/c', '/d', '/e'].map(p => I(p)) }]
  assert.deepEqual(paths(dockFor('/a', null, five)), ['/a', '/b', '/c'])
  assert.equal(dockFor('/e', null, five).activeIndex, -1)
})

test('navAllowed: guest flag, feature flag, roleOnly', () => {
  assert.equal(navAllowed({ to: '/x' }, null), false)
  assert.equal(navAllowed({ to: '/x', guest: true }, null), true)
  assert.equal(navAllowed({ to: '/x', feature: 'billSplit' }, user('user')), false)
  assert.equal(navAllowed({ to: '/x', feature: 'billSplit' }, user('vip')), true)
  assert.equal(navAllowed({ to: '/x', roleOnly: 'horizon' }, user('admin')), false)
  assert.equal(navAllowed({ to: '/x', roleOnly: 'horizon' }, user('horizon')), true)
})
