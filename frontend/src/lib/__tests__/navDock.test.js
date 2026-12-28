// Run with: npm test (from frontend/). The nav map split (Trade / Social) and
// the rules of the phone's bottom switcher. Pure: no DOM.
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { NAV_SECTIONS } from '../../nav.js'
import { navAllowed, sectionFor, dockFor, isUnder, DOCK_MIN } from '../navDock.js'
import { translate } from '../../i18n/dict.js'

const user = (role) => ({ username: role, role })
const paths = (dock) => dock && dock.items.map(i => i.to)
const section = (key) => NAV_SECTIONS.find(s => s.key === key)

test('Community is split into Trade and Social; the other groups are untouched', () => {
  assert.deepEqual(NAV_SECTIONS.map(s => s.key), ['main', 'trade', 'social', 'fun', 'game', 'toolkit'])
  assert.deepEqual(section('trade').items.map(i => i.to), ['/market', '/tasks', '/sublets', '/fx'])
  assert.deepEqual(section('social').items.map(i => i.to), ['/friends', '/groups', '/feedback', '/places'])
  assert.deepEqual(section('fun').items.map(i => i.to), ['/tarot', '/bazi', '/mbti', '/pet', '/farm'])
  assert.deepEqual(section('game').items.map(i => i.to), ['/fun/gomoku-online', '/fun/truth-or-dare', '/fun/undercover', '/fun/cheese-thief', '/fun/poker'])
  assert.deepEqual(section('toolkit').items.map(i => i.to), ['/hormemo', '/travel', '/bill-split'])
})

test('no page sits in two groups', () => {
  const all = NAV_SECTIONS.flatMap(s => s.items.map(i => i.to))
  assert.equal(new Set(all).size, all.length)
})

test('a dock name is part of the full name, so what is seen is also what is read out', () => {
  for (const item of NAV_SECTIONS.flatMap(s => s.items).filter(i => i.dockLabel)) for (const lang of ['en', 'zh'])
    assert.ok(translate(lang, item.label).includes(translate(lang, item.dockLabel)), `${lang}: ${item.to}`)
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

test('horizon sees every page of every group, in menu order, current one marked', () => {
  const h = user('horizon')
  for (const s of NAV_SECTIONS.filter(s => s.key !== 'main')) s.items.forEach((item, i) => {
    const d = dockFor(item.to, h)
    assert.equal(d.key, s.key, item.to)
    assert.deepEqual(paths(d), s.items.map(x => x.to), item.to)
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
  assert.equal(dockFor('/tarot', user('horizon')).items.length, 5)
  assert.deepEqual(paths(dockFor('/tarot', user('admin'))), ['/tarot', '/bazi', '/mbti', '/farm'])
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
  const item = section('game').items.find(i => i.to === '/fun/gomoku-online')
  for (const role of ['horizon', 'admin', 'svip', 'vip', 'user']) {
    assert.ok(navAllowed(item, user(role)), `${role}: in the menu`)
    const d = dockFor('/fun/gomoku-online', user(role))
    assert.deepEqual(paths(d), ['/fun/gomoku-online', '/fun/truth-or-dare', '/fun/undercover', '/fun/cheese-thief', '/fun/poker'], role)
    assert.equal(d.activeIndex, 0, role)
  }
  assert.equal(navAllowed(item, null), false)
  assert.equal(dockFor('/fun/gomoku-online', null), null)
})

test('Farm is open to every signed-in role, and to no guest', () => {
  const item = section('fun').items.find(i => i.to === '/farm')
  for (const role of ['horizon', 'admin', 'svip', 'vip', 'user']) assert.ok(navAllowed(item, user(role)), role)
  assert.deepEqual(paths(dockFor('/farm', user('user'))), ['/tarot', '/bazi', '/mbti', '/farm'])
  assert.equal(navAllowed(item, null), false)
})

test('a page the viewer may not open gets no bar at all', () => {
  assert.equal(dockFor('/pet', user('user')), null)
  assert.equal(dockFor('/farm', null), null)
  assert.equal(dockFor('/friends', null), null)
})

test('a guest: the trade pages, three fun pages, no social bar (one page left)', () => {
  assert.deepEqual(paths(dockFor('/market', null)), ['/market', '/tasks', '/sublets', '/fx'])
  assert.deepEqual(paths(dockFor('/tarot', null)), ['/tarot', '/bazi', '/mbti'])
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
