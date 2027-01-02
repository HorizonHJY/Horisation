// Get friends into a group: straight in, or by an invite they tap in the chat.
//
// Nothing is mocked: it needs a running LOCAL instance (live-server.py with 60
// players). Its settings are in invite-live-lib.mjs.
import assert from 'node:assert/strict'
import zh from '../src/i18n/zh.js'
import en from '../src/i18n/en.js'
import { accounts, base, befriend, browser, lang, ok, open, problems, shot, wide } from './invite-live-lib.mjs'

const t = (lang === 'zh' ? zh : en).groups, name = lang === 'zh' ? '周末徒步' : 'Weekend hikes'
const [host, ...friends] = await Promise.all(accounts.slice(0, 7).map(open))
const [one, two, three] = friends
await befriend(host, friends)
const listed = (await host.call('GET', '/api/friends/list')).friends.map(f => f.username)
assert.ok(friends.every(f => listed.includes(f.username)), 'the host needs them all as friends')

const newGroup = async more => (await host.call('POST', '/api/groups', { name, visibility: 'private', join_policy: 'invite', ...more })).group.id
const names = async gid => (await host.call('GET', `/api/groups/${gid}`)).group.members.map(m => m.username)
const dialog = host.page.getByRole('dialog')
const way = key => dialog.locator('.radio', { hasText: t.invite.way[key] })
const text = async el => (await el.innerText()).trim()   // WebKit keeps the line breaks around a label
const chosen = () => text(dialog.locator('.radio:has(input:checked)'))
const pick = async gid => {
  await host.page.goto(`${base}/friends?g=${gid}`)
  await host.page.locator('.fr-compose').waitFor()
  await host.page.locator('.fr-ph .fr-more__btn').click()
  await host.page.locator('.fr-menu__item', { hasText: t.room.invite }).click()
  await dialog.locator('.gr-invite-row').first().waitFor()
}
const tick = async (gid, ...people) => {
  const inside = await names(gid)
  const rows = listed.filter(u => !inside.includes(u))
  for (const p of people) await dialog.locator('.gr-invite-row input').nth(rows.indexOf(p.username)).check()
}
const send = async () => {
  await dialog.locator('button[type=submit]').click()
  await dialog.waitFor({ state: 'detached' })
  await host.page.locator('.app-toast').waitFor()
  return text(host.page.locator('.app-toast'))
}
const said = (key, n) => t.room[key].replace('{n}', n).replace('{skipped}', 0)
const card = p => p.page.locator('.invite-card').last()
const chat = async (p, who) => { await p.page.goto(`${base}/friends?with=${who.username}`); await card(p).waitFor() }
const reads = async (p, act) => {
  await card(p).getByText(t.invite[act], { exact: true }).waitFor()
  assert.equal(await card(p).evaluate(e => e.tagName), ['join', 'open'].includes(act) ? 'BUTTON' : 'DIV', `${act}: a button only when it does something`)
}

// ── A small group: straight in, unless the other way is picked ──────────────
const gid = await newGroup()
await pick(gid)
assert.equal(await chosen(), t.invite.way.direct)
assert.ok((await way('ask').boundingBox()).height >= 40, 'the choice is big enough to tap')
await tick(gid, one, two)
await shot(host, '01-direct'); await wide(host, 'picker')
assert.equal(await text(dialog.locator('button[type=submit]')), t.invite.way.direct)
assert.equal(await send(), said('directDone', 2))
assert.deepEqual((await names(gid)).sort(), [host, one, two].map(p => p.username).sort())
ok('added directly, they are in at once')

await pick(gid)
await way('ask').click()
await tick(gid, three)
await shot(host, '02-ask')
assert.equal(await send(), said('inviteDone', 1))
await shot(host, '03-sent')
assert.ok(!(await names(gid)).includes(three.username), 'an invite puts nobody in')
ok('invited, they are not in yet')

// ── The card: one tap and I am in ───────────────────────────────────────────
await chat(three, host); await reads(three, 'join')
assert.ok((await card(three).innerText()).includes(name))
await shot(three, '04-card-join'); await wide(three, 'chat')
await three.page.goto(`${base}/friends`)
await three.page.locator('.fr-conv').first().waitFor()
await shot(three, '05-chat-list')
await chat(three, host); await reads(three, 'join')
await card(three).dblclick()                                               // an impatient tap
await three.page.locator('.fr-ph__title', { hasText: name }).waitFor()
await three.page.locator('.fr-compose').waitFor()
await shot(three, '06-in-the-group')
assert.equal((await names(gid)).filter(u => u === three.username).length, 1)
await chat(three, host); await reads(three, 'open')
await shot(three, '07-card-open')
await chat(host, three); await reads(host, 'open')
ok('one tap joins; the card then opens the group')

// Removed from the group, the old card lets nobody back in.
await host.call('DELETE', `/api/groups/${gid}/members/${three.username}`)
await chat(three, host); await reads(three, 'gone')
await shot(three, '08-card-gone')
ok('a card works once')

// It filled up while the card was on screen: the tap says so and the card changes.
const small = await newGroup({ max_members: 2 })
for (const p of [one, two]) assert.equal((await host.call('POST', `/api/groups/${small}/invites`, { to: [p.username] })).status, 200)
await chat(two, host); await reads(two, 'join')
assert.equal((await one.call('POST', `/api/groups/${small}/join`, {})).status, 201)
await card(two).click()
await reads(two, 'full')
await shot(two, '09-card-full')
ok('a group that filled up says so')

// ── Over 50: an invite first, and still a choice ────────────────────────────
const big = await newGroup()
for (const [username] of accounts.slice(8, 57)) assert.equal((await host.call('POST', `/api/groups/${big}/members`, { username })).status, 201)
await pick(big)
assert.equal(await chosen(), t.invite.way.direct, '50 members is not over 50')
await host.call('POST', `/api/groups/${big}/members`, { username: accounts[57][0] })
await pick(big)
assert.equal(await chosen(), t.invite.way.ask)
await tick(big, one)
await shot(host, '10-over-50')
await way('direct').click()
assert.equal(await send(), said('directDone', 1))
assert.ok((await names(big)).includes(one.username))
ok('over 50 members it asks first, and can be changed')

for (const g of [gid, small, big]) await host.call('DELETE', `/api/groups/${g}`)
assert.deepEqual(problems, [])
await browser.close()
console.log('OK group-invite-live: all passed')
