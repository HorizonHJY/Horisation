// Invite friends onto a bill from its members tab; one tap in the chat joins it.
//
// Nothing is mocked: it needs a running LOCAL instance (Flask serving the built
// app) and three test accounts on it: the host and two people it makes friends.
// Its settings are in invite-live-lib.mjs.
import assert from 'node:assert/strict'
import { accounts, base, browser, lang, ok, open, problems, shot, wide } from './invite-live-lib.mjs'

const words = { zh: { join: '加入', open: '打开', closed: '已关闭', gone: '已失效', name: '芝加哥周末' },
                en: { join: 'Join', open: 'Open', closed: 'Closed', gone: 'Expired', name: 'Chicago weekend' } }[lang]
const [host, one, two] = await Promise.all(accounts.slice(0, 3).map(open))
for (const p of [one, two]) {
  await host.call('POST', '/api/friends/requests', { to_user: p.username })
  for (const r of (await p.call('GET', '/api/friends/requests/pending')).requests) await p.call('PUT', `/api/friends/requests/${r.id}`, { action: 'accept' })
}
const { friends } = await host.call('GET', '/api/friends/list')
const row = p => friends.findIndex(f => f.username === p.username)
assert.ok(row(one) >= 0 && row(two) >= 0, 'the host needs both as friends')

const card = p => p.page.locator('.invite-card').last()
const reads = async (p, act) => {
  await card(p).getByText(words[act], { exact: true }).waitFor()
  assert.equal(await card(p).evaluate(e => e.tagName), ['join', 'open'].includes(act) ? 'A' : 'DIV', `${act}: a link only when it leads somewhere`)
}
const chat = async (p, who) => { await p.page.goto(`${base}/friends?with=${who.username}`); await card(p).waitFor() }
const members = async p => { await p.page.locator('[data-tab="participants"]').click(); await p.page.locator('.bill-members').waitFor() }

// ── The button, the picker ──────────────────────────────────────────────────
const { bill } = await host.call('POST', '/api/bill/bills', { name: words.name })
const [me] = bill.participants
await host.call('POST', `/api/bill/bills/${bill.id}/expenses`, { desc: 'Hotpot', amount: 128.4, paidBy: me, splitAmong: [me] })
await host.page.goto(`${base}/bill-split?join=${bill.id}&open=1`)
await members(host)
await shot(host, '01-members'); await wide(host, 'members')
const button = host.page.locator('[data-act="invite"]')
assert.ok((await button.boundingBox()).height >= 44, 'the button is big enough to tap')
await button.click()
await host.page.locator('.invite-dialog .bill-friends__row').first().waitFor()
for (const p of [one, two]) await host.page.locator('.invite-dialog .bill-friends__row').nth(row(p)).click()
await shot(host, '02-pick-friends')
await host.page.locator('.invite-dialog .btn-primary').click()
await host.page.locator('.invite-dialog').waitFor({ state: 'detached' })
await host.page.locator('.app-toast').waitFor()
await shot(host, '03-sent')
ok('a member invites two friends')

// ── The card: one tap and I am on the bill ──────────────────────────────────
await chat(one, host); await reads(one, 'join')
assert.ok((await card(one).innerText()).includes(words.name))
assert.ok(!/128|\$/.test(await card(one).innerText()), 'no amount on the card')
await shot(one, '04-chat-card'); await wide(one, 'chat')
await one.page.goto(`${base}/friends`)
await one.page.locator('.fr-row, .fr-list').first().waitFor()
await shot(one, '05-chat-list')
await chat(host, one); await reads(host, 'open')
await shot(host, '06-host-chat-card')
await chat(one, host); await reads(one, 'join')
await card(one).click()
await one.page.locator('[data-tab="participants"]').waitFor()
await shot(one, '07-joined')
await members(one)
const now = (await host.call('GET', `/api/bill/bills/${bill.id}`)).bill
assert.equal(now.participants.length, 2, 'the friend is one of the people it is split between')
assert.deepEqual(now.expenses[0].splitAmong, [me], 'what was there is not shared out again')
await shot(one, '08-friend-members'); await wide(one, 'friend members')
ok('one tap joins the bill')
await one.page.reload()
await one.page.locator('[data-tab="participants"]').waitFor()
ok('a reload comes back to the bill, whatever the role')
await chat(one, host); await reads(one, 'open')
ok('the card then opens it')

// ── A bill that is closed or gone ───────────────────────────────────────────
const { bill: done } = await host.call('POST', '/api/bill/bills', { name: words.name })
assert.equal((await host.call('POST', `/api/bill/bills/${done.id}/invites`, { to: [two.username] })).status, 200)
assert.equal((await host.call('POST', `/api/bill/bills/${done.id}/close`)).status, 200)
await chat(two, host); await reads(two, 'closed')
await shot(two, '09-card-closed')
await host.page.goto(`${base}/bill-split?join=${done.id}&open=1`); await members(host)
assert.equal(await host.page.locator('[data-act="invite"]').count(), 0, 'nobody is invited onto a closed bill')
await host.call('DELETE', `/api/bill/bills/${done.id}`)
await chat(two, host); await reads(two, 'gone')
await host.call('DELETE', `/api/bill/bills/${bill.id}`)
ok('a closed or deleted bill says so')

assert.deepEqual(problems, [])
await browser.close()
console.log('bill-invite-live: all passed')
