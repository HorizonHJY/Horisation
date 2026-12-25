// Adding members to a bill: mocked API, en/zh at 390/1440, light and dark.
// Pass = the name field and the two buttons line up as one group (same
// height, equal buttons); the picker takes several friends and sends them in
// one request; whoever is refused is named on the page while the others go
// in; no username is ever shown; the manual name field still works.
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/bill-friend-picker-check.mjs
//
// Screenshots go to SHOTS_DIR, or a temp folder. They belong in the PR, not
// in the repo.
import assert from 'node:assert/strict'
import { mkdirSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import {
  ME, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser,
  loadPlaywright, mockApi, quietInit, sleep,
} from './smoke-lib.mjs'

const SHOTS = path.resolve(process.env.SHOTS_DIR || path.join(tmpdir(), 'bill-friends-shots'))
mkdirSync(SHOTS, { recursive: true })

const BILL_ID = 'ABC123'
// `/api/friends/list` puts the username in `display_name` when the stored
// name is blank, so acct-bbb arrives the way the server really sends it. The
// picker must read `display_name_raw`. acct-ccc is already on the bill;
// acct-ddd has the creator's display name and will be refused.
const friend = (username, raw, avatar) => ({
  username, display_name: raw || username, display_name_raw: raw, avatar_url: `/avatars/${avatar}.svg`,
})
const FRIENDS = [
  friend('acct-aaa', 'Mia Chen', 'cat'), friend('acct-bbb', '', 'owl'),
  friend('acct-ccc', 'Already Here', 'fox'), friend('acct-ddd', 'Horizon', 'moon'),
  friend('acct-eee', 'Leo', 'bear'), friend('acct-fff', '林小满', 'leaf'),
]
const account = (username, name, avatar, ledgerName = null) => ({
  kind: 'account', username, display_name: name, avatar_url: `/avatars/${avatar}.svg`,
  is_owner: username === ME, participant_name: ledgerName || name, ledger_name: ledgerName,
  can_rename: false, can_delete: username !== ME,
})
const fill = (s, vars) => s.replace(/\{(\w+)\}/g, (_, k) => vars[k])

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)

async function check(width, lang, dict, theme) {
  const m = dict.bill.members
  const context = await browser.newContext({ viewport: VIEWPORTS[width], deviceScaleFactor: 2 })
  await mockApi(context)
  const view = [account(ME, 'Horizon', 'fox'), account('acct-ccc', 'Already Here', 'bloom')]
  const bill = {
    id: BILL_ID, name: 'Group dinner', created_by: ME, created_at: '2026-12-20T10:00:00',
    closed_at: null, closed_by: null, expenses: [], settlements: [],
    get members() { return view.filter(r => r.kind === 'account') },
    get members_view() { return view },
    get participants() { return view.map(r => r.participant_name) },
  }
  const posts = []
  let manualPosts = 0, friendState = 'ok', serverDown = false

  await context.route('**/api/bill/my', json(() => ({ ok: true, bills: [bill] })))
  await context.route(`**/api/bill/bills/${BILL_ID}`, json(() => ({ ok: true, bill })))
  await context.route('**/api/friends/list', async route => {
    await sleep(120)
    if (friendState === 'error') return json({ ok: false, error: 'DO NOT DISPLAY acct-aaa' }, 500)(route)
    await json({ ok: true, friends: friendState === 'empty' ? [] : FRIENDS })(route)
  })
  await context.route(`**/api/bill/bills/${BILL_ID}/participants/friend`, async route => {
    const body = route.request().postDataJSON()
    posts.push(body)
    if (serverDown) return json({ ok: false, error: 'private account acct-aaa' }, 400)(route)
    await sleep(150)
    const added = [], failed = []
    for (const username of body.usernames) {
      const f = FRIENDS.find(x => x.username === username)
      const name = f.display_name_raw || 'Member'
      if (bill.participants.includes(name)) failed.push({ username, name, code: 'PARTICIPANT_NAME_TAKEN' })
      else {
        view.push(account(username, name, 'cat'))
        added.push({ username, participant: name })
      }
    }
    await json({ ok: true, bill, added, failed })(route)
  })
  await context.route(`**/api/bill/bills/${BILL_ID}/participants`, async route => {
    manualPosts++
    const { name } = route.request().postDataJSON()
    view.push({ ...account(null, name, 'star'), kind: 'guest' })
    await json({ ok: true })(route)
  })

  const page = await context.newPage()
  page.setDefaultTimeout(8000)
  const errors = collectErrors(page)
  await quietInit(page, lang, theme)
  const panel = page.locator('.bill-friends__panel')
  const boxes = panel.getByRole('checkbox')
  const pick = page.getByRole('button', { name: m.fromFriends })
  const submit = panel.locator('.btn-primary')
  const openMembers = async () => {
    await page.goto(server.base + '/bill-split', { waitUntil: 'networkidle' })
    await page.getByText('Group dinner', { exact: true }).click()
    await page.getByRole('button', { name: dict.bill.tab.members }).click()
    await pick.waitFor()
  }
  const shot = async (state) => {
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${state}: page overflow`)
    assert.doesNotMatch(await page.locator('#root').innerText(), /acct-/, `${state}: username leaked`)
    await page.locator('.alert.position-fixed').waitFor({ state: 'hidden' })
    await page.evaluate(() => Promise.all(document.getAnimations()
      .filter(a => a instanceof CSSTransition).map(a => a.finished.catch(() => {}))))
    await page.screenshot({ path: path.join(SHOTS, `${state}-${lang}-${width}${theme === 'dark' ? '-dark' : ''}.png`) })
  }

  await openMembers()

  // ── One group: same height, equal buttons, one row on a desktop ─────────
  const field = page.getByPlaceholder(m.addPlaceholder)
  const [f, a, b] = await Promise.all([field, page.getByRole('button', { name: m.addName }), pick]
    .map(l => l.boundingBox()))
  assert.ok(Math.abs(a.width - b.width) < 1 && Math.abs(a.height - b.height) < 1, 'the two buttons differ in size')
  assert.ok(Math.abs(a.y - b.y) < 1, 'the two buttons are not on one line')
  assert.ok(Math.min(f.height, a.height, b.height) >= 44, 'below the 44px tap size')
  if (width === 1440) assert.ok(Math.abs(f.y - a.y) < 1 && Math.abs(f.height - a.height) < 1, 'field and buttons do not line up')
  else assert.ok(Math.abs(f.x - a.x) < 1 && Math.abs(f.x + f.width - b.x - b.width) < 1, 'field and buttons do not share edges')
  await shot('members')

  // ── Several friends, one request ────────────────────────────────────────
  await pick.click()
  await panel.getByText(m.friendsLoading).waitFor()
  await boxes.first().waitFor()
  assert.equal(await pick.getAttribute('aria-expanded'), 'true')
  assert.equal(await boxes.count(), 5, 'an existing member must not be offered')
  assert.equal(await submit.isDisabled(), true, 'Add must wait for a selection')
  assert.ok((await panel.innerText()).includes(dict.common.member), 'blank name has no neutral label')
  for (const row of await panel.locator('.bill-friends__row').all()) {
    assert.ok((await row.boundingBox()).height >= 44, 'friend row below 44px')
  }
  for (const name of ['Mia Chen', 'Horizon', 'Leo', '林小满']) await panel.getByRole('checkbox', { name }).check()
  await panel.getByRole('checkbox', { name: '林小满' }).uncheck()
  assert.equal(await submit.innerText(), fill(m.addSelected, { n: 3 }))
  await shot('picked')
  await submit.click()
  assert.equal(await pick.isDisabled(), true, 'the panel must stay open until the answer is in')

  // ── One refused, named, the other two in ────────────────────────────────
  const refused = panel.getByRole('alert')
  await refused.waitFor()
  assert.deepEqual(posts, [{ usernames: ['acct-aaa', 'acct-ddd', 'acct-eee'] }])
  assert.equal(await refused.innerText(), fill(m.friendNameTaken, { names: 'Horizon' }))
  await page.getByText(fill(m.friendsAdded, { n: 2 })).waitFor()
  await page.locator('.bill-members__table').getByText('Leo').waitFor()
  assert.equal(await boxes.count(), 3, 'the added friends must leave the list')
  assert.equal(await refused.evaluate(el => el === document.activeElement), true, 'focus was lost')
  await shot('one-refused')

  // ── All in: the panel closes and focus returns ──────────────────────────
  await panel.getByRole('checkbox', { name: '林小满' }).check()
  assert.equal(await refused.count(), 0, 'an old refusal must not outlive a new choice')
  await submit.click()
  await panel.waitFor({ state: 'detached' })
  await page.getByText(fill(m.friendAdded, { name: '林小满' })).waitFor()
  assert.equal(await pick.evaluate(el => el === document.activeElement), true)

  // ── A failed request keeps the choice and our own words ─────────────────
  serverDown = true
  await pick.click()
  await boxes.first().check()
  await submit.click()
  await page.getByText(m.friendFailed, { exact: true }).waitFor()
  assert.equal(await boxes.first().isChecked(), true)
  await panel.getByRole('button', { name: dict.common.cancel, exact: true }).click()

  // ── The name field, then a creator who had to be numbered ───────────────
  await field.fill('Hand Typed')
  await field.press('Enter')
  await page.locator('.bill-members__table').getByText('Hand Typed').waitFor()
  assert.equal(manualPosts, 1)
  view.splice(0, view.length, account(ME, 'Horizon', 'fox', 'Horizon (2)'),
    { ...account(null, 'Horizon', 'star'), kind: 'guest' })
  for (friendState of ['empty', 'error']) {
    await openMembers()
    await pick.click()
    await panel.getByText(friendState === 'empty' ? m.friendsEmpty : m.friendsError, { exact: true }).waitFor()
    assert.equal(await submit.isDisabled(), true)
  }
  await pick.click()
  await page.getByText(fill(m.ledgerName, { name: 'Horizon (2)' })).waitFor()
  await shot('same-name-guest')

  assert.deepEqual(errors.pageerrors, [])
  assert.deepEqual(errors.consoleErrors, [])
  await context.close()
  console.log(`PASS bill members ${lang} ${width} ${theme}`)
}

try {
  for (const theme of ['light', 'dark']) {
    await Promise.all([390, 1440].flatMap(width =>
      Object.entries({ en, zh }).map(([lang, dict]) => check(width, lang, dict, theme))))
  }
} finally {
  await browser.close()
  await server.stop()
}
