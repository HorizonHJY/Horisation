import assert from 'node:assert/strict'
import { mkdirSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import {
  ME, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser,
  loadPlaywright, mockApi, quietInit,
} from './smoke-lib.mjs'

const SHOTS = path.resolve(process.env.SHOTS_DIR || path.join(tmpdir(), 'bill-members-shots'))
mkdirSync(SHOTS, { recursive: true })

const BILL_ID = 'ABC123'
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const server = await ensureServer()

async function check(width, lang, dict, theme) {
  const context = await browser.newContext({ viewport: VIEWPORTS[width] })
  await mockApi(context)
  const bill = { id: BILL_ID, name: 'Group dinner', created_by: ME,
    created_at: '2026-12-20T10:00:00', closed_at: null, expenses: [], settlements: [],
    members: [], participants: [], members_view: [] }
  const base = '**/api/bill/bills/' + BILL_ID
  await context.route('**/api/bill/my', json(() => ({ ok: true, bills: [bill] })))
  await context.route(base, json(() => ({ ok: true, bill })))
  await context.route('**/api/friends/list', json({ ok: true, friends: [
    { username: 'acct-aaa', display_name: 'Mia Chen', display_name_raw: 'Mia Chen' },
    { username: 'acct-bbb', display_name: 'acct-bbb', display_name_raw: '' },
  ] }))
  function add(name, avatar, username = null) {
    const row = { kind: username ? 'account' : 'guest', username, display_name: name,
      participant_name: name, avatar_url: '/avatars/' + avatar + '.svg',
      is_owner: username === ME, can_rename: !username, can_delete: username !== ME }
    bill.members_view.push(row)
    if (username) bill.members.push(row)
    bill.participants.push(name)
  }
  await context.route(base + '/participants', async route => {
    assert.equal(route.request().method(), 'POST')
    add(route.request().postDataJSON().name, 'bear')
    await json({ ok: true })(route)
  })
  /* An account row is removed by username and a guest row by ledger name:
     two people can render as the same label, so the account route is the
     only one that can say which row the caller meant. */
  await context.route(base + '/members/acct-alex', async route => {
    assert.equal(route.request().method(), 'DELETE')
    bill.members = bill.members.filter(m => m.username !== 'acct-alex')
    bill.members_view = bill.members_view.filter(m => m.username !== 'acct-alex')
    bill.participants = bill.participants.filter(n => n !== 'Alex')
    await json({ ok: true })(route)
  })
  await context.route(base + '/participants/Robin', async route => {
    assert.equal(route.request().method(), 'DELETE')
    bill.members_view = bill.members_view.filter(m => m.participant_name !== 'Robin')
    bill.participants = bill.participants.filter(n => n !== 'Robin')
    await json({ ok: true })(route)
  })
  const page = await context.newPage()
  page.setDefaultTimeout(6000)
  const errors = collectErrors(page)
  await quietInit(page, lang, theme)
  const panel = page.locator('.bill-members')
  async function open() {
    await page.goto(server.base + '/bill-split', { waitUntil: 'networkidle' })
    await page.getByText(bill.name, { exact: true }).click()
    await page.getByRole('button', { name: dict.bill.tab.members }).click()
    await panel.waitFor()
  }
  async function shot(state) {
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), state)
    for (const button of await panel.locator('.bill-members__actions .btn:visible').all()) {
      const box = await button.boundingBox()
      assert.ok(box.width >= 44 && box.height >= 44, state + ' action below 44px')
    }
    assert.doesNotMatch(await panel.innerText(), /acct-/)
    await page.evaluate(() => Promise.all(document.getAnimations()
      .filter(a => a instanceof CSSTransition).map(a => a.finished.catch(() => {}))))
    await page.screenshot({ path: path.join(SHOTS, `${state}-${lang}-${width}${theme === 'dark' ? '-dark' : ''}.png`), fullPage: true })
  }
  await open()
  await panel.getByText(dict.bill.members.empty).waitFor()
  await shot('empty')
  add('Horizon', 'fox', ME)
  add('Alex', 'cat', 'acct-alex')
  add('Jamie', 'leaf')
  add('Robin', 'owl')
  await open()
  const rows = panel.locator('tbody tr')
  assert.equal(await rows.count(), 4)
  await shot('mixed')
  const picker = panel.getByRole('button', { name: dict.bill.members.fromFriends })
  await picker.click()
  await panel.getByText('Mia Chen').waitFor()
  await shot('add-from-friends')
  await picker.click()
  const input = panel.getByPlaceholder(dict.bill.members.addPlaceholder)
  await input.fill('Sam')
  await shot('add-custom')
  await input.press('Enter')
  await panel.getByText('Sam', { exact: true }).waitFor()
  await page.locator('.alert.position-fixed').waitFor({ state: 'hidden' })
  await rows.filter({ hasText: 'Jamie' }).locator('.btn-outline-secondary').click()
  const draft = panel.locator('.bill-members__input')
  await draft.fill('James')
  await shot('edit')
  await draft.press('Escape')
  // Native dialogs are outside the page bitmap. Verify the exact prompt and capture the result.
  const confirmation = page.waitForEvent('dialog').then(async dialog => {
    await dialog.accept()
    return dialog.message()
  })
  await rows.filter({ hasText: 'Alex' }).locator('.btn-outline-danger').click()
  assert.equal(await confirmation, dict.bill.members.removeAccountConfirm.replace('{name}', 'Alex'))
  await panel.getByText('Alex').waitFor({ state: 'hidden' })
  await page.locator('.alert.position-fixed').waitFor({ state: 'hidden' })
  await shot('delete')

  /* Somebody else's ledger. Only its creator renames guests or removes other
     people, so the one control left here is Remove on the viewer's own
     account row — the way out of a bill. The server answers 403 to the rest,
     and a button that can only be refused is worse than no button. */
  bill.created_by = 'acct-zoe'
  bill.members = []
  bill.members_view = []
  bill.participants = []
  add('Zoe Park', 'owl', 'acct-zoe')
  add('Horizon', 'fox', ME)
  add('Jamie', 'leaf')
  Object.assign(bill.members_view[0], { is_owner: true, can_delete: false })
  Object.assign(bill.members_view[1], { is_owner: false, can_delete: true })
  await open()
  assert.equal(await rows.count(), 3)
  assert.equal(await panel.locator('.bill-members__actions .btn-outline-secondary').count(), 0)
  const deletes = panel.locator('.bill-members__actions .btn-outline-danger')
  assert.equal(await deletes.count(), 1)
  assert.ok(await rows.filter({ hasText: 'Horizon' })
    .locator('.btn-outline-danger').isVisible())
  await shot('not-creator')
  assert.deepEqual(errors, { pageerrors: [], consoleErrors: [], resourceErrors: [] })
  console.log('PASS', width, lang, theme)
  await context.close()
}

try {
  for (const theme of ['light', 'dark']) {
    for (const [lang, dict] of Object.entries({ en, zh })) {
      await Promise.all([390, 1440].map(width => check(width, lang, dict, theme)))
    }
  }
} finally {
  await browser.close()
  await server.stop()
}
