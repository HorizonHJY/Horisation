// Bill member friend picker: mocked API, en/zh at 390/1440.
// Pass = the picker lists friends by display name only (never a username),
// a blank name reads as the neutral fallback, selecting + adding posts the
// account in the body, and the manual name input still works.
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/bill-friend-picker-check.mjs
//
// Screenshots (open list, selected friend) go to Doc/fix-shots/<today>/.
import assert from 'node:assert/strict'
import { mkdirSync } from 'node:fs'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import {
  ME, REPO, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser,
  loadPlaywright, mockApi, quietInit, sleep,
} from './smoke-lib.mjs'

const SHOTS = path.resolve(REPO, 'Doc/fix-shots/20261223-bill-friends')
mkdirSync(SHOTS, { recursive: true })

const BILL_ID = 'ABC123'
// friend-a has a real display name; friend-b never set one, which must read
// as the neutral member label; friend-c is already a member and must not be
// offered. Usernames are deliberately unlike the names so a leak is visible.
//
// The shape matters: `/api/friends/list` serialises `display_name` through a
// legacy fallback that substitutes the username when the stored name is
// blank, so friend-b really arrives as `display_name: 'acct-bbb'`. The stored
// name lives in `display_name_raw`, and the picker must read that one — a
// fixture that sent a blank `display_name` instead would pass while the page
// published a login.
const FRIENDS = [
  { username: 'acct-aaa', display_name: 'Mia Chen', display_name_raw: 'Mia Chen', avatar_url: null },
  { username: 'acct-bbb', display_name: 'acct-bbb', display_name_raw: '   ', avatar_url: null },
  { username: 'acct-ccc', display_name: 'Already Here', display_name_raw: 'Already Here', avatar_url: null },
]

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)

try {
  for (const width of [390, 1440]) {
    for (const [lang, dict] of Object.entries({ en, zh })) {
      const context = await browser.newContext({ viewport: VIEWPORTS[width] })
      await mockApi(context)

      const bill = {
        id: BILL_ID, name: 'Group dinner', created_by: ME,
        created_at: '2026-12-20T10:00:00', closed_at: null, closed_by: null,
        participants: ['Horizon'], expenses: [], settlements: [],
        members: [
          { username: ME, display_name: 'Horizon', avatar_url: null, is_owner: true },
          { username: 'acct-ccc', display_name: 'Already Here', avatar_url: null, is_owner: false },
        ],
      }
      const posts = []
      let manualPosts = 0
      let friendState = 'ok'
      let addState = 'ok'

      await context.route('**/api/bill/my', json(() => ({ ok: true, bills: [bill] })))
      await context.route(`**/api/bill/bills/${BILL_ID}`, json(() => ({ ok: true, bill })))
      await context.route('**/api/friends/list', async route => {
        await sleep(120)
        const ok = friendState !== 'error'
        await json({
          ok,
          friends: friendState === 'empty' ? [] : FRIENDS,
          // A raw server error must never reach the page.
          error: ok ? undefined : 'DO NOT DISPLAY acct-aaa',
        }, ok ? 200 : 500)(route)
      })
      await context.route(`**/api/bill/bills/${BILL_ID}/participants/friend`, async route => {
        const body = route.request().postDataJSON()
        posts.push(body)
        const ok = addState === 'ok'
        if (ok) {
          bill.participants = [...bill.participants, 'Mia Chen']
          bill.members = [...bill.members,
            { username: body.username, display_name: 'Mia Chen', avatar_url: null, is_owner: false }]
        }
        if (addState === 'taken') {
          return json({ ok: false, code: 'PARTICIPANT_NAME_TAKEN',
                        error: `private account ${body.username}` }, 409)(route)
        }
        await json(ok
          ? { ok: true, bill, participant: 'Mia Chen' }
          : { ok: false, error: `private account ${body.username}` }, ok ? 200 : 400)(route)
      })
      // The manual path must keep working; it posts to the plain route.
      await context.route(`**/api/bill/bills/${BILL_ID}/participants`, async route => {
        if (route.request().method() !== 'POST') return route.fallback()
        manualPosts++
        bill.participants = [...bill.participants, route.request().postDataJSON().name]
        await json({ ok: true })(route)
      })

      const page = await context.newPage()
      const errors = collectErrors(page)
      await quietInit(page, lang)
      await page.goto(server.base + '/bill-split', { waitUntil: 'networkidle' })

      // Open the bill, then its Members tab.
      await page.getByText('Group dinner', { exact: true }).click()
      await page.getByRole('button', { name: dict.bill.tab.members }).click()
      const pick = page.getByRole('button', { name: dict.bill.members.fromFriends })
      await pick.waitFor()
      assert.equal(await pick.getAttribute('aria-expanded'), 'false')

      // ── Loading, then the list ──────────────────────────────────────────
      await pick.click()
      await page.getByRole('status').filter({ hasText: dict.bill.members.friendsLoading }).waitFor()
      const panel = page.locator('.bill-friends__panel')
      const choices = panel.getByRole('radio')
      await choices.first().waitFor()
      assert.equal(await choices.count(), 2, 'an existing member must not be offered')
      const panelText = await panel.innerText()
      for (const f of FRIENDS) {
        assert.ok(!panelText.includes(f.username), `username leaked: ${f.username}`)
      }
      assert.ok(panelText.includes('Mia Chen'), 'display name missing')
      assert.ok(panelText.includes(dict.common.member), 'blank name has no neutral fallback')
      assert.ok(panelText.includes(dict.bill.members.friendHint), 'access hint missing')
      const addBtn = panel.getByRole('button', { name: new RegExp(dict.bill.members.add) })
      assert.equal(await addBtn.isDisabled(), true, 'Add must wait for a selection')
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'page overflow')
      assert.equal(await panel.evaluate(el => el.scrollWidth <= el.clientWidth), true, 'panel overflow')
      await page.screenshot({ path: path.join(SHOTS, `picker-open-${lang}-${width}.png`), fullPage: true })

      // ── Selected ────────────────────────────────────────────────────────
      await choices.nth(0).check()
      assert.equal(await panel.locator('.bill-friends__row.is-selected').count(), 1)
      assert.equal(await addBtn.isDisabled(), false)
      await page.screenshot({ path: path.join(SHOTS, `picker-selected-${lang}-${width}.png`), fullPage: true })

      // ── Add ─────────────────────────────────────────────────────────────
      await addBtn.click()
      await panel.waitFor({ state: 'hidden' })
      assert.deepEqual(posts, [{ username: 'acct-aaa' }], 'the account must travel in the body')
      const toast = dict.bill.members.friendAdded.replace('{name}', 'Mia Chen')
      assert.equal(await page.locator('.alert').first().innerText(), toast)
      assert.ok((await page.locator('#root').innerText()).includes('Mia Chen'))

      // ── A failure keeps the localized text, never the server's ──────────
      addState = 'fail'
      bill.members = bill.members.filter(m => m.username !== 'acct-aaa')
      await pick.click()
      await choices.first().waitFor()
      await choices.nth(0).check()
      await addBtn.click()
      await page.getByText(dict.bill.members.friendFailed, { exact: true }).waitFor()
      assert.ok(!(await page.locator('#root').innerText()).includes('acct-aaa'))

      // ── The neutral label cannot be claimed twice ───────────────────────
      // Two accounts with no display name would land on the same participant
      // row and pool their balances, so the server refuses the second with a
      // 409 and the page explains it in its own words rather than the generic
      // failure. The panel is still open from the case above.
      addState = 'taken'
      await choices.nth(0).check()
      await addBtn.click()
      await page.getByText(dict.bill.members.friendNameTaken, { exact: true }).waitFor()
      assert.ok(!(await page.locator('#root').innerText()).includes('acct-bbb'))

      // ── Empty and error states ──────────────────────────────────────────
      await panel.getByRole('button', { name: dict.common.cancel, exact: true }).click()
      await panel.waitFor({ state: 'hidden' })
      for (const state of ['empty', 'error']) {
        friendState = state
        await page.reload({ waitUntil: 'networkidle' })
        await page.getByText('Group dinner', { exact: true }).click()
        await page.getByRole('button', { name: dict.bill.tab.members }).click()
        await page.getByRole('button', { name: dict.bill.members.fromFriends }).click()
        await page.getByText(state === 'empty'
          ? dict.bill.members.friendsEmpty : dict.bill.members.friendsError, { exact: true }).waitFor()
        assert.equal(await page.locator('.bill-friends__panel')
          .getByRole('button', { name: new RegExp(dict.bill.members.add) }).isDisabled(), true)
      }

      // ── The manual name input is untouched ──────────────────────────────
      const manual = page.getByPlaceholder(dict.bill.members.addPlaceholder)
      await manual.fill('Hand Typed')
      await manual.press('Enter')
      await page.waitForFunction(() => document.body.innerText.includes('Hand Typed'))
      assert.equal(manualPosts, 1, 'the manual path must still post exactly once')

      assert.ok((await page.locator('#root').innerText()).trim())
      assert.deepEqual(errors.pageerrors, [])
      assert.deepEqual(errors.consoleErrors, [])
      console.log(`PASS bill friend picker ${lang} ${width}: list/filter/neutral name, select+add, name-taken 409, failure, empty/error, manual path, no username/overflow`)
      await context.close()
    }
  }
} finally {
  await browser.close()
  await server.stop()
}
