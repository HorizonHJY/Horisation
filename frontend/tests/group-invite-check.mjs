// Group invitation interaction gate: mocked API/socket, en/zh at 390/1440.
// PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/group-invite-check.mjs
import assert from 'node:assert/strict'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import {
  ME, VIEWPORTS, chatsPlus, collectErrors, ensureServer, json, launchBrowser, loadPlaywright,
  mockApi, quietInit, sleep,
} from './smoke-lib.mjs'

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const gid = 'ea623062-ec31-4b6b-ac23-ce7d1ee877b2'
const friends = [
  { username: ME, display_name: 'Horizon' },
  { username: 'already-private-id', display_name: 'Existing member' },
  { username: 'friend-private-a', display_name: 'A'.repeat(100) },
  { username: 'friend-private-b', display_name: '   ' },
]

try {
  for (const width of [390, 1440]) {
    for (const [lang, dict] of Object.entries({ en, zh })) {
      const context = await browser.newContext({ viewport: VIEWPORTS[width] })
      await mockApi(context)
      const group = {
        id: gid, name: 'Walking club', owner: ME, owner_display: 'Horizon',
        my_status: 'member', visibility: 'public', join_policy: 'request', member_count: 2,
        members: [
          { username: ME, display_name: 'Horizon', role: 'owner' },
          { username: 'already-private-id', display_name: 'Existing member', role: 'member' },
        ],
      }
      let listReads = 0
      let detailReads = 0
      let friendState = 'success'
      let inviteState = 'partial'
      let inFlight = 0
      const posts = []
      await context.route('**/api/groups', json(() => { listReads++; return { ok: true, groups: [group] } }))
      await context.route('**/api/groups/lobby*', json({ ok: true, groups: [group] }))
      await context.route(`**/api/groups/${gid}`, json(() => { detailReads++; return { ok: true, group } }))
      await context.route('**/api/friends/list', async route => {
        await sleep(150)
        const ok = friendState !== 'error'
        await json({ ok, friends: friendState === 'empty' ? [] : friends,
          error: ok ? undefined : 'DO NOT DISPLAY friend-private-a' }, ok ? 200 : 500)(route)
      })
      await context.route(`**/api/groups/${gid}/members`, async route => {
        assert.equal(inFlight, 0, 'invites must be sequential')
        inFlight++
        const { username } = route.request().postDataJSON()
        posts.push(username)
        await sleep(100)
        const ok = inviteState !== 'failed' && username === 'friend-private-a'
        if (ok) {
          group.members.push({ ...friends.find(f => f.username === username), role: 'member' })
          group.member_count++
        }
        inFlight--
        await json({ ok, error: ok ? undefined : `private account ${username}` }, ok ? 201 : 400)(route)
      })
      const page = await context.newPage()
      const errors = collectErrors(page)
      await quietInit(page, lang)
      const composer = page.locator('.fr-compose')
      await page.goto(server.base + `/groups?keep=1&g=${gid}#invited`, { waitUntil: 'networkidle' })
      const row = page.locator('.fr-conv').filter({ hasText: group.name })
      const back = page.getByRole('button', { name: dict.friends.pane.back, exact: true })
      const close = async () => { if (await back.isVisible()) await back.click(); else await page.locator('.fr-close').click() }
      const menu = page.locator('.fr-ph .fr-more__btn')
      await composer.waitFor()
      assert.equal(await page.locator('.fr-ph__title').innerText(), group.name)
      assert.equal(new URL(page.url()).pathname + new URL(page.url()).search, '/friends', 'the old link lands on Chats and is consumed')
      assert.equal(await page.evaluate(() => history.state.idx), 0, 'router history state must survive')
      const inviteItem = page.locator('.fr-menu__item').filter({ hasText: dict.groups.room.invite })
      const invite = async () => { await menu.click(); await inviteItem.click() }
      await invite()
      await page.getByRole('status').filter({ hasText: dict.groups.room.inviteLoading }).waitFor()
      const modal = page.getByRole('dialog')
      const choices = modal.getByRole('checkbox')
      await choices.first().waitFor()
      assert.equal(await choices.count(), 2, 'owner and existing member must be filtered')
      assert.ok((await modal.innerText()).includes(dict.common.member), 'blank name has neutral fallback')
      for (const friend of friends) assert.ok(!(await modal.innerText()).includes(friend.username), 'username leaked')
      const submit = modal.getByRole('button', { name: dict.groups.room.inviteSubmit })
      assert.equal(await submit.isDisabled(), true)
      await choices.nth(0).check()
      await choices.nth(1).check()
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'page overflow')
      assert.equal(await modal.evaluate(el => el.scrollWidth <= el.clientWidth), true, 'modal overflow')
      await page.screenshot({ path: `/tmp/hz-group-invite-${lang}-${width}.png`, fullPage: true })
      await submit.click()
      assert.equal(await modal.locator('button[type=submit]').isDisabled(), true)
      await modal.waitFor({ state: 'hidden' })
      assert.deepEqual(posts, ['friend-private-a', 'friend-private-b'])
      assert.equal(group.member_count, 3)
      const expectedToast = dict.groups.room.inviteDone.replace('{n}', '1').replace('{skipped}', '1')
      assert.equal(await page.locator('.app-toast').innerText(), expectedToast)
      assert.ok(detailReads >= 2, 'detail did not refresh after inviting')

      // All failures retain a localized error; raw server text is never displayed.
      inviteState = 'failed'
      await invite()
      await choices.first().waitFor()
      assert.equal(await choices.count(), 1)
      await choices.check()
      await submit.click()
      await modal.getByRole('alert').waitFor()
      assert.equal(await modal.getByRole('alert').innerText(), dict.groups.room.inviteError)
      assert.ok(!(await modal.innerText()).includes('friend-private-b'))
      await modal.getByRole('button', { name: dict.common.cancel, exact: true }).click()

      for (const state of ['empty', 'error']) {
        friendState = state
        await invite()
        await modal.getByText(dict.groups.room[state === 'empty' ? 'inviteEmpty' : 'inviteError'], { exact: true }).waitFor()
        assert.equal(await submit.isDisabled(), true)
        await page.keyboard.press('Escape')
        await modal.waitFor({ state: 'hidden' })
      }

      // An online invite updates the list and an already-open nonmember preview.
      group.owner = 'another-private-owner'
      group.owner_display = 'Trail Guide'
      group.my_status = 'none'
      await close()
      await context.route(`**/api/groups/${gid}/preview`, json({ ok: true, group }))
      await chatsPlus(page, 1)
      await page.locator('.gr-card').click()
      await page.locator('.gr-about').waitFor()
      assert.equal(await composer.count(), 0)
      await sleep(100) // Let the newly mounted room subscribe before the server event.
      const beforeList = listReads
      const beforeDetail = detailReads
      group.my_status = 'member'
      await page.evaluate(id => window.__hzFakeSocket.receive('group_added', { gid: id, name: 'Walking club' }), gid)
      await composer.waitFor()
      assert.ok(listReads > beforeList, 'socket did not refresh group list')
      assert.ok(detailReads > beforeDetail, 'socket did not refresh open group')
      assert.equal((await menu.click(), await inviteItem.count()), 0, 'non-owner invite visible')
      await page.keyboard.press('Escape')
      // Consumed links stay consumed after returning to the list and refreshing.
      await close()   // opened from Find groups, so back goes there first
      await page.locator('.gr-card').waitFor()
      await close()
      await row.waitFor()
      const beforeReload = detailReads
      await page.reload({ waitUntil: 'networkidle' })
      await row.waitFor()
      assert.equal(detailReads, beforeReload, 'refresh reopened a consumed deep link')

      // Simulate router-observed query changes without remounting the page.
      const navigate = async href => {
        await page.evaluate(url => {
          history.pushState(history.state, '', url)
          window.dispatchEvent(new PopStateEvent('popstate', { state: history.state }))
        }, href)
        await page.waitForFunction(() => !new URLSearchParams(location.search).has('g'))
      }
      let previewReads = 0
      group.my_status = 'none'
      await context.route(`**/api/groups/${gid}`, json(() => {
        detailReads++
        return { ok: false }
      }, 403))
      await context.route(`**/api/groups/${gid}/preview`, json(() => {
        previewReads++
        return { ok: true, group }
      }))
      await navigate(`/groups?g=${gid}`)
      await page.locator('.gr-about').waitFor()
      assert.ok(previewReads > 0, 'nonmember link did not fall back to preview')
      assert.equal(await composer.count(), 0)

      const otherId = '6ed79784-93f3-47ad-a853-a81cd9e05211'
      await context.route(`**/api/groups/${otherId}`, json({
        ok: true, group: { ...group, id: otherId, name: 'Another group', my_status: 'member' },
      }))
      await navigate(`/groups?g=${otherId}`)
      await page.locator('.fr-ph__title', { hasText: 'Another group' }).waitFor()
      await composer.waitFor()

      await close()
      await row.waitFor()
      await context.route(`**/api/groups/${gid}/preview`, json(() => {
        previewReads++
        return { ok: false }
      }, 404))
      const failedPreview = page.waitForResponse(r => r.url().endsWith(`/api/groups/${gid}/preview`))
      await navigate(`/groups?g=${gid}`)
      await failedPreview
      await page.waitForLoadState('networkidle')
      assert.equal(await page.locator('.fr-ph').count(), 0, 'failed link should stay on list')
      assert.equal(await page.locator('.app-toast').count(), 0, 'failed link should be silent')

      const requests = []
      page.on('request', r => { if (/\/api\/groups\/(?!categories$)/.test(r.url())) requests.push(r.url()) })
      for (const invalid of ['', 'not-a-uuid', '../friends', 'x?y#z', '%ZZ']) {
        await navigate(`/groups?g=${encodeURIComponent(invalid)}`)
        assert.equal(await page.locator('.fr-ph').count(), 0)
      }
      assert.deepEqual(requests, [], 'invalid IDs must not trigger group requests')
      assert.ok((await page.locator('#root').innerText()).trim())
      assert.deepEqual(errors.pageerrors, [])
      assert.deepEqual(errors.consoleErrors, [])
      console.log(`PASS groups invite ${lang} ${width}: selection/filter, sequential partial success, failure/empty/loading, socket list+room, deep link/member/preview/query changes/refresh/invalid/failure, no username/overflow`)
      await context.close()
    }
  }
} finally {
  await browser.close()
  await server.stop()
}
