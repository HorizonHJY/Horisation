// Bill expenses by month, with a time filter: mocked API, en/zh at 390/1440.
// Pass = only the newest month is open by default, every filter shows exactly
// the entries on or after its cutoff, months fold from mouse and keyboard, the
// empty state leads back to All, the language switches in place, and the
// balances and settlement read the same under every filter.
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/bill-groups-check.mjs
//   SHOTS_ONLY=before …   just the default page at 390 and 1440, no assertions
//
// The page clock is pinned to TODAY so the cutoffs do not move.
import assert from 'node:assert/strict'
import { mkdirSync } from 'node:fs'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { makeFmt } from '../src/i18n/fmt.js'
import { EXPENSE_CATEGORIES } from '../src/lib/expenseCategories.js'
import {
  ME, REPO, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser,
  loadPlaywright, mockApi, quietInit,
} from './smoke-lib.mjs'

const SHOTS = path.resolve(REPO, 'Doc/fix-shots/2026-12-24-bill-month-groups')
mkdirSync(SHOTS, { recursive: true })
const ONLY = process.env.SHOTS_ONLY

const NOW = '2026-12-24T18:00:00Z'
const BILL_ID = 'ABC123'
const PEOPLE = ['Horizon', 'Mia Chen', 'Leo']

/* 15 months, two entries each, plus both sides of every cutoff and two entries
   without a usable date. Amounts divide by three, so the expected balances are
   exact integers and can be worked out here without the page's own code. */
const DAYS = []
for (let i = 0; i < 15; i++) {
  const d = new Date(Date.UTC(2026, 11 - i, 15))
  const ym = d.toISOString().slice(0, 7)
  DAYS.push(`${ym}-12`, `${ym}-05`)
}
DAYS.push('2026-11-24', '2026-11-23', '2026-09-24', '2026-09-23', '2025-12-24', '2025-12-23', null, 'not-a-date')
const NAMES = ['Costco run', 'Dinner', 'Gas', 'Movie tickets', 'Hotel', 'Coffee']
const EXPENSES = DAYS.map((spentAt, i) => ({
  id: i + 1, desc: `${NAMES[i % 6]} #${i + 1}`, amount: 30 + 3 * (i % 9), spentAt,
  category: EXPENSE_CATEGORIES[i % 6].key, paidBy: i % 4 === 0 ? 'Mia Chen' : 'Horizon', splitAmong: PEOPLE,
}))
const net = Object.fromEntries(PEOPLE.map(p => [p,
  EXPENSES.reduce((s, e) => s + (e.paidBy === p ? e.amount : 0) - e.amount / 3, 0)]))
assert.ok(net.Horizon > 0 && net['Mia Chen'] < 0 && net.Leo < 0, 'fixture: one creditor, two debtors')
const SETTLEMENTS = ['Leo', 'Mia Chen'].map(from => ({ from, to: 'Horizon', amount: -net[from], status: 'open' }))

const CUTOFF = { '1m': '2026-11-24', '3m': '2026-09-24', '1y': '2025-12-24' }
const dated = EXPENSES.filter(e => /^\d{4}-/.test(e.spentAt || ''))
const expected = range => range === 'all' ? EXPENSES : dated.filter(e => e.spentAt >= CUTOFF[range])
const monthsOf = rows => [...new Set(rows.map(e => dated.includes(e) ? e.spentAt.slice(0, 7) : 'none'))]
  .sort((a, b) => a === 'none' ? 1 : b === 'none' ? -1 : b.localeCompare(a))

const { chromium } = await loadPlaywright()
const server = await ensureServer({ port: Number(process.env.SMOKE_PORT || 5201) })
const browser = await launchBrowser(chromium)

async function open({ width, lang, theme = 'light', expenses = EXPENSES }) {
  const context = await browser.newContext({ viewport: VIEWPORTS[width], hasTouch: width === 390 })
  await mockApi(context)
  const bill = {
    id: BILL_ID, name: 'Apartment 2026', created_by: ME, created_at: '2025-10-01T10:00:00',
    closed_at: null, closed_by: null, participants: PEOPLE, expenses, settlements: SETTLEMENTS,
    members: [{ username: ME, display_name: 'Horizon', avatar_url: null, is_owner: true }],
  }
  await context.route('**/api/bill/my', json(() => ({ ok: true, bills: [bill] })))
  await context.route(`**/api/bill/bills/${BILL_ID}`, json(() => ({ ok: true, bill })))
  await context.route(`**/api/bill/bills/${BILL_ID}/expenses`, async route => {
    const e = { id: 900 + bill.expenses.length, ...route.request().postDataJSON() }
    bill.expenses = [...bill.expenses, e]
    await json({ ok: true, expense: e })(route)
  })
  await context.route(`**/api/bill/bills/${BILL_ID}/expenses/*`, async route => {
    const id = Number(route.request().url().split('/').pop())
    bill.expenses = bill.expenses.map(e => e.id === id ? { ...e, ...route.request().postDataJSON() } : e)
    await json({ ok: true })(route)
  })
  const page = await context.newPage()
  await page.clock.setFixedTime(new Date(NOW))
  const errors = collectErrors(page)
  await quietInit(page, lang, theme)
  await page.goto(server.base + '/bill-split', { waitUntil: 'networkidle' })
  await page.getByText('Apartment 2026', { exact: true }).click()
  await page.locator('.exp-date-group').first().waitFor()
  return { context, page, errors, bill }
}
// From the top, or the sticky top bar lands in the middle of a full-page shot.
const shot = async (page, name) => {
  await page.evaluate(() => window.scrollTo(0, 0))
  await page.waitForTimeout(150)
  await page.screenshot({ path: path.join(SHOTS, `${name}.png`), fullPage: true })
}

try {
  if (ONLY) {
    for (const width of [390, 1440]) {
      const { context, page } = await open({ width, lang: width === 390 ? 'zh' : 'en', expenses: EXPENSES.filter(e => e.spentAt !== 'not-a-date') })
      await shot(page, `${ONLY}-${width}`)
      await context.close()
    }
  } else {
    for (const width of [390, 1440]) {
      for (const [lang, dict] of Object.entries({ en, zh })) {
        const { context, page, errors } = await open({ width, lang })
        const x = dict.bill.expenses
        const fmt = makeFmt(lang)
        const label = m => m === 'none' ? x.noDate : fmt.monthYear(`${m}-01`)
        const heads = page.locator('.exp-date-group__head')
        const rows = page.locator('.exp-date-group__body > .card')
        const chip = r => page.locator('.exp-range').getByRole('button', { name: x.range[r], exact: true })
        const tab = key => page.locator('.radio-inputs .radio', { hasText: dict.bill.tab[key] })
        const openLabels = async () => page.locator('.exp-date-group__head[aria-expanded="true"] .exp-date-group__date').allInnerTexts()

        // ── Default: All, newest month only ─────────────────────────────────
        assert.equal(await chip('all').getAttribute('aria-pressed'), 'true')
        assert.deepEqual(await page.locator('.exp-date-group__date').allInnerTexts(), monthsOf(EXPENSES).map(label))
        assert.deepEqual(await openLabels(), [label('2026-12')])
        assert.equal(await rows.count(), 2)
        assert.equal(await page.locator('.exp-range__hint').innerText(), '', 'no hint under All')
        const totalLine = await page.locator('.exp-total').innerText()
        assert.ok(totalLine.includes(fmt.money(EXPENSES.reduce((s, e) => s + e.amount, 0))))
        await shot(page, `after-${width}-${lang}`)

        // ── Per-month count and subtotal ────────────────────────────────────
        for (const [i, m] of monthsOf(EXPENSES).entries()) {
          const inMonth = m === 'none' ? EXPENSES.filter(e => !dated.includes(e)) : dated.filter(e => e.spentAt.startsWith(m))
          const meta = await heads.nth(i).locator('.exp-date-group__meta').innerText()
          assert.ok(meta.includes(String(inMonth.length)) && meta.includes(fmt.money(inMonth.reduce((s, e) => s + e.amount, 0))), `${m}: ${meta}`)
        }

        // ── Fold and unfold, by mouse and by keyboard ───────────────────────
        await heads.nth(1).click()
        assert.equal((await openLabels()).length, 2)
        await heads.nth(0).focus()
        await page.keyboard.press('Enter')
        assert.deepEqual(await openLabels(), [label('2026-11')])
        await page.keyboard.press('Space')
        await heads.nth(1).click()
        assert.deepEqual(await openLabels(), [label('2026-12')])

        // ── Every filter: right entries, same money ─────────────────────────
        const settle = {}
        for (const range of ['all', '1m', '3m', '1y']) {
          await chip(range).click()
          assert.equal(await page.locator('.exp-range [aria-pressed="true"]').count(), 1)
          const want = expected(range)
          assert.deepEqual(await page.locator('.exp-date-group__date').allInnerTexts(), monthsOf(want).map(label), range)
          assert.deepEqual(await openLabels(), [label('2026-12')], `${range}: newest month open`)
          for (let i = 1; i < await heads.count(); i++) await heads.nth(i).click()
          const ids = (await rows.locator('strong:first-child').allInnerTexts())
            .map(s => /#(\d+)/.exec(s)?.[1]).filter(Boolean).map(Number)
          assert.deepEqual(ids.sort((a, b) => a - b), want.map(e => e.id), `${range}: entries`)
          for (let i = 1; i < await heads.count(); i++) await heads.nth(i).click()
          assert.equal(await page.locator('.exp-total').innerText(), totalLine, `${range}: overall total`)
          const hint = page.locator('.exp-range__hint')
          if (range === 'all') assert.equal(await hint.innerText(), '')
          if (range !== 'all') {
            assert.ok((await hint.innerText()).includes(String(want.length)))
            assert.ok((await hint.innerText()).includes(String(EXPENSES.length)))
          }
          assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'page overflow')
          const tops = await page.locator('.exp-range .cat-chip').evaluateAll(els => els.map(el => el.offsetTop))
          assert.equal(new Set(tops).size, 1, `${range}: filter wraps`)
          if (range === '3m') await shot(page, `after-${width}-${lang}-3m`)

          await tab('settlement').click()
          settle[range] = {
            cards: await page.locator('.bal-card').allInnerTexts(),
            plan: await page.locator('.settle').innerText(),
          }
          await tab('expenses').click()
          assert.equal(await chip(range).getAttribute('aria-pressed'), 'true', 'the filter survives a tab switch')
        }
        for (const p of PEOPLE) {
          const card = settle.all.cards.find(c => c.includes(p))
          assert.ok(card?.includes(Math.abs(net[p]).toFixed(2)), `${p}: ${card}`)
        }
        for (const s of SETTLEMENTS) assert.ok(settle.all.plan.includes(fmt.money(s.amount)))
        for (const range of ['1m', '3m', '1y']) assert.deepEqual(settle[range], settle.all, `${range}: settlement moved`)

        // ── The status line is one element whose text changes ───────────────
        await chip('all').click()
        await page.locator('.exp-range__hint').evaluate(el => { window.__hint = el })
        await chip('1m').click()
        assert.equal(await page.locator('.exp-range__hint').evaluate(el => el === window.__hint && el.textContent !== ''), true, 'live region remounted')

        // ── Folds survive a visit to Settlement ─────────────────────────────
        await chip('3m').click()
        await heads.nth(0).click()
        await heads.nth(2).click()
        await tab('settlement').click()
        await tab('expenses').click()
        assert.deepEqual(await openLabels(), [label('2026-10')], 'folds lost on tab switch')
        await heads.nth(0).click()
        await heads.nth(2).click()

        // ── An entry the filter would hide: back to All, its month unfolded ─
        await chip('1m').click()
        await page.getByRole('button', { name: x.add }).click()
        await page.getByPlaceholder(dict.bill.form.descPlaceholder).fill('Old receipt')
        await page.locator('input[type="number"]').fill('30')
        await page.locator('input[type="date"]').fill('2026-01-20')
        await page.locator('.btn-primary', { hasText: dict.bill.form.addConfirm }).click()
        await page.getByText('Old receipt', { exact: true }).waitFor()
        assert.equal(await chip('all').getAttribute('aria-pressed'), 'true')
        assert.deepEqual(await openLabels(), [label('2026-12'), label('2026-01')])

        // ── Editing an entry into a folded month unfolds that month ─────────
        await page.locator('.exp-date-group__body > .card', { hasText: 'Old receipt' }).getByRole('button', { name: x.editOne }).click()
        await page.locator('input[type="date"]').fill('2026-03-20')
        await page.locator('.btn-primary', { hasText: dict.bill.form.saveEdit }).click()
        await page.locator('.exp-date-group', { hasText: label('2026-03') }).getByText('Old receipt', { exact: true }).waitFor()

        // ── Leaving the bill resets the filter and the folds ────────────────
        await chip('1y').click()
        await page.locator('.fa-arrow-left').click()
        await page.getByText('Apartment 2026', { exact: true }).click()
        await heads.first().waitFor()
        assert.equal(await chip('all').getAttribute('aria-pressed'), 'true')
        assert.deepEqual(await openLabels(), [label('2026-12')])

        // ── Language switches in place, filter and folds kept ───────────────
        await chip('3m').click()
        await heads.nth(1).click()
        await page.evaluate(() => { window.__sameDocument = true })
        const other = lang === 'en' ? 'zh' : 'en'
        const od = { en, zh }[other]
        await page.getByRole('button', { name: dict.shell.switchLanguage }).first().click()
        await page.getByRole('menuitemradio', { name: other === 'zh' ? '中文' : 'English' }).click()
        await page.locator('.exp-range').getByRole('button', { name: od.bill.expenses.range['3m'], exact: true }).waitFor()
        assert.equal(await page.evaluate(() => window.__sameDocument), true, 'reloaded')
        assert.deepEqual(await openLabels(), ['2026-12', '2026-11'].map(m => makeFmt(other).monthYear(`${m}-01`)))

        assert.deepEqual(errors.pageerrors, [])
        assert.deepEqual(errors.consoleErrors, [])
        await context.close()

        // ── Nothing in range ────────────────────────────────────────────────
        const old = await open({ width, lang, expenses: EXPENSES.filter(e => !e.spentAt || e.spentAt < '2026-01-01') })
        const p2 = old.page
        await p2.locator('.exp-range').getByRole('button', { name: x.range['1m'], exact: true }).click()
        await p2.getByText(x.rangeEmpty, { exact: true }).waitFor()
        assert.equal(await p2.locator('.exp-date-group').count(), 0)
        await shot(p2, `empty-${width}-${lang}`)
        if (width === 390) {
          const box = await p2.getByRole('button', { name: x.showAll, exact: true }).boundingBox()
          assert.ok(box.height >= 44, `Show all is ${box.height}px on touch`)
        }
        await p2.getByRole('button', { name: x.showAll, exact: true }).click()
        assert.ok(await p2.locator('.exp-date-group').count() > 0)
        assert.deepEqual(old.errors.pageerrors, [])
        await old.context.close()
        console.log(`PASS bill month groups ${lang} ${width}`)
      }
      const dark = await open({ width, lang: 'en', theme: 'dark' })
      await dark.page.locator('.exp-range button').nth(1).click()
      await shot(dark.page, `after-${width}-en-3m-dark`)
      await dark.context.close()
    }
  }
} finally {
  await browser.close()
  await server.stop()
}
