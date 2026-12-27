// Page-shell survey: every routed page at one or more widths, against the
// smoke-lib mocked API. For each page it records the content area, the page's
// own outer block (width, max-width, side gaps) and the page title (tag,
// class, size, position), saves a screenshot, and prints one table.
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… [WIDTHS=1440,390] [LANGS=en] [PREFIX=after] \
//   [STRICT=1] [DATA=1] [THEME=dark] [ONLY=market,groups] node tests/page-shell-check.mjs
//
// STRICT=1 turns the table into assertions (exit 1 on a miss):
// - no horizontal page overflow, no pageerror / console error;
// - one visible <h1> per page, and on a desktop width it starts at the
//   content area's left edge, at the shared size, at the same top as every
//   other page of the same kind;
// - the page's outer block fills the content area (no page-level max-width);
// - every page title starts with one icon, the sidebar's icon for that route,
//   at the same size and gap relative to the title and centred on its text.
//   A crop of each title is saved as <PREFIX>-title-<page>-<lang>-<width>.png.
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, printTable, quietInit } from './smoke-lib.mjs'

const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-page-shell-shots')
const WIDTHS = (process.env.WIDTHS || '1440,390').split(',').map(Number)
const LANGS = (process.env.LANGS || 'en').split(',')
const PREFIX = process.env.PREFIX || 'shell'
const STRICT = process.env.STRICT === '1'
const THEME = process.env.THEME || 'light'
await fs.mkdir(OUT, { recursive: true })

// `bleed`: pages that paint their own full-bleed surface (their palette runs
// to the edges of the content area, so the outer block is wider than it).
export const PAGES = [
  ['market', '/market'], ['sublets', '/sublets'], ['fx', '/fx'], ['feedback', '/feedback'], ['tasks', '/tasks'],
  ['groups', '/groups'], ['places', '/places'], ['bazi', '/bazi'], ['mbti', '/mbti'], ['pet', '/pet'], ['farm', '/farm'],
  ['fun-tests', '/fun/tests'], ['fun-games', '/fun/games'], ['fun-party', '/fun/party'], ['truth-or-dare', '/fun/truth-or-dare'], ['undercover', '/fun/undercover'],
  ['friends', '/friends'], ['tarot', '/tarot'], ['hormemo', '/hormemo'], ['travel', '/travel'], ['travel-guides', '/travel/guides'],
  ['bill-split', '/bill-split'], ['gomoku', '/fun/gomoku-online'], ['profile', '/profile'], ['tarot-history', '/tarot/history'],
  ['admin', '/admin'], ['system', '/admin/system'],
]
const ONLY = process.env.ONLY ? process.env.ONLY.split(',') : null

// DATA=1: a dozen listings, groups and places, so the card pages are judged
// with cards on them and not as empty states.
const cover = (hue) => 'data:image/svg+xml,' + encodeURIComponent(
  `<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"><rect width="640" height="480" fill="hsl(${hue} 35% 62%)"/><circle cx="470" cy="150" r="90" fill="hsl(${hue} 45% 78%)"/><rect y="330" width="640" height="150" fill="hsl(${hue} 30% 42%)"/></svg>`)
const N = [...Array(12).keys()]
async function seed(context) {
  const listings = N.map(i => ({
    id: `l${i}`, title: ['Desk lamp', 'IKEA desk 120×60', 'Rice cooker', 'Winter coat, size M'][i % 4], price: 12 + i * 7, category: 'furniture',
    status: 'active', seller_username: 'mia', seller_display: 'Mia', images: [{ id: i, url: cover(i * 30) }],
    created_at: '2026-12-01T00:00:00', updated_at: '2026-12-01T00:00:00', pickup_available: true, delivery_available: i % 2 === 0,
    condition: i % 3 ? 'used' : 'new', description: '', view_count: 3,
  }))
  await context.route('**/api/market/listings*', json({ ok: true, listings, total: listings.length, has_more: false }))
  await context.route('**/api/market/categories', json({ ok: true, categories: [{ slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch', order: 1, active: true }] }))
  const groups = N.slice(0, 8).map(i => ({
    id: `00000000-0000-4000-8000-00000000000${i}`, name: ['Sunday hikers', 'Board games', 'Hot pot club', 'Badminton'][i % 4], description: 'Every other weekend, all levels welcome.',
    category: '', cover_url: cover(200 + i * 20), visibility: 'public', join_policy: 'open', my_status: i % 3 ? null : 'member',
    member_count: 3 + i, max_members: 20, members: [], owner: 'mia', owner_display: 'Mia', recruit: null, pending_requests: 0,
  }))
  await context.route('**/api/groups/lobby*', json({ ok: true, groups, categories: [] }))
  const places = N.slice(0, 8).map(i => ({
    id: `p${i}`, title: ['Soup dumpling house', 'Forest Park loop', 'Night market', 'Tea room'][i % 4], subtitle: 'Worth the drive', category: 'restaurant', cuisine: 'chinese',
    price_per_person: 25, score: null, top_dishes: [], published: true, cover_url: cover(20 + i * 25), created_at: '2026-12-01T00:00:00', summary: '', body: '', address: '',
    rating: null, difficulty: null, distance_km: null, duration_min: null,
  }))
  await context.route('**/api/places', json({ ok: true, categories: [{ slug: 'restaurant' }], cuisines: [{ slug: 'chinese' }], places }))
}

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const rows = []
let failed = false

for (const lang of LANGS) for (const width of WIDTHS) {
  const context = await browser.newContext({ viewport: { width, height: width < 700 ? 844 : 900 } })
  await mockApi(context)
  if (process.env.DATA === '1') await seed(context)
  for (const [name, route] of PAGES) {
    if (ONLY && !ONLY.includes(name)) continue
    const page = await context.newPage()
    const errors = collectErrors(page)
    await quietInit(page, lang, THEME)
    const row = { page: name, at: `${lang}@${width}` }
    try {
      await page.goto(server.base + route, { waitUntil: 'networkidle' })
      await page.waitForTimeout(350)
      Object.assign(row, await page.evaluate((route) => {
        const pc = document.querySelector('.page-content')
        if (!pc) return { note: 'no .page-content' }
        const cs = getComputedStyle(pc)
        const box = pc.getBoundingClientRect()
        const left = box.left + parseFloat(cs.paddingLeft), right = box.right - parseFloat(cs.paddingRight)
        const visible = el => { const r = el.getBoundingClientRect(); return r.width > 1 && r.height > 1 && getComputedStyle(el).visibility !== 'hidden' }
        // The page's own outer block: the widest direct child of the content area.
        const kids = [...pc.children].filter(visible)
        const outer = kids.sort((a, b) => b.getBoundingClientRect().width - a.getBoundingClientRect().width)[0]
        const o = outer?.getBoundingClientRect()
        const h1s = [...pc.querySelectorAll('h1')].filter(visible)
        const title = h1s[0] || [...pc.querySelectorAll('h2')].filter(visible)[0]
        const t = title?.getBoundingClientRect()
        // The title's icon, measured against the title's own font size.
        const font = title ? parseFloat(getComputedStyle(title).fontSize) : 0
        const svgs = title ? [...title.querySelectorAll('svg')].filter(visible) : []
        const icon = title?.querySelector('svg.page-head__icon')
        const lucide = el => [...(el?.classList || [])].filter(c => c.startsWith('lucide-') && c !== 'lucide-icon').sort().join(' ') || ''
        const ic = {}
        if (icon) {
          const ir = icon.getBoundingClientRect()
          const walker = document.createTreeWalker(title, NodeFilter.SHOW_TEXT)
          let node = walker.nextNode()
          while (node && !node.textContent.trim()) node = walker.nextNode()
          const range = document.createRange()
          if (node) range.selectNodeContents(node)
          const tr = node ? range.getClientRects()[0] : null
          const r2 = n => Math.round(n * 100) / 100
          Object.assign(ic, {
            iSize: r2(ir.width / font), iSquare: Math.abs(ir.width - ir.height) < 0.5 ? '' : 'NO',
            iGap: tr ? r2((tr.left - ir.right) / font) : '-',
            iMid: tr ? r2(((ir.top + ir.height / 2) - (tr.top + tr.height / 2)) / font) : '-',
            iFirst: tr && ir.right <= tr.left + 0.5 && Math.abs(ir.left - t.left) < 1 ? '' : 'NO',
            icon: lucide(icon).replace(/lucide-/g, ''),
          })
        }
        const navIcon = lucide(document.querySelector(`.sidebar a[href="${route}"] svg`)).replace(/lucide-/g, '')
        return {
          icons: svgs.length, ...ic, navIcon,
          area: Math.round(right - left),
          outer: outer ? `${outer.tagName.toLowerCase()}.${String(outer.className).split(' ').slice(0, 3).join('.')}` : '-',
          width: o ? Math.round(o.width) : 0,
          maxw: outer ? getComputedStyle(outer).maxWidth : '-',
          gapL: o ? Math.round(o.left - left) : 0,
          gapR: o ? Math.round(right - o.right) : 0,
          h1: h1s.length,
          title: title ? `${title.tagName.toLowerCase()}.${String(title.className).split(' ')[0]}` : '-',
          text: title ? title.innerText.trim().replace(/\s+/g, ' ').slice(0, 18) : '',
          size: title ? Math.round(parseFloat(getComputedStyle(title).fontSize) * 10) / 10 : 0,
          tLeft: t ? Math.round(t.left - left) : 0,
          tTop: t ? Math.round(t.top - box.top) : 0,
          overflow: document.documentElement.scrollWidth > innerWidth ? 'YES' : '',
        }
      }, route))
      await page.screenshot({ path: path.join(OUT, `${PREFIX}-${name}-${lang}-${width}.png`) })
      const h1 = page.locator('.page-content h1:visible').first()
      if (await h1.count()) {
        const b = await h1.boundingBox()
        await page.screenshot({ path: path.join(OUT, `${PREFIX}-title-${name}-${lang}-${width}.png`),
          clip: { x: Math.max(0, b.x - 16), y: Math.max(0, b.y - 12), width: Math.min(width - Math.max(0, b.x - 16), 520), height: b.height + 24 } })
      }
    } catch (e) {
      row.note = String(e.message || e).split('\n')[0].slice(0, 60)
    }
    row.errors = errors.pageerrors.length + errors.consoleErrors.length
    if (row.errors && process.env.SHOW_ERRORS) console.error(name, errors.pageerrors.concat(errors.consoleErrors).join('\n').slice(0, 600))
    rows.push(row)
    await page.close()
  }
  await context.close()
}
await browser.close()
await server.stop?.()
printTable(rows, ['page', 'at', 'area', 'outer', 'width', 'maxw', 'gapL', 'gapR', 'h1', 'title', 'text', 'size', 'tLeft', 'tTop', 'icons', 'icon', 'navIcon', 'iSize', 'iGap', 'iMid', 'iSquare', 'iFirst', 'overflow', 'errors', 'note'])
if (STRICT) {
  const { strictProblems } = await import('./page-shell-rules.mjs')
  const problems = strictProblems(rows)
  for (const p of problems) console.error('FAIL', p)
  failed = problems.length > 0
  console.log(failed ? `\n${problems.length} problem(s)` : '\nPASS')
}
process.exit(failed ? 1 : 0)
