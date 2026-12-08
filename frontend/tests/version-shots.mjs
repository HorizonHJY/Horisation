// Screenshot the System → Version section at 390 and 1440, en + zh.
// Mocks the auth and version endpoints so no Flask or _data/ is required.
//
// Env:
//   PLAYWRIGHT_MODULE  path to the installed `playwright` package
//   CHROME_PATH        chromium / chrome-for-testing executable
//   TEST_URL           Vite dev URL (default http://127.0.0.1:5188)
//   SHOTS_DIR          where to write the four PNGs

import path from 'node:path'
import { mkdir } from 'node:fs/promises'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5188'
const OUT  = process.env.SHOTS_DIR || path.resolve('Doc/fix-shots/20261208')

await mkdir(OUT, { recursive: true })

const USER = { id: 1, username: 'horizon', display_name: 'Horizon', role: 'horizon', lang: null,
  role_info: { permissions: ['admin'] } }

const CURRENT = {
  version: '1.0.10',
  git_sha: '9ce1b8d',
  released_at: '2026-12-08T22:15:26Z',
  summary_zh: '首页、Groups v2、Market/Wanted 筛选、塔罗与 MBTI 等页面完成双语整合,筛选抽屉与 chip 在 390/1440 两端统一。',
  summary_en: 'Full bilingual pass across Home, Groups v2, Market/Wanted filters, tarot and MBTI; one unified filter sheet with chips works cleanly at 390 and 1440.',
}

const HISTORY = [
  CURRENT,
  { version: '1.0.09', git_sha: 'ab438c6', released_at: '2026-12-06T12:00:00Z',
    summary_zh: 'Market 商品可暂时下架/重新上架,My Listings 新增多选与批量 pause/relist/delete 工具条。',
    summary_en: "Listings can be paused and relisted; My Listings added multi-select with bulk pause / relist / delete and a reason-tagged skip list." },
  { version: '1.0.08', git_sha: 'a3b4c5d', released_at: '2026-12-06T00:00:00Z',
    summary_zh: '聊天里一键「留给 TA」:Reserved 记住具体买家,Mark Sold 自动用它开 Deal,无需再手挑。',
    summary_en: "Chat gained a one-tap 'Reserve for them': the listing remembers the buyer, and Mark Sold opens the deal with that buyer prefilled." },
  { version: '1.0.07', git_sha: 'f8a9b3c', released_at: '2026-12-03T00:00:00Z',
    summary_zh: 'About 页搬到 profile.horizonyhj.com,站内删掉对应路由、组件和导航项,Recent 自动过滤失效入口。',
    summary_en: 'About moved out to profile.horizonyhj.com; its route, component and nav entry are removed and Recent drops the dead link automatically.' },
  { version: '1.0.06', git_sha: 'e4f5a2b', released_at: '2026-12-02T12:00:00Z',
    summary_zh: '商品漏斗统计:每件商品记曝光→点击→联系三段,卖家和管理员可查 CTR 与联系率。',
    summary_en: 'Listings funnel records impressions → clicks → contacts per item; sellers and admins can read CTR and contact rate from the new endpoints.' },
  { version: '1.0.05', git_sha: 'd2e3f1a', released_at: '2026-12-02T00:00:00Z',
    summary_zh: 'Market 封面图加载前显示 spinner,解码失败回退占位图,解决慢网络下 3:4 容器被撑爆的瞬间。',
    summary_en: 'Market cover images show a spinner until decoded and a placeholder on failure, fixing the brief layout break on slow networks.' },
  { version: '1.0.04', git_sha: 'c7a19e4', released_at: '2026-11-19T00:00:00Z',
    summary_zh: '首页「今日摄位」三槽轮换:热门/上新/轮换每天各占一槽,冷货优先翻出,「换一批」只动轮换位。',
    summary_en: "Home 'Today's shelf' rotates three deterministic slots daily — hot, fresh, rotate — so cold listings surface instead of the same three sticking for weeks." },
  { version: '1.0.03', git_sha: '8b1f2c0', released_at: '2026-11-18T12:00:00Z',
    summary_zh: 'Market 的 My Listings 支持把当前列表导出为 A4 PDF 画册,苹果产品书调子的版式,一页十二到十六条。',
    summary_en: "Market can export the current My Listings as an A4 PDF catalog, Apple-productbook style, 12–16 items per page via the browser's print pipeline." },
  { version: '1.0.02', git_sha: '6329f5d', released_at: '2026-11-18T00:00:00Z',
    summary_zh: '中文/日文/韩文输入法回车确认候选字时不再把半截拼音发出去,七处输入框统一走 isImeEnter 兜底。',
    summary_en: 'IME Enter no longer sends a half-typed Pinyin/Kana as a message; seven inputs share one isImeEnter helper with a Safari keyCode 229 fallback.' },
  { version: '1.0.01', git_sha: '07f49b0', released_at: '2026-11-04T00:00:00Z',
    summary_zh: '商品卡片与详情显示「新/旧」程度的小标签,买家终于能一眼看出成色而不是只看 chip 筛选。',
    summary_en: 'Listing cards and the detail modal now show a condition pill so buyers can tell new from used without touching the filters.' },
]

async function mock(context) {
  // Reverse-order fallthrough: last route registered wins.
  await context.route('**/api/**', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true }),
  }))
  await context.route('**/api/auth/check-session', r => r.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({ ok: true, logged_in: true, user: USER }),
  }))
  await context.route('**/api/market/categories/all', r => r.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({ ok: true, categories: [] }),
  }))
  await context.route('**/api/auth/db-info', r => r.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({ ok: true, files: [{ name: 'market.db', size: 1024 * 256 }] }),
  }))
  await context.route('**/api/version/history*', r => r.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({ ok: true, releases: HISTORY }),
  }))
  await context.route('**/api/version', r => r.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({ ok: true, release: CURRENT }),
  }))
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const cases = [
  { lang: 'en', width: 1440, height: 900, name: 'version-en-1440.png' },
  { lang: 'en', width: 390,  height: 844, name: 'version-en-390.png' },
  { lang: 'zh', width: 1440, height: 900, name: 'version-zh-1440.png' },
  { lang: 'zh', width: 390,  height: 844, name: 'version-zh-844.png' },
  { lang: 'zh', width: 390,  height: 844, name: 'version-zh-390.png' },
]

for (const c of cases.filter((_, i) => i !== 3)) {  // drop the duplicate entry 'version-zh-844'
  const context = await browser.newContext({ viewport: { width: c.width, height: c.height } })
  await mock(context)
  const page = await context.newPage()
  await page.addInitScript((l) => {
    localStorage.setItem('archbay.lang', l)
  }, c.lang)
  await page.goto(`${BASE}/admin/system`, { waitUntil: 'networkidle' })
  // Let the useEffect fire its two fetches and render.
  await page.waitForSelector('[data-testid="version-current-value"]', { timeout: 10_000 })
  await page.waitForSelector('[data-testid="version-history"] li', { timeout: 10_000 })
  const target = path.join(OUT, c.name)
  await page.screenshot({ path: target, fullPage: true })
  console.log('wrote', target)
  await context.close()
}
await browser.close()
