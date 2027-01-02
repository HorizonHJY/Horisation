// Run with: npm test (from frontend/) — plain ES modules, no bundler needed.

import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join, resolve, dirname, extname, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

import en from '../en.js'
import zh from '../zh.js'
import { flatten, translate, pick, errText } from '../dict.js'
import { ENUM_GROUPS, enumKey } from '../../lib/marketEnums.js'

const __dirname = dirname(fileURLToPath(import.meta.url))
const SRC_DIR   = resolve(__dirname, '../..')          // frontend/src/
const I18N_DIR  = resolve(__dirname, '..')             // frontend/src/i18n/
const BUDGET_PATH = resolve(SRC_DIR, '../../scripts/i18n-budget.json')
const BACKEND_DIR = resolve(SRC_DIR, '../../Backend/Controller')
const EXTS = new Set(['.js', '.jsx'])

/** `key_one` / `key_other` (English plural forms) count as the base `key`,
 *  which is what zh.js carries because Chinese has no plural forms. */
const PLURAL_SUFFIX = /_(one|other)$/
const baseKey = k => k.replace(PLURAL_SUFFIX, '')

function normalizedKeys(flat) {
  return [...new Set(Object.keys(flat).map(baseKey))].sort()
}

function walk(dir, visit) {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    if (statSync(full).isDirectory()) walk(full, visit)
    else if (EXTS.has(extname(entry))) visit(full)
  }
}

// ── 1. Key parity (plural-normalized) ────────────────────────────────────────
test('en and zh have identical key sets after plural normalization', () => {
  const enKeys = normalizedKeys(flatten(en))
  const zhKeys = normalizedKeys(flatten(zh))
  const missing = enKeys.filter(k => !zhKeys.includes(k))
  const extra   = zhKeys.filter(k => !enKeys.includes(k))
  assert.equal(missing.length, 0, `Keys in en but not zh:\n  ${missing.slice(0, 10).join('\n  ')}`)
  assert.equal(extra.length, 0, `Keys in zh but not en:\n  ${extra.slice(0, 10).join('\n  ')}`)
})

test('every English plural key has both _one and _other', () => {
  const enFlat = flatten(en)
  const bad = Object.keys(enFlat)
    .filter(k => PLURAL_SUFFIX.test(k))
    .map(baseKey)
    .filter((k, i, arr) => arr.indexOf(k) === i)
    .filter(k => !(`${k}_one` in enFlat && `${k}_other` in enFlat))
  assert.equal(bad.length, 0, `Incomplete plural sets in en: ${bad.join(', ')}`)
})

// ── 2. Placeholder parity: {var} sets must match for each (normalized) key ───
test('en and zh have matching {var} placeholders per key', () => {
  const enFlat = flatten(en)
  const zhFlat = flatten(zh)
  const getVars = str => new Set((str.match(/\{(\w+)\}/g) || []).map(m => m.slice(1, -1)))
  const zhFor = key => zhFlat[key] ?? zhFlat[baseKey(key)] ?? ''

  const mismatches = []
  for (const key of Object.keys(enFlat)) {
    const ev = getVars(enFlat[key] ?? '')
    const zv = getVars(zhFor(key))
    const diff = [...ev].filter(v => !zv.has(v)).concat([...zv].filter(v => !ev.has(v)))
    if (diff.length) mismatches.push(`${key}: en={${[...ev]}} zh={${[...zv]}}`)
  }
  assert.equal(mismatches.length, 0, `Placeholder mismatches:\n  ${mismatches.slice(0, 5).join('\n  ')}`)
})

// ── 3. Missing-key behaviour and interpolation ───────────────────────────────
test('translate returns the key name for a missing key (prod/node fallback)', () => {
  const ghost = '__test__.ghost.key.does.not.exist'
  const result = translate('en', ghost)
  assert.ok(typeof result === 'string' && result.length > 0, 'Missing key must return a non-empty string')
  assert.ok(result.includes(ghost) || result === ghost, `Expected result to contain the key; got: "${result}"`)
})

test('translate fills in {var} placeholders', () => {
  assert.equal(translate('en', 'shell.waiting', { count: 3 }), '3 waiting')
  assert.equal(translate('zh', 'shell.waiting', { count: 5 }), '5 条待处理')
})

// ── 4. Plurals: Intl.PluralRules for English, base key for Chinese ───────────
test('plural: English picks _one / _other via Intl.PluralRules', () => {
  assert.equal(translate('en', 'market.review.star', { count: 1 }), '1 star')
  assert.equal(translate('en', 'market.review.star', { count: 2 }), '2 stars')
  assert.equal(translate('en', 'market.review.star', { count: 0 }), '0 stars')
})

test('plural: Chinese uses the base key regardless of count', () => {
  assert.equal(translate('zh', 'market.review.star', { count: 1 }), '1 星')
  assert.equal(translate('zh', 'market.review.star', { count: 5 }), '5 星')
})

test('plural: a count on a non-plural key is ordinary interpolation', () => {
  assert.equal(translate('en', 'shell.waiting', { count: 1 }), '1 waiting')
})

// ── 5. pick(): one language from a server row ────────────────────────────────
test('pick returns label_zh for zh and label for en, falling back to label', () => {
  const row = { label: 'Clothing', label_zh: '衣服' }
  assert.equal(pick(row, 'en'), 'Clothing')
  assert.equal(pick(row, 'zh'), '衣服')
  assert.equal(pick({ label: 'Decor', label_zh: '' }, 'zh'), 'Decor')
  assert.equal(pick(null, 'zh'), '')
})

// ── 6. Enum completeness: every code has text in both languages ──────────────
test('every market enum code exists in en and zh', () => {
  const enFlat = flatten(en)
  const zhFlat = flatten(zh)
  const missing = []
  for (const [group, codes] of Object.entries(ENUM_GROUPS)) {
    for (const code of codes) {
      const key = enumKey(group, code)
      if (!(key in enFlat)) missing.push(`en: ${key}`)
      if (!(key in zhFlat)) missing.push(`zh: ${key}`)
    }
  }
  assert.equal(missing.length, 0, `Enum codes without dictionary text:\n  ${missing.join('\n  ')}`)
})

// ── 7. Call reconciliation: every t('key') literal must be in the dict ───────
test('all t(\'key\') string literals in src resolve to dict keys', () => {
  const enFlat = flatten(en)
  const known = key => key in enFlat || `${key}_other` in enFlat
  const missing = []
  walk(SRC_DIR, full => {
    if (full.startsWith(I18N_DIR)) return
    const src = readFileSync(full, 'utf8')
    for (const m of src.matchAll(/\bt\(\s*['"]([^'"\s][^'"]*)['"]\s*[,)]/g)) {
      if (!known(m[1])) missing.push(`${m[1]}  (${relative(SRC_DIR, full)})`)
    }
  })
  assert.equal(missing.length, 0, `Calls referencing unknown dict keys:\n  ${missing.slice(0, 10).join('\n  ')}`)
})

// ── 8. CJK ratchet, per file ─────────────────────────────────────────────────
// scripts/i18n-budget.json: { default: N, files: { "pages/Foo.jsx": N } }.
// A file not listed may hold at most `default` CJK lines; listed files may
// not exceed their own number. Lower a number when you migrate strings.
function cjkCounts() {
  const counts = {}
  walk(SRC_DIR, full => {
    if (full.startsWith(I18N_DIR)) return
    const n = readFileSync(full, 'utf8').split('\n').filter(l => /\p{Script=Han}/u.test(l)).length
    if (n) counts[relative(SRC_DIR, full).replace(/\\/g, '/')] = n   // budget keys use / on every OS
  })
  return counts
}

test('CJK line count per file does not exceed scripts/i18n-budget.json', () => {
  let budget
  try { budget = JSON.parse(readFileSync(BUDGET_PATH, 'utf8')) } catch { return }   // no budget → not configured
  assert.equal(typeof budget.default, 'number', 'budget needs a numeric "default"')
  assert.equal(typeof budget.files, 'object', 'budget needs a "files" map')

  const over = []
  for (const [file, n] of Object.entries(cjkCounts())) {
    const limit = Object.prototype.hasOwnProperty.call(budget.files, file) ? budget.files[file] : budget.default
    if (n > limit) over.push(`${file}: ${n} > ${limit}`)
  }
  assert.equal(over.length, 0,
    `CJK lines exceed budget. Migrate strings or raise the entry in scripts/i18n-budget.json:\n  ${over.join('\n  ')}`)
})

// ── 9. English bare-string lint (opt-in per file) ────────────────────────────
// Files that are fully migrated must not grow hard-coded UI English. Only
// literals are inspected: JSX text nodes, user-facing attributes, and
// sentence-like string literals. Expressions ({user.name}) are never flagged,
// so user content cannot trip this.
const LINTED_FILES = [
  'components/MarketRail.jsx',
  'components/ReviewComposer.jsx',
  'components/MeetupTimePicker.jsx',
  'components/Modal.jsx',
  'components/Stickers.jsx',
  'components/ModuleShell.jsx',
  'components/RepeatModal.jsx',
  'components/BirthdayPane.jsx',
  'components/ImageCropModal.jsx',
  // PR-C: whole pages.
  'pages/MarketWanted.jsx',
  'pages/MarketMeetups.jsx',
  // Community pages.
  'pages/Sublets.jsx',
  'pages/Fx.jsx',
  'pages/Tasks.jsx',
  'pages/Feedback.jsx',
  'pages/Friends.jsx',
  'pages/Groups.jsx',
  'pages/Places.jsx',
  'components/PlacesImport.jsx',
  // Home i18n: Home page and its widgets.
  'pages/Home.jsx',
  'components/PushPromptBanner.jsx',
  'components/WeatherCard.jsx',
  'components/PollCard.jsx',
  // Profile page (Market P2 cleanup).
  'pages/UserProfile.jsx',
  // EN/ZH sweep: every remaining page and component.
  'components/ExpenseDateGroups.jsx',
  'components/ExpenseForm.jsx',
  'components/ExpensePie.jsx',
  'components/LoadingOverlay.jsx',
  'components/BillMembersPanel.jsx',
  'components/PlaceFields.jsx',
  'components/PlanDialog.jsx',
  'components/PushToggle.jsx',
  'components/ReadingFeedback.jsx',
  'components/SettlementList.jsx',
  'components/TarotReading.jsx',
  'components/UpdatePrompt.jsx',
  'components/WeatherChart.jsx',
  'components/ZodiacPill.jsx',
  'components/GuidePublishDialog.jsx',
  'components/TravelTabs.jsx',
  'pages/TravelGuide.jsx',
  'pages/TravelGuides.jsx',
  'pages/AdminUsers.jsx',
  'pages/Bazi.jsx',
  'pages/BaziAsk.jsx',
  'pages/BaziCompat.jsx',
  'pages/BillSplit.jsx',
  'pages/Hormemo.jsx',
  'pages/Mbti.jsx',
  'pages/Pet.jsx',
  'pages/Poker.jsx',
  'pages/Profile.jsx',
  'pages/Register.jsx',
  'pages/SystemManagement.jsx',
  'pages/Tarot.jsx',
  'pages/TarotHistory.jsx',
  'pages/TravelJournal.jsx',
  'pages/TravelPlanner.jsx',
  'pages/TruthOrDare.jsx',
  'pages/UnderDevelopment.jsx',
  'pages/Undercover.jsx',
  'pages/fun/Gomoku.jsx',
  'pages/fun/OnlineGomoku.jsx',
  'pages/fun/CatPuzzle.jsx',
  'components/RankList.jsx',
  'components/catpuzzle/CatBoard.jsx',
  'components/catpuzzle/Puzzle.jsx',
  'components/gomoku/ComputerGame.jsx',
  'components/gomoku/Dialogs.jsx',
  'components/gomoku/GomokuBoard.jsx',
  'components/gomoku/Leaderboard.jsx',
  'components/gomoku/PlayerBar.jsx',
  'components/gomoku/Rank.jsx',
  'components/gomoku/Room.jsx',
]
const USER_FACING_ATTRS = ['aria-label', 'title', 'placeholder', 'alt', 'label']

export function findBareEnglish(src) {
  const hits = []
  const code = src
    .replace(/\/\*[\s\S]*?\*\//g, m => m.replace(/[^\n]/g, ' '))   // block comments → blanks, keep line numbers
    .replace(/(^|[^:'"`])\/\/[^\n]*/g, (m, p) => p + ' '.repeat(m.length - p.length))
  const lineOf = idx => code.slice(0, idx).split('\n').length

  // JSX text between tags on one line: `>Some text<`. The `>` must close a
  // tag (not an arrow `=>`), and braces mean an expression, not text.
  for (const m of code.matchAll(/(?<=[\w"'}\]/)])>([^<>{}\n]*?)</g)) {
    const text = m[1].trim()
    if (/[A-Za-z]{2,}/.test(text)) hits.push({ line: lineOf(m.index), text })
  }
  // User-facing attribute with a string literal value.
  const attrRe = new RegExp(`\\b(${USER_FACING_ATTRS.join('|')})=["']([^"']*[A-Za-z]{2,}[^"']*)["']`, 'g')
  for (const m of code.matchAll(attrRe)) hits.push({ line: lineOf(m.index), text: `${m[1]}="${m[2]}"` })
  // Sentence-like string literals: two or more words, or a word plus
  // sentence punctuation. Identifiers, class names and keys don't match.
  // Attribute values (`name="..."`) are covered by the rule above.
  for (const m of code.matchAll(/(?<![\w-]=)(['"`])((?:(?!\1)[^\\\n]|\\.)*)\1/g)) {
    const s = m[2]
    if (/^[A-Z][a-z]+(?:\s+[A-Za-z][a-z']*)+[.…?!]?$/.test(s) || /^[A-Z][a-z]+[.…?!]$/.test(s)) {
      hits.push({ line: lineOf(m.index), text: s })
    }
  }
  return hits
}

test('bare-English lint catches text nodes, attributes and sentences', () => {
  const fixture = [
    'const x = <p>Hello there</p>',
    'const y = <input placeholder="Type here" />',
    "const z = busy ? 'Sending…' : label",
    "const ok = <p>{t('common.cancel')}</p>",
    "const cls = 'btn btn-primary'",
    "if (e.key === 'Escape') return",
  ].join('\n')
  const hits = findBareEnglish(fixture).map(h => h.text)
  assert.deepEqual(hits, ['Hello there', 'placeholder="Type here"', 'Sending…'])
})

test('migrated PR-A/PR-C files contain no bare English UI strings', () => {
  const problems = []
  for (const rel of LINTED_FILES) {
    const src = readFileSync(resolve(SRC_DIR, rel), 'utf8')
    for (const h of findBareEnglish(src)) problems.push(`${rel}:${h.line}  ${h.text}`)
  }
  assert.equal(problems.length, 0, `Hard-coded English in migrated files:\n  ${problems.join('\n  ')}`)
})

// PR-B: browse surfaces. Export (PR-D) stays outside this migration.
test('Market browse/card/detail/seller surfaces contain no bare English UI copy', () => {
  const src = readFileSync(resolve(SRC_DIR, 'pages/Market.jsx'), 'utf8')
  const sections = [
    ['function PriceDisplay(', '// ── Delivery badge'],
    ['function ListingCard(', '// ── Buyer Picker Modal'],
    ['function OnboardingModal(', 'export default function Market()'],
    ['<h1 className="page-title', '{/* ── My Listings: what to show'],
    [') : displayList.length === 0 ? (', "{tab === 'create' && ("],
  ]
  const problems = []
  for (const [start, end] of sections) {
    const a = src.indexOf(start)
    const b = src.indexOf(end, a)
    assert.ok(a >= 0 && b > a, `Missing surface boundary: ${start}`)
    // Bilingual sold/paused stamps are explicitly whitelisted artwork.
    const surface = src.slice(a, b).replace(/(?:Sold|Paused)<span className="zh">[^<]+<\/span>/g, '')
    problems.push(...findBareEnglish(surface).map(h => `${start}: ${h.text}`))
    assert.ok(!surface.includes('toLocaleDateString('), 'Use the language formatter for dates')
  }
  assert.deepEqual(problems, [])
  assert.ok(!src.includes('const money ='), 'All money callers use the shared formatter')
})

// PR-C: publishing, editing, My Listings, bulk, reviews, confirm dialogs.
// The export modal sits between the buyer picker and Market() and has its
// own PR-D test below.
test('Market publish/edit/mine/bulk/review surfaces contain no bare English UI copy', () => {
  const src = readFileSync(resolve(SRC_DIR, 'pages/Market.jsx'), 'utf8').replace(/\r\n/g, '\n')   // CRLF checkouts
  const sections = [
    ['function EditModal(', '// ── Listing Card'],
    ['function BuyerPickerModal(', '// ── Export Modal'],
    ['// ── Images ──', '// ── Filters ──'],
    ['{editListing && (', '{showExport && ('],
    ['{soldPicker && (', '<h1 className="page-title'],
    ['{/* ── My Listings: what to show', ') : displayList.length === 0 ? ('],
    ["{tab === 'create' && (", '\n}\n'],
  ]
  const problems = []
  for (const [start, end] of sections) {
    const a = src.indexOf(start)
    const b = src.indexOf(end, a)
    assert.ok(a >= 0 && b > a, `Missing surface boundary: ${start}`)
    const surface = src.slice(a, b)
    problems.push(...findBareEnglish(surface).map(h => `${start}: ${h.text}`))
    assert.ok(!surface.includes('toLocaleDateString('), 'Use the language formatter for dates')
  }
  assert.deepEqual(problems, [])
})

// PR-D: the export panel. The card itself is drawn on the server
// (Backend/Service/export_card.py); the dialog only fetches and saves it.
test('Market export panel contains no bare English UI copy and fetches the server card', () => {
  const src = readFileSync(resolve(SRC_DIR, 'pages/Market.jsx'), 'utf8')
  const a = src.indexOf('// ── Export Modal')
  const b = src.indexOf('// ── Main Component', a)
  assert.ok(a >= 0 && b > a, 'Missing export surface boundary')
  const surface = src.slice(a, b)
  const problems = findBareEnglish(surface).map(h => h.text)
  assert.deepEqual(problems, [])
  assert.ok(!src.includes('toLocaleDateString('), 'Export dates go through fmt, not a fixed en-US locale')
  assert.ok(!src.includes('fmtDateLong') && !src.includes('fmtTimeHM'), 'Export stamp uses the language formatter')
  assert.ok(surface.includes("'/api/market/export-card.png'") && surface.includes("'/api/market/export-listings.pdf'"),
    'Both files come from the server')
  assert.ok(surface.includes('new URLSearchParams({ lang })'), 'In the dialog language')
  assert.ok(surface.includes("credentials: 'include'") && surface.includes('AbortController'), 'Fetched with the session cookie and cancellable')
  for (const token of ['html2canvas', 'document.fonts', 'exportSrc', 'useCORS']) {
    assert.ok(!surface.includes(token), `Export dialog still carries the browser rasteriser: ${token}`)
  }
  assert.equal(translate('en', 'market.export.willInclude', { count: 1, n: '1' }), '1 active listing will be on the card.')
  assert.equal(translate('en', 'market.export.willInclude', { count: 3, n: '3' }), '3 active listings will be on the card.')
  assert.ok(translate('zh', 'market.export.willInclude', { count: 3, n: '3' }).includes('3'))
  assert.equal(translate('en', 'market.export.willIncludePdf', { count: 1, n: '1' }), '1 active listing will be in the PDF.')
  assert.equal(translate('en', 'market.export.selectedSkipped', { count: 2, n: '2' }), '2 other selected listings are not active and are left out.')
  assert.ok(translate('zh', 'market.export.selectedIncludePdf', { count: 3, n: '3' }).includes('3'))
})

test('export delivery wording is the agreed phrasing in both languages', () => {
  assert.equal(translate('zh', 'market.export.pickup'), '可自提')
  assert.equal(translate('zh', 'market.export.deliveryFree'), '可免费配送')
  assert.equal(translate('zh', 'market.export.deliveryFee', { fee: '$3' }), '配送费 $3')
  assert.equal(translate('en', 'market.export.pickup'), 'Pickup')
  assert.equal(translate('en', 'market.export.deliveryFree'), 'Free delivery')
  assert.equal(translate('en', 'market.export.deliveryFee', { fee: '$3' }), 'Delivery $3')
})

// The PDF is built on the server (Backend/Service/export_pdf.py) and fetched
// like the image. Its copy is allowed; drawing a document in the browser
// (canvas capture, a client PDF library, the print dialog) stays forbidden.
test('export files come from the server: no client PDF/print code, no jspdf or html2canvas', () => {
  const flatEn = flatten(en)
  const oldKeys = Object.keys(flatEn).filter(k => k.startsWith('market.export.') && /print|eyebrow|regenerate|status\./i.test(k))
  assert.deepEqual(oldKeys, [])
  const src = readFileSync(resolve(SRC_DIR, 'pages/Market.jsx'), 'utf8')
  assert.ok(src.includes('/api/market/export-listings.pdf'), 'the PDF must come from the server route')
  assert.ok(src.includes('/api/market/export-card.png'), 'the image must come from the server route')
  for (const token of ['jspdf', 'PdfSheet', 'window.print', '@media print', 'pdf-print-portal', 'A4_MM', 'regenerate', 'html2canvas']) {
    assert.ok(!src.includes(token), `Market.jsx still carries ${token}`)
  }
  const pkg = JSON.parse(readFileSync(resolve(SRC_DIR, '../package.json'), 'utf8'))
  assert.ok(!pkg.dependencies?.jspdf && !pkg.devDependencies?.jspdf, 'jspdf is still a dependency')
  assert.ok(!pkg.dependencies?.html2canvas && !pkg.devDependencies?.html2canvas, 'html2canvas is still a dependency')
  const css = readFileSync(resolve(SRC_DIR, 'index.css'), 'utf8')
  assert.ok(!/\.pdf-(sheet|item|list)/.test(css), 'dead .pdf-* rules left in index.css')
})

// ── 10. Error codes: every code the Market backend emits has text in both
// languages, and every errors.* key is emitted by some backend file (no dead
// translations). Codes built from a field name at runtime are listed here.
const DYNAMIC_CODES = ['TITLE_REQUIRED', 'DESCRIPTION_REQUIRED', 'PRICE_INVALID',
                       'ORIGINAL_PRICE_INVALID', 'DELIVERY_FEE_INVALID',
                       // poll_db._clean_text builds `<field>_REQUIRED` / `<field>_TOO_LONG`.
                       'QUESTION_REQUIRED', 'QUESTION_TOO_LONG', 'OPTION_REQUIRED',
                       'OPTION_TOO_LONG', 'CUSTOM_REQUIRED', 'CUSTOM_TOO_LONG',
                       // announcement_db validates bilingual title/body fields.
                       'BODY_REQUIRED', 'BODY_TOO_LONG']
// Keys the backend emits outside the Market controller or the client makes
// itself; they are not expected in the Market scan.
const FOREIGN_CODES = [
  // Made by the page itself when the socket is down (useGomoku.js).
  'GOMOKU_OFFLINE', 'GENERIC', 'LOGIN_REQUIRED', 'INVALID_SESSION',
                       // Signup / admin Create user (auth_controller.py, Service/username.py);
                       // their en + zh text is asserted in lib/__tests__/username.test.js.
                       'USERNAME_REQUIRED', 'USERNAME_TOO_SHORT', 'USERNAME_TOO_LONG', 'USERNAME_INVALID_CHARS',
                       'USERNAME_TAKEN', 'INVITE_REQUIRED', 'INVITE_INVALID', 'SIGNUP_FIELDS_REQUIRED', 'TERMS_REQUIRED', 'AI_CONSENT_REQUIRED',
                       'CREDENTIALS_REQUIRED', 'INVALID_ROLE', 'REGISTRATION_FAILED',
                       // Extend an invite code (auth_controller.py); text asserted in lib/__tests__/inviteDates.test.js.
                       'INVITE_CODE_NOT_FOUND', 'INVITE_DATE_INVALID', 'INVITE_DATE_ORDER',
                       // Give a spare tarot card to a friend (tarot_controller.py) or name one (friends_controller.py).
                       'NOT_FRIENDS', 'SPARE_GONE',
                       // Invite friends onto a bill (bill_controller.py, INVITE_ERRORS).
                       'BILL_NOT_FOUND', 'NOT_ON_BILL', 'BILL_CLOSED',
                       // What a group invite card reads (groups_controller.py).
                       'GROUP_NOT_FOUND']

function backendErrorCodes() {
  const codes = new Set(DYNAMIC_CODES)
  for (const file of ['market_controller.py', 'market_db.py', 'feedback_controller.py', 'r2_manager.py', 'poll_controller.py', 'poll_db.py', 'memos_controller.py', 'places_controller.py', 'places_db.py',
                      'birthdays_controller.py', 'birthdays_db.py', 'farm_controller.py', 'farm_db.py',
                      'announcement_controller.py', 'announcement_db.py', 'travel_controller.py', 'travel_db.py', 'travel_guide_db.py', 'mbti_controller.py', 'market_task_controller.py',
                      '../Service/recurrence.py', '../Service/gomoku.py', 'gomoku_db.py', 'game_controller.py', 'game_invite_controller.py', 'cat_puzzle_controller.py']) {
    const src = readFileSync(resolve(BACKEND_DIR, file), 'utf8')
    for (const m of src.matchAll(/_err\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/_bad\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    // recurrence.normalize_repeat hands the code back as (code, None).
    for (const m of src.matchAll(/return\s+'([A-Z][A-Z_]+)',\s*None/g)) codes.add(m[1])
    for (const m of src.matchAll(/OfferError\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/AnnouncementError\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/PollError\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/BirthdayError\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/def __init__\(self, code='([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/super\(\)\.__init__\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/GomokuError\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/FarmError\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/GuideError\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/PlaceError\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/jsonify\([^\n]*\bcode\s*=\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/_FieldError\(\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/'code':\s*'([A-Z][A-Z_]+)'/g)) codes.add(m[1])
    for (const m of src.matchAll(/return\s+'([A-Z][A-Z_]+)',\s*f?["']/g)) codes.add(m[1])
    for (const m of src.matchAll(/getattr\(exc, 'code', '([A-Z][A-Z_]+)'\)/g)) codes.add(m[1])
    // Helpers that hand the code back as the last element of a tuple.
    for (const m of src.matchAll(/^\s*return\b[^\n]*,\s*'([A-Z][A-Z_]+)'\s*$/gm)) codes.add(m[1])
  }
  return codes
}

test('every Market backend error code has en and zh text', () => {
  const enFlat = flatten(en), zhFlat = flatten(zh)
  const missing = []
  for (const code of backendErrorCodes()) {
    if (!(`errors.${code}` in enFlat)) missing.push(`en: ${code}`)
    if (!(`errors.${code}` in zhFlat)) missing.push(`zh: ${code}`)
  }
  assert.deepEqual(missing, [])
})

test('every errors.* key is emitted by the backend (no dead translations)', () => {
  const emitted = backendErrorCodes()
  const dead = Object.keys(en.errors).filter(k => !emitted.has(k) && !FOREIGN_CODES.includes(k))
  assert.deepEqual(dead, [])
})

test('errText prefers a known code, then the server text, then the fallback key', () => {
  const tz = (key, vars) => translate('zh', key, vars)
  assert.equal(errText({ ok: false, code: 'LISTING_NOT_FOUND', error: 'Listing not found.' }, tz),
               translate('zh', 'errors.LISTING_NOT_FOUND'))
  assert.equal(errText({ code: 'TITLE_TOO_LONG', error: 'x', params: { max: 100 } }, tz), '标题最多 100 个字符。')
  assert.equal(errText({ code: 'NOT_A_CODE_WE_KNOW', error: 'Server said so.' }, tz), 'Server said so.')
  assert.equal(errText({ ok: false }, tz, 'market.mine.pauseFailed'), translate('zh', 'market.mine.pauseFailed'))
  assert.equal(errText({}, tz), translate('zh', 'errors.GENERIC'))
  assert.equal(errText({ error: 'plain' }), 'plain')
})

test('PR-C plural keys and the wanted chat opener resolve in both languages', () => {
  assert.equal(translate('en', 'market.bulk.paused', { count: 1, n: '1' }), 'Paused 1 listing')
  assert.equal(translate('en', 'market.bulk.deleted', { count: 3, n: '3' }), 'Deleted 3 listings')
  assert.equal(translate('en', 'market.bulk.deleteTitle', { count: 2, n: '2' }), 'Delete 2 listings?')
  assert.equal(translate('en', 'market.review.pendingTitle', { count: 1 }), 'Pending review')
  assert.equal(translate('en', 'market.review.pendingTitle', { count: 2 }), 'Pending reviews')
  assert.equal(translate('en', 'market.meetups.deleteTitle', { count: 1, n: '1' }), 'Delete 1 history meetup?')
  assert.ok(translate('zh', 'market.bulk.paused', { count: 3, n: '3' }).includes('3'))
  assert.ok(translate('zh', 'market.meetups.deleteTitle', { count: 2, n: '2' }).includes('2'))
  // The prefilled DM is written in the sender's language and quotes the
  // authored title untouched.
  const title = 'IKEA 椅子 chair'
  assert.ok(translate('en', 'market.wanted.chatOpener', { title }).includes(`"${title}"`))
  assert.ok(translate('zh', 'market.wanted.chatOpener', { title }).includes(`“${title}”`))
  assert.ok(!/[一-鿿]/.test(translate('en', 'market.wanted.chatOpener', { title: 'x' })))
})

// ── Community pages ──────────────────────────────────────────────────────────
test('Sublets: layout and furnishing codes resolve in both languages, user text stays verbatim', () => {
  for (const code of ['studio', '1b1b', '2b1b', '2b2b', '3b2b', '3b3b', '4b2b', 'other']) {
    assert.ok(translate('en', `sublets.layout.${code}`).length > 0)
    assert.ok(/\p{Script=Han}/u.test(translate('zh', `sublets.layout.${code}`)))
  }
  for (const code of ['yes', 'no', 'partial']) {
    assert.ok(translate('en', `sublets.furnished.${code}`).length > 0)
    assert.ok(/\p{Script=Han}/u.test(translate('zh', `sublets.furnished.${code}`)))
  }
  const name = 'Icon 公寓 3B'
  assert.equal(translate('en', 'sublets.card.open', { name }), `Open sublet: ${name}`)
  assert.ok(translate('zh', 'sublets.card.openTaken', { name }).includes(name))
  assert.equal(translate('en', 'sublets.form.errImages', { max: 3 }), 'Up to 3 photos.')
  assert.ok(translate('zh', 'sublets.form.errApartmentLong', { max: 80 }).includes('80'))
  const src = readFileSync(resolve(SRC_DIR, 'pages/Sublets.jsx'), 'utf8')
  assert.ok(!src.includes('fmtDateMed'), 'Sublet dates go through the language formatter')
  assert.ok(!/zh:\s*'/.test(src), 'No inline Chinese labels on layout/furnishing codes')
})

test('FX: direction and method codes resolve in both languages; dates go through fmt', () => {
  for (const code of ['usd_to_cny', 'cny_to_usd']) {
    assert.ok(translate('en', `fx.direction.${code}.label`).length > 0)
    assert.ok(/\p{Script=Han}/u.test(translate('zh', `fx.direction.${code}.label`)))
    assert.equal(translate('en', `fx.direction.${code}.short`), translate('zh', `fx.direction.${code}.short`))
  }
  for (const code of ['cash', 'transfer', 'either']) {
    assert.ok(translate('en', `fx.method.${code}`).length > 0)
    assert.ok(/\p{Script=Han}/u.test(translate('zh', `fx.method.${code}`)))
  }
  assert.equal(translate('en', 'fx.form.amount', { currency: 'CNY' }), 'Amount (CNY)')
  assert.ok(translate('zh', 'fx.form.errNote', { max: 200 }).includes('200'))
  const src = readFileSync(resolve(SRC_DIR, 'pages/Fx.jsx'), 'utf8')
  assert.ok(!src.includes("toLocaleString('zh-CN'"), 'FX timestamps use the language formatter')
  assert.ok(!src.includes('fmtWhen'), 'The fixed-locale time helper is gone')
})

test('Tasks: category and status codes resolve in both languages; dates go through fmt', () => {
  for (const slug of ['grocery', 'airport', 'delivery', 'pet', 'moving', 'tech_support', 'tutoring', 'other']) {
    assert.ok(translate('en', `tasks.category.${slug}`).length > 0)
    assert.ok(/\p{Script=Han}/u.test(translate('zh', `tasks.category.${slug}`)))
  }
  for (const kind of ['request', 'offer']) {
    assert.ok(translate('en', `tasks.kind.${kind}`).length > 0)
    assert.ok(/\p{Script=Han}/u.test(translate('zh', `tasks.kind.${kind}`)))
  }
  for (const code of ['open', 'in_progress', 'completed', 'cancelled', 'available', 'closed']) {
    assert.ok(translate('en', `tasks.status.${code}`).length > 0)
    assert.ok(/\p{Script=Han}/u.test(translate('zh', `tasks.status.${code}`)))
  }
  const title = 'Costco 代购'
  assert.equal(translate('en', 'tasks.card.editAria', { title }), `Edit task: ${title}`)
  assert.ok(translate('zh', 'tasks.card.deleteAria', { title }).includes(title))
  const src = readFileSync(resolve(SRC_DIR, 'pages/Tasks.jsx'), 'utf8')
  assert.ok(!src.includes('fmtDateMed'), 'Task dates go through the language formatter')
  assert.ok(!/label:\s*'/.test(src), 'No inline labels on category/status codes')
})

test('Message Board: colour keys resolve in both languages and reply counts pluralize', () => {
  for (const key of ['default', 'blue', 'green', 'clay', 'plum', 'rose', 'teal', 'amber']) {
    assert.ok(translate('en', `board.color.${key}`).length > 0)
    assert.ok(/\p{Script=Han}/u.test(translate('zh', `board.color.${key}`)))
  }
  assert.equal(translate('en', 'board.viewMore', { count: 1, n: 1 }), 'View 1 more reply')
  assert.equal(translate('en', 'board.viewMore', { count: 3, n: 3 }), 'View 3 more replies')
  assert.ok(translate('zh', 'board.viewMore', { count: 3, n: 3 }).includes('3'))
  const name = '小明 Ming'
  assert.equal(translate('en', 'board.replyPlaceholder', { name }), `Reply to ${name}…`)
  const src = readFileSync(resolve(SRC_DIR, 'pages/Feedback.jsx'), 'utf8')
  assert.ok(!src.includes("toLocaleDateString('en-US'"), 'Board timestamps use the language formatter')
  assert.match(src, /import\s*\{\s*parseTs\s*\}\s*from\s*['"]\.\.\/i18n\/fmt['"]/, 'Board uses the shared timestamp parser')
  assert.ok(!src.includes('function parseTs'), 'Board has no local timestamp parser')
})

test('Market counts pluralize from the raw number while displaying localized numbers', () => {
  for (const [key, noun] of [
    ['market.browse.results', 'result'],
    ['market.card.views', 'view'],
    ['market.card.reviews', 'review'],
    ['market.seller.activeListings', 'active listing'],
    ['market.funnel.impressions', 'impression'],
    ['market.funnel.clicks', 'click'],
    ['market.funnel.contacts', 'contact'],
  ]) {
    assert.equal(translate('en', key, { count: 1, n: '1' }), `1 ${noun}`)
    assert.equal(translate('en', key, { count: 1200, n: '1,200' }), `1,200 ${noun}s`)
    assert.ok(translate('zh', key, { count: 1200, n: '1,200' }).includes('1,200'))
  }
})
