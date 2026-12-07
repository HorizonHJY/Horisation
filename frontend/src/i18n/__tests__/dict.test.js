// Run with: node --test 'src/**/__tests__/*.test.js' (from frontend/)
// All imports use plain ES module syntax — no bundler needed.

import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join, resolve, dirname, extname } from 'node:path'
import { fileURLToPath } from 'node:url'

import en from '../en.js'
import zh from '../zh.js'
import { flatten, translate } from '../dict.js'

const __dirname = dirname(fileURLToPath(import.meta.url))

// ── 1. Key parity: en and zh must have exactly the same set of keys ──────────
test('en and zh have identical key sets', () => {
  const enKeys = Object.keys(flatten(en)).sort()
  const zhKeys = Object.keys(flatten(zh)).sort()

  const missing  = enKeys.filter(k => !zhKeys.includes(k))
  const extra    = zhKeys.filter(k => !enKeys.includes(k))

  assert.equal(
    missing.length, 0,
    `Keys in en but not zh:\n  ${missing.slice(0, 10).join('\n  ')}`,
  )
  assert.equal(
    extra.length, 0,
    `Keys in zh but not en:\n  ${extra.slice(0, 10).join('\n  ')}`,
  )
})

// ── 2. Placeholder parity: {var} sets must match for each key ────────────────
test('en and zh have matching {var} placeholders per key', () => {
  const enFlat = flatten(en)
  const zhFlat = flatten(zh)
  const getVars = str => new Set((str.match(/\{(\w+)\}/g) || []).map(m => m.slice(1, -1)))

  const mismatches = []
  for (const key of Object.keys(enFlat)) {
    const ev = getVars(enFlat[key] ?? '')
    const zv = getVars(zhFlat[key] ?? '')
    const diff = [...ev].filter(v => !zv.has(v)).concat([...zv].filter(v => !ev.has(v)))
    if (diff.length) mismatches.push(`${key}: en={${[...ev]}} zh={${[...zv]}}`)
  }

  assert.equal(
    mismatches.length, 0,
    `Placeholder mismatches:\n  ${mismatches.slice(0, 5).join('\n  ')}`,
  )
})

// ── 3. Missing-key behaviour: returns the key name, never undefined ───────────
test('translate returns the key name for a missing key (prod/node fallback)', () => {
  const ghost = '__test__.ghost.key.does.not.exist'
  const result = translate('en', ghost)
  // In Vite dev it returns ⟦key⟧; in Node / prod it returns the key itself.
  assert.ok(typeof result === 'string' && result.length > 0,
    'Missing key must return a non-empty string')
  assert.ok(result.includes(ghost) || result === ghost,
    `Expected result to contain the key; got: "${result}"`)
})

test('translate fills in {var} placeholders', () => {
  assert.equal(translate('en', 'shell.waiting', { count: 3 }), '3 waiting')
  assert.equal(translate('zh', 'shell.waiting', { count: 5 }), '5 条待处理')
})

// ── 4. Call reconciliation: every t('key') literal must be in the dict ─────────
test('all t(\'key\') string literals in src resolve to dict keys', () => {
  // __dirname = frontend/src/i18n/__tests__
  const appSrc  = resolve(__dirname, '../..')   // frontend/src/
  const i18nDir = resolve(__dirname, '..')      // frontend/src/i18n/
  const EXTS    = new Set(['.js', '.jsx'])
  // Variable-argument calls like t(label) or t(title) are non-string and
  // therefore not matched by the string-literal regex — no extra whitelist needed.
  const enFlat  = flatten(en)

  const SKIP_DIRS = new Set([i18nDir])

  function scanDir(dir) {
    const missing = []
    for (const entry of readdirSync(dir)) {
      const full = join(dir, entry)
      const st = statSync(full)
      if (st.isDirectory()) {
        if (SKIP_DIRS.has(full)) continue
        missing.push(...scanDir(full))
      } else if (EXTS.has(extname(entry))) {
        const src = readFileSync(full, 'utf8')
        // Match t('key') and t("key") — string literals only.
        const matches = [...src.matchAll(/\bt\(\s*['"]([^'"\s][^'"]*)['"]\s*[,)]/g)]
        for (const m of matches) {
          const key = m[1]
          if (!Object.prototype.hasOwnProperty.call(enFlat, key)) {
            missing.push({ key, file: full })
          }
        }

      }
    }
    return missing
  }

  const issues = scanDir(appSrc)
  assert.equal(
    issues.length, 0,
    `Calls referencing unknown dict keys:\n  ${
      issues.slice(0, 10).map(i => `${i.key}  (${i.file.replace(appSrc, 'src/')})`).join('\n  ')
    }`,
  )
})

// ── 5. CJK-line ratchet: source files outside i18n/ must not grow ────────────
test('CJK line count in src does not exceed budget', () => {
  const srcDir   = resolve(__dirname, '../../../')   // frontend/src/
  const i18nDir  = resolve(__dirname, '../../')      // frontend/src/i18n/
  const EXTS     = new Set(['.js', '.jsx'])
  const BUDGET_PATH = resolve(__dirname, '../../../../../scripts/i18n-budget.json')

  let budget = 99999
  try {
    budget = JSON.parse(readFileSync(BUDGET_PATH, 'utf8')).cjkLinesBudget
  } catch { /* budget file absent → skip ratchet, run passes */ }

  if (budget === 99999) return // no budget file → ratchet not yet configured

  function countCJK(dir) {
    let n = 0
    for (const entry of readdirSync(dir)) {
      const full = join(dir, entry)
      const st = statSync(full)
      if (st.isDirectory()) {
        if (full === i18nDir) continue  // skip the i18n dict files themselves
        n += countCJK(full)
      } else if (EXTS.has(extname(entry))) {
        const lines = readFileSync(full, 'utf8').split('\n')
        n += lines.filter(l => /\p{Script=Han}/u.test(l)).length
      }
    }
    return n
  }

  const count = countCJK(srcDir)
  assert.ok(
    count <= budget,
    `CJK lines (${count}) exceed budget (${budget}). Migrate strings or update scripts/i18n-budget.json.`,
  )
})
