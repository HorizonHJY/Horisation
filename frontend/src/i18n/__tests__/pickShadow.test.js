// i18n exports a helper called `pick` (pick a field in the reader's language).
// A component that imports it and also declares its own `pick` shadows it, and
// every `pick(obj, lang)` below that declaration calls the wrong function.
// That is how the tarot page went blank on Start (2026-12-12): the label line
// `pick(nextPosition, lang)` ran the card-taking callback instead.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

const SRC = fileURLToPath(new URL('../..', import.meta.url))

function* sources(dir) {
  for (const name of readdirSync(dir)) {
    if (name === '__tests__' || name === 'node_modules') continue
    const p = join(dir, name)
    if (statSync(p).isDirectory()) yield* sources(p)
    else if (/\.(jsx?|tsx?)$/.test(name)) yield p
  }
}

const IMPORTS_PICK = /import\s*\{[^}]*\bpick\b[^}]*\}\s*from\s*['"][./]*(?:\.\.\/)*i18n['"]/
const LOCAL_PICK = /\b(?:const|let|var|function)\s+pick\b/

test('no file shadows the i18n pick helper', () => {
  const bad = []
  for (const file of sources(SRC)) {
    const text = readFileSync(file, 'utf8')
    if (IMPORTS_PICK.test(text) && LOCAL_PICK.test(text)) bad.push(relative(SRC, file))
  }
  assert.deepEqual(bad, [])
})
