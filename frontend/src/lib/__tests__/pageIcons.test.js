import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

// A page title is words only. Icons belong to the sidebar and the bottom bar.
const SRC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const read = f => readFileSync(path.join(SRC, f), 'utf8')
const pages = ['pages', 'pages/fun'].flatMap(dir =>
  readdirSync(path.join(SRC, dir)).filter(f => f.endsWith('.jsx')).map(f => [`${dir}/${f}`, read(`${dir}/${f}`)]))

test('no page head is given an icon', () => {
  let heads = 0
  for (const [file, text] of pages) {
    for (const m of text.matchAll(/<Page(?:Head|Shell)\b[^>]*/g)) {
      heads++
      assert.doesNotMatch(m[0], /\bicon=/, `${file}: ${m[0].split('\n')[0]}`)
    }
  }
  assert.ok(heads >= 17, `only ${heads} page heads found`)
  assert.doesNotMatch(read('components/PageShell.jsx'), /\bicon\b[:=,]/i)
})

test('a page that draws its own title opens it with the words', () => {
  let titles = 0
  for (const [file, text] of pages) {
    for (const m of text.matchAll(/<h1\b[^>]*className="(?:page-title|tarot__title|bazi__title)"[^>]*>(.{0,60})/g)) {
      titles++
      assert.doesNotMatch(m[1], /^\s*<(?:[A-Z]|i\b|svg\b)/, `${file}: ${m[1]}`)
    }
  }
  assert.ok(titles >= 8, `only ${titles} titles found`)
})

test('a Fun group card has its picture and the arrow, no icon before the name', () => {
  assert.match(read('pages/FunGroup.jsx'), /className="fun-card__name">\s*<span>\{t\(label\)\}<\/span>\s*<ChevronRight/)
})
