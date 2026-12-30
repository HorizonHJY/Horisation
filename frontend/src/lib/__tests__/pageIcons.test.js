import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { NAV_ITEMS, SETTINGS_ITEM, TITLED_ROUTES, pageIcon } from '../../nav.js'

const SRC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const pages = ['pages', 'pages/fun'].flatMap(dir =>
  readdirSync(path.join(SRC, dir)).filter(f => f.endsWith('.jsx')).map(f => [`${dir}/${f}`, readFileSync(path.join(SRC, dir, f), 'utf8')]))

test('every titled route has an icon, and it is the sidebar one', () => {
  for (const route of TITLED_ROUTES) assert.ok(pageIcon(route), `${route} has no icon`)
  for (const item of [...NAV_ITEMS, SETTINGS_ITEM]) assert.equal(pageIcon(item.to), item.icon, item.to)
  assert.equal(pageIcon('/no-such-page'), null)
})

// FunGroup's title has none: the covers are the pictures there.
test('every PageHead and titled PageShell passes an icon from pageIcon()', () => {
  let heads = 0
  for (const [file, text] of pages) {
    if (file === 'pages/FunGroup.jsx') continue
    for (const m of text.matchAll(/<PageHead\b[^>]*?(?:\/>|>)|<PageShell\s+title=[^>]*>/gs)) {
      // A multi-line head: look at the tag's own props, up to its first `actions` / `after` / close.
      const tag = text.slice(m.index, m.index + 400).split(/\n\s*(?:actions|after|sub)=|\/>/)[0]
      heads++
      assert.match(tag, /icon=\{pageIcon\('\/[a-z/-]+'\)\}/, `${file}: ${tag.split('\n')[0].trim()}`)
    }
  }
  assert.ok(heads >= 17, `only ${heads} page heads found`)
})

test('page titles use one icon set: no Font Awesome class and no hand-made icon in a title', () => {
  for (const [file, text] of pages) {
    assert.doesNotMatch(text, /icon="fa[srb]? /, `${file}: Font Awesome icon passed to a page head`)
    assert.doesNotMatch(text, /className="[^"]*page-head__icon/, `${file}: a title icon written by hand; use <PageIcon>`)
    for (const m of text.matchAll(/<h1 className="(?:page-title|tarot__title|bazi__title)"[^>]*>(.{0,60})/g)) {
      assert.match(m[1], /^<PageIcon icon=\{pageIcon\('/, `${file}: <h1> without <PageIcon>`)
    }
  }
})
