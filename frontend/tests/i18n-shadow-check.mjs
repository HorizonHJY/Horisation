#!/usr/bin/env node
// i18n shadow lint (node, no deps). The repo has no ESLint, so this is the
// `no-shadow` rule for the one module where shadowing has already shipped a
// blank page: a component that imports a helper from ../i18n (pick, errText,
// useI18n, …) and then declares a local of the same name calls the wrong
// function from that line on. Tarot.jsx did exactly that with `pick`
// (2026-12-12): the card-taking callback shadowed the label helper.
//
//   node tests/i18n-shadow-check.mjs            # self-test on fixtures, then scan src/
//   node tests/i18n-shadow-check.mjs <dir>...   # scan these directories instead
//
// Exit 1 on any shadow (or if the fixture self-test does not catch the Bad
// fixture), 0 when clean. Detects: import { a, b as c } from '…/i18n' or any
// file under it ('…/i18n/dict.js', '…/i18n/index.jsx') against const/let/var/
// function/class declarations and destructuring patterns of the same name.
// Function parameters are out of scope (a different, narrower bug class).
import { readdirSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const SRC = path.resolve(HERE, '../src')
const FIXTURES = path.join(HERE, 'fixtures/i18n-shadow')

// Any relative import that enters the i18n directory: `../i18n`, `./i18n`,
// `../../i18n/index.jsx`, `../i18n/dict.js` (where api.js and five
// components take `translate` from), `../i18n/fmt.js`, …
const I18N_PATH = /^\.{1,2}\/(?:.*\/)?i18n(?:\/.*)?$/

export function* sources(dir) {
  for (const name of readdirSync(dir)) {
    if (name === '__tests__' || name === 'node_modules' || name === 'i18n') continue
    const p = path.join(dir, name)
    if (statSync(p).isDirectory()) yield* sources(p)
    else if (/\.(jsx?|tsx?)$/.test(name)) yield p
  }
}

/* Blank out comments and string/template contents so a `const pick` inside a
   comment or a JSX text node is not a hit. Positions are preserved for line
   numbers. */
export function stripNoise(code) {
  let out = ''
  let i = 0
  const n = code.length
  while (i < n) {
    const c = code[i], d = code[i + 1]
    if (c === '/' && d === '/') { while (i < n && code[i] !== '\n') { out += ' '; i++ } continue }
    if (c === '/' && d === '*') {
      i += 2; out += '  '
      while (i < n && !(code[i] === '*' && code[i + 1] === '/')) { out += code[i] === '\n' ? '\n' : ' '; i++ }
      i += 2; out += '  '; continue
    }
    if (c === '"' || c === "'" || c === '`') {
      const q = c; out += q; i++
      while (i < n && code[i] !== q) {
        if (code[i] === '\\') { out += ' '; i++ }
        if (q === '`' && code[i] === '$' && code[i + 1] === '{') {
          // A template expression is code: keep it, but strip the strings
          // and comments nested inside it the same way.
          let depth = 0
          let expr = ''
          while (i < n) { expr += code[i]; if (code[i] === '{') depth++; if (code[i] === '}') { depth--; if (depth === 0) { i++; break } } i++ }
          out += '${' + stripNoise(expr.slice(2, -1)) + '}'
          continue
        }
        out += code[i] === '\n' ? '\n' : ' '; i++
      }
      out += q; i++; continue
    }
    out += c; i++
  }
  return out
}

export function i18nImports(code) {
  const names = new Map() // local name → source path
  const re = /import\s*(?:[\w$]+\s*,\s*)?\{([^}]*)\}\s*from\s*['"]([^'"]+)['"]/g
  let m
  while ((m = re.exec(code))) {
    if (!I18N_PATH.test(m[2])) continue
    for (const part of m[1].split(',')) {
      const seg = part.trim()
      if (!seg) continue
      const as = /^(?:type\s+)?([\w$]+)(?:\s+as\s+([\w$]+))?$/.exec(seg)
      if (as) names.set(as[2] || as[1], m[2])
    }
  }
  return names
}

export function localDeclarations(code) {
  const found = [] // { name, line }
  const lineOf = (idx) => code.slice(0, idx).split('\n').length
  let m
  const simple = /\b(?:const|let|var|function|class)\s+([\w$]+)/g
  while ((m = simple.exec(code))) found.push({ name: m[1], line: lineOf(m.index) })
  // const { a, b: c } = … / const [a, b] = …
  const destructure = /\b(?:const|let|var)\s*([{[])([^=;]*?)[}\]]\s*=/g
  while ((m = destructure.exec(code))) {
    const body = m[2]
    for (const part of body.split(',')) {
      const seg = part.trim().replace(/^\.\.\./, '')
      if (!seg) continue
      const renamed = /:\s*([\w$]+)\s*(?:=|$)/.exec(seg)
      const plain = /^([\w$]+)\s*(?:=|$)/.exec(seg)
      const name = renamed ? renamed[1] : plain ? plain[1] : null
      if (name) found.push({ name, line: lineOf(m.index) })
    }
  }
  return found
}

export function shadowsIn(file) {
  const raw = readFileSync(file, 'utf8')
  // Imports are read from the raw text (the module path is a string, which
  // stripNoise blanks); declarations from the stripped text.
  const imports = i18nImports(raw)
  if (!imports.size) return []
  return localDeclarations(stripNoise(raw))
    .filter(d => imports.has(d.name))
    .map(d => ({ file, line: d.line, name: d.name, from: imports.get(d.name) }))
}

export function scan(dirs) {
  const out = []
  for (const dir of dirs) for (const f of sources(dir)) out.push(...shadowsIn(f))
  return out
}

function report(hits, root) {
  for (const h of hits) console.log(`  ${path.relative(root, h.file)}:${h.line}  local '${h.name}' shadows import from ${h.from}`)
}

function selfTest() {
  const bad = shadowsIn(path.join(FIXTURES, 'Bad.jsx'))
  const good = shadowsIn(path.join(FIXTURES, 'Good.jsx'))
  // Bad.jsx must trip on the plain `pick` shadow, on the renamed import
  // (`errText as errorText`) shadowed through destructuring, and on
  // `translate` imported from ../i18n/dict.js; Good.jsx is clean.
  const names = new Set(bad.map(h => h.name))
  const ok = names.has('pick') && names.has('errorText') && names.has('translate') && good.length === 0
  console.log(`self-test: Bad.jsx → ${bad.map(h => h.name).join(', ') || 'nothing'}; Good.jsx → ${good.length ? good.map(h => h.name).join(', ') : 'clean'}  ${ok ? 'OK' : 'FAILED'}`)
  if (!ok) report([...bad, ...good], HERE)
  return ok
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
if (isMain) {
  const dirs = process.argv.slice(2)
  const roots = dirs.length ? dirs.map(d => path.resolve(d)) : [SRC]
  const selfOk = selfTest()
  const hits = scan(roots)
  if (hits.length) {
    console.log(`i18n shadow check: ${hits.length} shadow(s) in ${roots.map(r => path.relative(process.cwd(), r) || '.').join(', ')}`)
    report(hits, path.resolve(HERE, '..'))
  } else {
    console.log(`i18n shadow check: clean (${roots.map(r => path.relative(process.cwd(), r) || '.').join(', ')})`)
  }
  process.exit(selfOk && !hits.length ? 0 : 1)
}
