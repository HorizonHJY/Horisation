#!/usr/bin/env node
// Bump release.json by one two-digit patch, write it back, and print the
// commit-message prefix the commit agent should use. The version scheme is
// locked to 1.0.XX (two-digit patch, zero-padded). Docs-only commits should
// skip this script and tag the commit [no-release] in the message footer.
//
// Usage:
//   node scripts/release.mjs                  # bump patch, keep summaries
//   node scripts/release.mjs --zh "..." \     # bump + rewrite summaries
//                             --en "..."
//   node scripts/release.mjs --dry-run        # print next version only
//
// After running, stage release.json and include the printed "Release: 1.0.XX"
// line in the commit message body.

import { readFileSync, writeFileSync, existsSync } from 'node:fs'
import { execSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { dirname, resolve } from 'node:path'

const HERE     = dirname(fileURLToPath(import.meta.url))
const ROOT     = resolve(HERE, '..')
const FILE     = resolve(ROOT, 'release.json')

function parseArgs(argv) {
  const out = { dryRun: false, zh: null, en: null }
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--dry-run') out.dryRun = true
    else if (a === '--zh') out.zh = argv[++i]
    else if (a === '--en') out.en = argv[++i]
    else if (a === '-h' || a === '--help') {
      console.log('Usage: node scripts/release.mjs [--zh TEXT] [--en TEXT] [--dry-run]')
      process.exit(0)
    } else {
      console.error(`Unknown argument: ${a}`); process.exit(2)
    }
  }
  return out
}

function readRelease() {
  if (!existsSync(FILE)) {
    throw new Error(`release.json missing at ${FILE}`)
  }
  return JSON.parse(readFileSync(FILE, 'utf-8'))
}

function bumpPatch(version) {
  const m = /^(\d+)\.(\d+)\.(\d{1,3})$/.exec(version || '')
  if (!m) throw new Error(`Cannot parse version "${version}". Expect MAJOR.MINOR.PATCH`)
  const [, maj, min, pat] = m
  const nextN = parseInt(pat, 10) + 1
  // Two-digit patch. Rolling past 99 must not create a three-digit segment;
  // 1.0.99 → 1.1.00 keeps the agreed 1.0.XX shape.
  if (nextN > 99) return `${maj}.${parseInt(min, 10) + 1}.00`
  return `${maj}.${min}.${nextN.toString().padStart(2, '0')}`
}

function headSha() {
  try {
    return execSync('git rev-parse --short HEAD', { cwd: ROOT }).toString().trim()
  } catch {
    return ''
  }
}

// The review gate: a release bump must be traceable to a review record that
// survives outside /tmp. The merge (HEAD) commit carries either
// `Reviewed-by: <reviewer> — <verdict>` or `Unreviewed: <author model>`.
function hasReviewTrailer() {
  try {
    const body = execSync('git log -1 --format=%B', { cwd: ROOT }).toString()
    return /^(Reviewed-by|Unreviewed):\s*\S/m.test(body)
  } catch {
    return false
  }
}

function nowUtc() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, 'Z')
}

const args    = parseArgs(process.argv)
const current = readRelease()
const next    = bumpPatch(current.version)

if (args.dryRun) {
  console.log(next)
  process.exit(0)
}

if (!hasReviewTrailer()) {
  console.error('release.json was NOT bumped: the HEAD commit message has no review trailer.')
  console.error('Add one line to the HEAD commit message, then rerun:')
  console.error('  Reviewed-by: <reviewer> — <verdict>')
  console.error('  Unreviewed: <author model>')
  process.exit(1)
}

const nextRow = {
  version: next,
  display: next,
  git_sha: headSha() || current.git_sha || '',
  released_at: nowUtc(),
  summary_zh: args.zh ?? current.summary_zh ?? '',
  summary_en: args.en ?? current.summary_en ?? '',
}

writeFileSync(FILE, JSON.stringify(nextRow, null, 2) + '\n', 'utf-8')

console.log(`release.json: ${current.version} → ${next}`)
console.log('')
console.log('Add this to the commit message body:')
console.log(`Release: ${next}`)
if (nextRow.summary_en) console.log(`EN: ${nextRow.summary_en}`)
if (nextRow.summary_zh) console.log(`ZH: ${nextRow.summary_zh}`)
