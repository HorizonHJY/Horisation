#!/usr/bin/env node
// Release-bump gate, run by .github/workflows/deploy.yml before anything is
// built or uploaded. release.json is the site's one version number: the
// build stamps it into the bundle and the deploy records it in app_releases.
// A deploy that ships code without a new number leaves Settings and the
// version history describing a site that no longer exists, which is what
// happened to four merges in a row before this check (1.0.76, 2026-12-23).
//
// Rule: take the newest commit that raised release.json's "version". Every
// commit after it that touches a file the deploy workflow would deploy must
// carry [no-release], or the check fails. The tag counts only on a line of
// its own, so a message that merely talks about it is not exempt. On a merge
// commit the tag also covers the commits that merge brought in, and nothing
// else: an earlier unreleased commit stays blocked whatever lands on top.
//
// Needs full history: actions/checkout with fetch-depth: 0. A shallow clone
// is refused rather than read as "just bumped".
//
// Usage:
//   node scripts/check-release-bump.mjs            # check the repo this file is in
//   node scripts/check-release-bump.mjs --repo DIR # check another checkout (tests)

import { execFileSync } from 'node:child_process'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { dirname, resolve } from 'node:path'

export const RELEASE_FILE = 'release.json'
export const SKIP_TAG = '[no-release]'

// Mirror of `paths-ignore` in .github/workflows/deploy.yml. A push made only
// of these never starts the workflow; inside a mixed push they still deploy
// nothing. The test suite reads deploy.yml and fails if the two lists differ.
export const DEPLOY_PATHS_IGNORE = ['**.md', 'Doc/**', '.impeccable/**', '.github/**', 'LICENSE', 'ios-app/**']

/** True when a change to `path` is something a deploy would ship. */
export function isDeployable(path) {
  const p = path.replace(/\\/g, '/')
  for (const pattern of DEPLOY_PATHS_IGNORE) {
    if (pattern.startsWith('**')) {
      if (p.endsWith(pattern.slice(2))) return false
    } else if (pattern.endsWith('/**')) {
      if (p.startsWith(pattern.slice(0, -2))) return false
    } else if (p === pattern) {
      return false
    }
  }
  return true
}

/** The tag counts on a line of its own; a sentence that mentions it does not. */
export function isTagged(message) {
  return /^[ \t]*\[no-release\][ \t]*\r?$/m.test(message || '')
}

/** 1 / 0 / -1 for dotted numeric versions; unparseable input compares as lower. */
export function compareVersions(a, b) {
  const parts = v => (typeof v === 'string' && /^\d+(\.\d+)*$/.test(v)) ? v.split('.').map(Number) : null
  const x = parts(a), y = parts(b)
  if (!x || !y) return x ? 1 : (y ? -1 : 0)
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    const d = (x[i] ?? 0) - (y[i] ?? 0)
    if (d) return d > 0 ? 1 : -1
  }
  return 0
}

function git(repo, args) {
  return execFileSync('git', args, { cwd: repo, encoding: 'utf-8', stdio: ['ignore', 'pipe', 'pipe'] })
}

function versionAt(repo, rev) {
  try {
    return JSON.parse(git(repo, ['show', `${rev}:${RELEASE_FILE}`])).version ?? null
  } catch {
    return null   // file absent at that commit, or not JSON
  }
}

/** Newest commit in which release.json's version is higher than its first
 *  parent's. A reworded summary or a revert to an older number is not a bump. */
export function lastBumpCommit(repo) {
  const shas = git(repo, ['log', '--format=%H', '--', RELEASE_FILE]).split('\n').filter(Boolean)
  for (const sha of shas) {
    const mine = versionAt(repo, sha)
    if (mine && compareVersions(mine, versionAt(repo, `${sha}^`)) > 0) return sha
  }
  return null
}

const lines = text => text.split('\n').filter(Boolean)
const messageOf = (repo, sha) => git(repo, ['log', '-1', '--format=%B', sha])

/** Files a commit changed. For a merge: only what differs from every parent,
 *  since the merged commits are judged on their own. That is a conflict
 *  resolution or a hand edit, and also any file both sides changed even when
 *  git merged it cleanly, which errs on the side of asking for a bump. -z keeps non-ASCII paths unquoted. */
function filesOf(repo, sha, isMerge) {
  const args = ['diff-tree', '--no-commit-id', '--name-only', '-r', '-z']
  return git(repo, [...args, ...(isMerge ? ['-c'] : []), sha]).split('\0').filter(Boolean)
}

/**
 * Inspect `repo` at HEAD.
 * @returns {{ok: boolean, reason: string, version: string|null, base: string|null,
 *            offenders: {sha: string, subject: string, files: string[]}[]}}
 */
export function checkReleaseBump(repo) {
  const version = versionAt(repo, 'HEAD')
  const base = lastBumpCommit(repo)
  if (!version || !base) {
    return { ok: false, reason: 'no-release-file', version, base, offenders: [] }
  }

  if (git(repo, ['rev-parse', '--is-shallow-repository']).trim() === 'true') {
    throw new Error('this is a shallow clone')
  }

  const merges = new Set(lines(git(repo, ['rev-list', '--merges', `${base}..HEAD`])))
  const commits = lines(git(repo, ['rev-list', `${base}..HEAD`]))
  // A tagged merge speaks for the commits it brought in, and only those.
  // Only merges on HEAD's own line count: a tagged "merge main into my
  // branch" inside a topic must not speak for main's unreleased work.
  const covered = new Set()
  for (const sha of lines(git(repo, ['rev-list', '--first-parent', '--merges', `${base}..HEAD`]))) {
    if (!isTagged(messageOf(repo, sha))) continue
    for (const c of lines(git(repo, ['rev-list', `${sha}^1..${sha}`]))) covered.add(c)
  }

  const offenders = []
  for (const sha of commits) {
    if (covered.has(sha)) continue
    const message = messageOf(repo, sha)
    if (isTagged(message)) continue
    const files = filesOf(repo, sha, merges.has(sha)).filter(isDeployable)
    if (files.length) offenders.push({ sha: sha.slice(0, 7), full: sha, subject: message.split('\n')[0], files })
  }
  return {
    ok: offenders.length === 0,
    reason: offenders.length ? 'unreleased-changes' : (commits.length ? 'nothing-deployable' : 'bumped'),
    version, base, offenders,
  }
}

/** The text printed for a result; separate from main() so tests can read it. */
export function report(result) {
  const lines = []
  if (result.ok) {
    const why = {
      'bumped': `release.json is at ${result.version} and nothing was committed after that bump.`,
      'nothing-deployable': `release.json is at ${result.version}; commits since that bump change no deployed file, or are tagged ${SKIP_TAG}.`,
    }[result.reason]
    lines.push(`Release bump check passed: ${why}`)
    return lines.join('\n')
  }
  if (result.reason === 'no-release-file') {
    lines.push('Release bump check failed: release.json is missing, unreadable, or has no "version".')
    return lines.join('\n')
  }
  lines.push(`Release bump check failed: release.json is still at ${result.version} (last bumped in ${result.base.slice(0, 7)}),`)
  lines.push('but these commits change files that would be deployed:')
  lines.push('')
  for (const o of result.offenders) {
    lines.push(`  ${o.sha}  ${o.subject}`)
    for (const f of o.files.slice(0, 5)) lines.push(`             ${f}`)
    if (o.files.length > 5) lines.push(`             … and ${o.files.length - 5} more`)
  }
  lines.push('')
  lines.push('Nothing was deployed. On main, after the reviewed merge, run:')
  lines.push('')
  lines.push('  node scripts/release.mjs --zh "一句话说明" --en "one-line summary"')
  lines.push('')
  lines.push('then commit release.json (message body: the "Release: 1.0.XX" line the script prints) and push.')
  lines.push(`A commit that really ships nothing users can see may carry ${SKIP_TAG} on a line of its own instead.`)
  return lines.join('\n')
}

function main() {
  const i = process.argv.indexOf('--repo')
  const repo = i > -1 ? resolve(process.argv[i + 1]) : resolve(dirname(fileURLToPath(import.meta.url)), '..')
  let result
  try {
    result = checkReleaseBump(repo)
  } catch (e) {
    console.error(`Release bump check could not run: ${e.message}`)
    console.error('It needs a git checkout with full history (actions/checkout with fetch-depth: 0).')
    process.exit(2)
  }
  const text = report(result)
  if (result.ok) console.log(text)
  else console.error(text)
  process.exit(result.ok ? 0 : 1)
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main()
