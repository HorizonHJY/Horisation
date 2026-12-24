#!/usr/bin/env node
// Release-bump gate, run by .github/workflows/deploy.yml before anything is
// built or uploaded. release.json is the site's one version number: the
// build stamps it into the bundle and the deploy records it in app_releases.
// A deploy that ships code without a new number leaves Settings and the
// version history describing a site that no longer exists, which is what
// happened to four merges in a row before this check (1.0.76, 2026-12-23).
//
// Rule: take the newest commit that changed release.json's "version". Every
// non-merge commit after it that touches a file the deploy workflow would
// deploy must carry [no-release] in its message, or the check fails. A HEAD
// commit (the merge commit, usually) carrying [no-release] lets the whole
// push through.
//
// Needs full history: actions/checkout with fetch-depth: 0.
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
export const DEPLOY_PATHS_IGNORE = ['**.md', 'Doc/**', '.impeccable/**', '.github/**', 'LICENSE']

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

/** Newest commit in which release.json's version differs from its parent's. */
export function lastBumpCommit(repo) {
  const shas = git(repo, ['log', '--format=%H', '--', RELEASE_FILE]).split('\n').filter(Boolean)
  for (const sha of shas) {
    if (versionAt(repo, sha) !== versionAt(repo, `${sha}^`)) return sha
  }
  return null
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

  const headMessage = git(repo, ['log', '-1', '--format=%B', 'HEAD'])
  if (headMessage.includes(SKIP_TAG)) {
    return { ok: true, reason: 'head-tagged', version, base, offenders: [] }
  }

  const offenders = []
  const commits = git(repo, ['rev-list', '--no-merges', `${base}..HEAD`]).split('\n').filter(Boolean)
  for (const sha of commits) {
    const message = git(repo, ['log', '-1', '--format=%B', sha])
    if (message.includes(SKIP_TAG)) continue
    const files = git(repo, ['diff-tree', '--no-commit-id', '--name-only', '-r', sha])
      .split('\n').filter(Boolean).filter(isDeployable)
    if (files.length) offenders.push({ sha: sha.slice(0, 7), subject: message.split('\n')[0], files })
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
      'head-tagged': `HEAD carries ${SKIP_TAG}; release.json stays at ${result.version}.`,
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
  lines.push(`A commit that really ships nothing users can see may carry ${SKIP_TAG} in its message instead.`)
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
    console.error('It needs full git history (actions/checkout with fetch-depth: 0).')
    process.exit(2)
  }
  const text = report(result)
  if (result.ok) console.log(text)
  else console.error(text)
  process.exit(result.ok ? 0 : 1)
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main()
