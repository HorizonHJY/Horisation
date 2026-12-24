#!/usr/bin/env node
// The automatic release, run by .github/workflows/deploy.yml on every push
// to main, before the build. A merged PR does not carry a version number:
// this step gives main the next one and writes the PR's own description of
// what changed into release.json. The workflow then tests and builds that
// tree, pushes the release commit to main, and deploys exactly that commit.
//
// What it does at the tip of main:
//   1. Asks the release gate (check-release-bump.mjs) whether anything
//      deployable was committed since the last bump. Nothing → no release;
//      the run deploys main as it is.
//   2. Otherwise walks main's own line of commits since the last bump. Every
//      one that brings in deployable code (a merged PR, or a direct push)
//      must have a review record: a line `Reviewed-by: <reviewer> — <verdict>`
//      or `Unreviewed: <author model>`, in the PR description or, failing
//      that, in the commit message. One missing → exit 1, and every commit
//      that lacks one is named. No review record, no release, no deploy.
//   3. The newest of them must be a merged PR whose description has a
//      「用户可见更新」 section with one line 中文： and one line English:.
//      That is the release note. Older unreleased PRs add theirs when they
//      have one.
//   4. Bumps release.json one patch (scripts/release.mjs helpers) and, with
//      --commit, commits it locally as github-actions[bot]. It does not push:
//      the workflow pushes after the tests and the build have passed, so a
//      broken build cannot leave a version in the history that never ran.
//
// A push made with the workflow's own token starts no new run, so the
// release and the deploy have to happen in one run.
//
// Usage:
//   node scripts/auto-release.mjs --commit         # CI: sync to origin/main, bump, commit locally
//   node scripts/auto-release.mjs --dry-run        # say what would happen, change nothing
//   node scripts/auto-release.mjs --prs file.json  # PR data from a file instead of the GitHub API
//                                                  #   {"<merge sha>": {"number": 1, "title": "", "body": ""}}
//   --repo DIR                                     # another checkout (tests)
// Env for the API: GITHUB_REPOSITORY (owner/name), GITHUB_TOKEN.

import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { dirname, join, resolve } from 'node:path'
import { checkReleaseBump, report, RELEASE_FILE } from './check-release-bump.mjs'
import { readRelease, nextRelease, writeRelease } from './release.mjs'

export const NOTES_HEADING = '用户可见更新'
export const MAX_NOTE = 400
const MAX_SUMMARY = 1000
// The last bump that was made by hand inside a pull request (1.0.76). After
// it, a version may only come from this step or from a manual release
// committed straight to main. Named by commit, not by number, so no later
// pull request can pass as it.
export const LAST_HAND_NUMBERED = 'e7a5deed87bb93db775e85e60eeba0c0214dd212'
const BOT_NAME = 'github-actions[bot]', BOT_EMAIL = '41898282+github-actions[bot]@users.noreply.github.com'
const BOT = { GIT_AUTHOR_NAME: BOT_NAME, GIT_AUTHOR_EMAIL: BOT_EMAIL, GIT_COMMITTER_NAME: BOT_NAME, GIT_COMMITTER_EMAIL: BOT_EMAIL }

/** What a person wrote: no HTML comments (template hints), no fenced code (examples). */
const authored = text => (text || '').replace(/\r\n/g, '\n')
  .replace(/<!--[\s\S]*?-->/g, '')
  .replace(/^[ \t]*(```|~~~)[\s\S]*?^[ \t]*\1[ \t]*$/gm, '')
const oneLine = text => text.replace(/\s+/g, ' ').trim()
// <reviewer> is a placeholder; <name@example.com> is an address.
const isPlaceholder = text => /<[^<>@\n]+>|＜[^＞\n]+＞/.test(text)

const HEADING = /^#{1,6}\s/
const LABEL = /^\s*(?:[-*]\s*)?\**\s*(中文|ZH|English|英文|EN)\s*\**\s*[:：]\s*\**\s*(.*)$/i
const BULLET = /^\s*[-*]\s/

/**
 * The 「用户可见更新」 section of a PR description → {zh, en}, or null when the
 * section, either line, or either line's text is missing or still a
 * placeholder. A sentence may wrap onto following lines.
 */
export function parseUserNotes(body) {
  const lines = authored(body).split('\n')
  const start = lines.findIndex(l => HEADING.test(l) && l.includes(NOTES_HEADING))
  if (start < 0) return null
  const found = { zh: '', en: '' }
  let open = null
  for (const line of lines.slice(start + 1)) {
    if (HEADING.test(line)) break
    const m = LABEL.exec(line)
    if (m) {
      const key = /^(中文|zh)$/i.test(m[1]) ? 'zh' : 'en'
      open = found[key] ? null : key
      if (open) found[key] = m[2]
    } else if (!line.trim() || BULLET.test(line)) {
      open = null
    } else if (open) {
      found[open] += ' ' + line
    }
  }
  const zh = oneLine(found.zh), en = oneLine(found.en)
  // Too long is refused, not cut: a sentence that stops mid-word in the history helps nobody.
  if (zh.length > MAX_NOTE || en.length > MAX_NOTE) return null
  return zh && en && !isPlaceholder(zh) && !isPlaceholder(en) ? { zh, en } : null
}

const RECORD = /^[ \t]*((?:Reviewed-by|Unreviewed):[ \t]*\S.*?)[ \t]*$/gm

/**
 * The review record in one text: the last `Reviewed-by:` line, or failing
 * that an `Unreviewed:` line. A verdict that is a refusal (DO-NOT-SHIP,
 * REJECT, with no SHIP beside it) is not a record; `refused` says so.
 */
function recordsIn(text) {
  const all = [...(text || '').replace(/\r\n/g, '\n').matchAll(RECORD)].map(m => m[1]).filter(l => !isPlaceholder(l))
  const refusal = line => /^Reviewed-by:/.test(line)
    && /DO[- ]NOT[- ]SHIP|\bREJECT/i.test(line)
    && !/\bSHIP\b/i.test(line.replace(/DO[- ]NOT[- ]SHIP/gi, ''))
  // Rounds of review are written one under the other: the last verdict decides.
  const verdict = all.filter(l => /^Reviewed-by:/.test(l)).pop()
  if (verdict) return refusal(verdict) ? { usable: null, refused: true } : { usable: verdict, refused: false }
  return { usable: all[0] || null, refused: false }
}

/**
 * The review record of one commit on main: the PR description first (it is
 * what the merger read), then the commit message. A squash commit's message
 * repeats every branch commit, so it must not outrank the description, and a
 * refusal written in the description is final.
 */
export function reviewRecordOf(prBody, commitMessage) {
  const described = recordsIn(authored(prBody))
  if (described.usable || described.refused) return described.usable
  return recordsIn(commitMessage).usable
}

/** Notes of every PR in the release, oldest first, one line per language.
 *  When the whole is too long the oldest notes go first, never the newest. */
export function joinNotes(notes) {
  const join = key => {
    const kept = []
    for (const text of notes.map(n => n[key]).reverse()) {
      if (kept.length && kept.join(' ').length + text.length + 1 > MAX_SUMMARY) break
      kept.unshift(text)
    }
    return kept.join(' ')
  }
  return { zh: join('zh'), en: join('en') }
}

function git(repo, args, env) {
  return execFileSync('git', args, { cwd: repo, encoding: 'utf-8', stdio: ['ignore', 'pipe', 'pipe'], env: env ? { ...process.env, ...env } : process.env })
}

const lines = text => text.split('\n').filter(Boolean)

async function prFromApi(sha) {
  const repo = process.env.GITHUB_REPOSITORY, token = process.env.GITHUB_TOKEN
  if (!repo || !token) throw new Error('GITHUB_REPOSITORY and GITHUB_TOKEN are needed to read the pull request')
  const res = await fetch(`https://api.github.com/repos/${repo}/commits/${sha}/pulls`, {
    headers: { authorization: `Bearer ${token}`, accept: 'application/vnd.github+json', 'x-github-api-version': '2022-11-28' },
  })
  if (!res.ok) throw new Error(`GitHub answered ${res.status} for the pull requests of ${sha.slice(0, 7)}`)
  // A commit on main's own line belongs to a merged PR as its merge or squash
  // commit, or as one of the commits a rebase merge put there.
  const merged = (await res.json()).filter(p => p.merged_at)
  const pr = merged.find(p => p.merge_commit_sha === sha) || merged.find(p => p.base?.ref === 'main') || null
  return pr && { number: pr.number, title: pr.title || '', body: pr.body || '' }
}

/**
 * Decide what the tip of `repo` needs. `prOf(sha)` resolves a commit on
 * main's own line to the PR it merged ({number, title, body}) or null.
 * @returns {{action: 'none', gate: object}
 *          | {action: 'fail', gate: object, reason: string, pr?: object, missing?: string[]}
 *          | {action: 'bump', gate: object, units: {name: string, review: string}[], zh: string, en: string}}
 */
export async function plan(repo, prOf) {
  const gate = checkReleaseBump(repo)
  if (!gate.base) return { action: 'fail', gate, reason: gate.reason }

  // Everything up to the last bump counts as released. So the bump itself must
  // not have come in with a pull request: its code would count as released
  // with neither a note nor a review record ever read, however many commits
  // have landed since.
  const versionAt = rev => { try { return JSON.parse(git(repo, ['show', `${rev}:${RELEASE_FILE}`])).version } catch { return null } }
  if (git(repo, ['rev-parse', gate.base]).trim() !== LAST_HAND_NUMBERED) {
    const within = sha => { try { git(repo, ['merge-base', '--is-ancestor', gate.base, sha]); return true } catch { return false } }
    let carrier = null
    for (const sha of lines(git(repo, ['rev-list', '--first-parent', 'HEAD']))) {
      if (!within(sha)) break
      carrier = sha
    }
    const pr = carrier && await prOf(carrier)
    if (pr) return { action: 'fail', gate, reason: 'pr-bumped', pr, version: versionAt(gate.base) }
  }
  if (gate.ok) return { action: 'none', gate }
  if (gate.reason !== 'unreleased-changes') return { action: 'fail', gate, reason: gate.reason }

  // Main's own commits since the last bump that bring in unreleased code.
  const unreleased = new Set(gate.offenders.map(o => o.full))
  const units = []
  for (const sha of lines(git(repo, ['rev-list', '--first-parent', '--reverse', `${gate.base}..HEAD`]))) {
    const parents = git(repo, ['rev-list', '--parents', '-n', '1', sha]).trim().split(' ').length - 1
    const brought = parents > 1 ? lines(git(repo, ['rev-list', `${sha}^1..${sha}`])) : [sha]
    if (!brought.some(c => unreleased.has(c))) continue
    const message = git(repo, ['log', '-1', '--format=%B', sha])
    const pr = await prOf(sha)
    units.push({
      pr,
      name: pr ? `PR #${pr.number}` : `commit ${sha.slice(0, 7)} (${message.split('\n')[0]})`,
      review: reviewRecordOf(pr?.body, message),
      notes: pr ? parseUserNotes(pr.body) : null,
    })
  }

  // A rebase merge puts several commits of one PR on main's line: one unit.
  const seen = new Set()
  for (let i = units.length - 1; i >= 0; i--) {
    const n = units[i].pr?.number
    if (n && seen.has(n)) units.splice(i, 1)
    else if (n) seen.add(n)
  }
  const lacking = units.filter(u => !u.review)
  if (lacking.length) {
    return { action: 'fail', gate, reason: 'no-review', missing: lacking.map(u => u.name), direct: lacking.some(u => !u.pr) }
  }
  const newest = units[units.length - 1]
  if (!newest.pr) return { action: 'fail', gate, reason: 'no-pr' }
  if (!newest.notes) return { action: 'fail', gate, reason: 'no-notes', pr: newest.pr }
  return { action: 'bump', gate, units, ...joinNotes(units.filter(u => u.notes).map(u => u.notes)) }
}

/** What a failed plan prints: what is missing and exactly how to supply it. */
export function explain(result) {
  const tail = '\nNothing was bumped and nothing was deployed. Fix the description, then re-run this workflow run.'
  switch (result.reason) {
    case 'no-review':
      return 'Automatic release stopped: no review record for\n\n'
        + result.missing.map(n => `  ${n}\n`).join('')
        + '\nA pull request needs one such line in its description (a merged one can still be edited):\n\n'
        + '  Reviewed-by: reviewer — verdict\n  Unreviewed: author model\n'
        + (result.direct ? '\nA commit pushed straight to main cannot be given one afterwards. Release by hand instead, on main:\n'
          + '  git commit --allow-empty -m "Reviewed-by: reviewer — verdict"   (release.mjs wants a review record on HEAD; name what was reviewed)\n'
        + '  node scripts/release.mjs --zh "…" --en "…"\n'
        + '  commit release.json, push.\n' : '')
        + '\nNothing was bumped and nothing was deployed. Once the lines are there, re-run this workflow run.'
    case 'pr-bumped':
      return `Automatic release stopped: PR #${result.pr.number} set the version to ${result.version} in ${RELEASE_FILE} itself.\n`
        + 'A pull request does not carry a version number; main assigns it after the merge. Its code was never checked for a note or a review record.\n'
        + 'After reviewing what that PR brought in, release by hand, straight on main:\n'
        + '  git commit --allow-empty -m "Reviewed-by: reviewer — verdict"   (release.mjs wants a review record on HEAD; name what was reviewed)\n'
        + '  node scripts/release.mjs --zh "…" --en "…"\n'
        + '  commit release.json, push.\n'
        + 'Nothing was deployed.'
    case 'no-pr':
      return 'Automatic release stopped: the newest unreleased change on main is not the merge of a pull request, so there is no description to take the release note from.\n'
        + 'Release by hand instead: node scripts/release.mjs --zh "…" --en "…", commit release.json, push.\n'
        + 'Nothing was bumped and nothing was deployed.'
    case 'no-notes':
      return `Automatic release stopped: PR #${result.pr.number} has no usable 「${NOTES_HEADING}」 section.\n`
        + 'Its description needs:\n\n'
        + `  ## ${NOTES_HEADING}\n  - 中文：一句话\n  - English: one sentence\n\n(each at most ${MAX_NOTE} characters)\n` + tail
    default:
      return report(result.gate)
  }
}

export function commitMessage(row, result) {
  return [
    `chore(release): ${row.version}`,
    '',
    `Release: ${row.version}`,
    `EN: ${row.summary_en}`,
    `ZH: ${row.summary_zh}`,
    '',
    'Included, with the review record each one carried:',
    ...result.units.map(u => `  ${u.name}: ${u.review}`),
  ].join('\n')
}

async function main() {
  const argv = process.argv.slice(2)
  const value = flag => { const i = argv.indexOf(flag); return i > -1 ? argv[i + 1] : null }
  const repo = value('--repo') ? resolve(value('--repo')) : resolve(dirname(fileURLToPath(import.meta.url)), '..')
  const commit = argv.includes('--commit'), dry = argv.includes('--dry-run')
  const fromFile = value('--prs') ? JSON.parse(readFileSync(value('--prs'), 'utf-8')) : null
  const prOf = fromFile ? async sha => fromFile[sha] || null : prFromApi

  if (commit) {
    // CI only: always work from the newest main, never from a stale checkout.
    git(repo, ['fetch', '--quiet', 'origin', 'main'])
    git(repo, ['reset', '--quiet', '--hard', 'origin/main'])
  }
  const result = await plan(repo, prOf)
  if (result.action === 'none') {
    console.log(report(result.gate))
    console.log('No release needed; deploying main as it is.')
    return 0
  }
  if (result.action === 'fail') {
    console.error(explain(result))
    return 1
  }

  const file = join(repo, RELEASE_FILE)
  const row = nextRelease(readRelease(file), { zh: result.zh, en: result.en, root: repo })
  console.log(`Release ${row.version}`)
  console.log(`  ZH: ${row.summary_zh}`)
  console.log(`  EN: ${row.summary_en}`)
  for (const u of result.units) console.log(`  ${u.name}: ${u.review}`)
  if (dry) { console.log('Dry run: release.json not written.'); return 0 }

  writeRelease(row, file)
  if (!commit) { console.log('release.json written; not committed (no --commit).'); return 0 }
  git(repo, ['add', RELEASE_FILE])
  git(repo, ['commit', '--quiet', '-m', commitMessage(row, result)], BOT)
  console.log(`Committed ${git(repo, ['rev-parse', '--short', 'HEAD']).trim()} locally; the workflow pushes it after the build.`)
  return 0
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  // exitCode, not exit(): let the fetch sockets close on their own.
  main().then(code => { process.exitCode = code }, e => {
    console.error(`Automatic release could not run: ${e.message}`)
    process.exitCode = 2
  })
}
