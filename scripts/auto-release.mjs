#!/usr/bin/env node
// The automatic release, run by .github/workflows/deploy.yml on every push
// to main, before the build. A merged PR does not carry a version number:
// this step gives main the next one, writes the PR's own description of what
// changed into release.json, commits that back to main, and the same run
// then builds and deploys the bumped tree.
//
// What it does at the tip of main:
//   1. Asks the release gate (check-release-bump.mjs) whether anything
//      deployable was committed since the last bump. Nothing → no bump; the
//      run deploys main as it is.
//   2. Otherwise finds the pull request that the tip commit merged and reads
//      two things from it:
//        - the release note: the 「用户可见更新」 section of the description,
//          one line 中文： and one line English:
//        - the review record: a `Reviewed-by: …` or `Unreviewed: …` line, in
//          the merge commit message or in the description
//      Either one missing → exit 1. Nothing is bumped and nothing deploys.
//   3. Bumps release.json one patch (scripts/release.mjs helpers), commits it
//      as github-actions[bot] and pushes to main. If main moved meanwhile it
//      starts over from the new tip, up to three times, so two PRs merged
//      back to back cannot take the same number.
//
// Earlier PRs merged since the last bump (a run that failed, or two merges in
// a row) are folded into the same release: their notes are added when they
// have any. Only the tip's PR must have a note and a review record.
//
// A push made with the workflow's own token starts no new run, so the bump
// and the deploy have to happen in this one.
//
// Usage:
//   node scripts/auto-release.mjs --push           # CI: sync to origin/main, bump, commit, push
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
import { readRelease, nextRelease, writeRelease, reviewRecordIn } from './release.mjs'

export const NOTES_HEADING = '用户可见更新'
const MAX_NOTE = 400
const BOT_NAME = 'github-actions[bot]', BOT_EMAIL = '41898282+github-actions[bot]@users.noreply.github.com'
const BOT = { GIT_AUTHOR_NAME: BOT_NAME, GIT_AUTHOR_EMAIL: BOT_EMAIL, GIT_COMMITTER_NAME: BOT_NAME, GIT_COMMITTER_EMAIL: BOT_EMAIL }

const stripComments = text => (text || '').replace(/<!--[\s\S]*?-->/g, '')
const oneLine = text => text.replace(/\s+/g, ' ').trim().slice(0, MAX_NOTE)

/**
 * The 「用户可见更新」 section of a PR description → {zh, en}, or null when the
 * section, either line, or either line's text is missing. Template comments
 * do not count as text.
 */
export function parseUserNotes(body) {
  const lines = stripComments(body).replace(/\r\n/g, '\n').split('\n')
  const start = lines.findIndex(l => /^#{1,6}\s/.test(l) && l.includes(NOTES_HEADING))
  if (start < 0) return null
  let zh = '', en = ''
  for (const line of lines.slice(start + 1)) {
    if (/^#{1,6}\s/.test(line)) break
    const m = /^\s*(?:[-*]\s*)?(?:\*\*)?(中文|ZH|English|英文|EN)(?:\*\*)?\s*[:：]\s*(.*)$/i.exec(line)
    if (!m) continue
    const value = oneLine(m[2])
    if (/^(中文|zh)$/i.test(m[1])) zh ||= value
    else en ||= value
  }
  return zh && en ? { zh, en } : null
}

/** The review record of a merged PR: merge commit message first, then the description. */
export function reviewRecordOf(commitMessage, prBody) {
  return reviewRecordIn(commitMessage) || reviewRecordIn(stripComments(prBody))
}

/** Notes of every PR in the release, oldest first, joined into one line per language. */
export function joinNotes(notes) {
  return {
    zh: oneLine(notes.map(n => n.zh).join(' ')),
    en: oneLine(notes.map(n => n.en).join(' ')),
  }
}

function git(repo, args, env) {
  return execFileSync('git', args, { cwd: repo, encoding: 'utf-8', stdio: ['ignore', 'pipe', 'pipe'], env: env ? { ...process.env, ...env } : process.env })
}

async function prFromApi(sha) {
  const repo = process.env.GITHUB_REPOSITORY, token = process.env.GITHUB_TOKEN
  if (!repo || !token) throw new Error('GITHUB_REPOSITORY and GITHUB_TOKEN are needed to read the pull request')
  const res = await fetch(`https://api.github.com/repos/${repo}/commits/${sha}/pulls`, {
    headers: { authorization: `Bearer ${token}`, accept: 'application/vnd.github+json', 'x-github-api-version': '2022-11-28' },
  })
  if (!res.ok) throw new Error(`GitHub answered ${res.status} for the pull requests of ${sha.slice(0, 7)}`)
  const merged = (await res.json()).filter(p => p.merged_at)
  const pr = merged.find(p => p.merge_commit_sha === sha) || null
  return pr && { number: pr.number, title: pr.title || '', body: pr.body || '' }
}

/**
 * Decide what the tip of `repo` needs. `prOf(sha)` resolves a first-parent
 * commit to the PR it merged ({number, title, body}) or null.
 * @returns {{action: 'none', gate: object}
 *          | {action: 'fail', gate: object, reason: string, pr: object|null}
 *          | {action: 'bump', gate: object, pr: object, prs: number[], review: string, zh: string, en: string}}
 */
export async function plan(repo, prOf) {
  const gate = checkReleaseBump(repo)
  if (gate.ok) return { action: 'none', gate }
  if (gate.reason !== 'unreleased-changes') return { action: 'fail', gate, reason: gate.reason, pr: null }

  const head = git(repo, ['rev-parse', 'HEAD']).trim()
  const pr = await prOf(head)
  if (!pr) return { action: 'fail', gate, reason: 'no-pr', pr: null }
  const notes = parseUserNotes(pr.body)
  if (!notes) return { action: 'fail', gate, reason: 'no-notes', pr }
  const review = reviewRecordOf(git(repo, ['log', '-1', '--format=%B', head]), pr.body)
  if (!review) return { action: 'fail', gate, reason: 'no-review', pr }

  // Earlier merges that never got a number ride along, oldest first.
  const earlier = []
  const line = git(repo, ['rev-list', '--first-parent', '--reverse', `${gate.base}..${head}`]).split('\n').filter(Boolean)
  for (const sha of line) {
    if (sha === head) continue
    const other = await prOf(sha)
    if (other) earlier.push({ number: other.number, notes: parseUserNotes(other.body) })
  }
  const all = [...earlier.filter(p => p.notes).map(p => p.notes), notes]
  return { action: 'bump', gate, pr, prs: [...earlier.map(p => p.number), pr.number], review, ...joinNotes(all) }
}

/** What a failed plan prints: what is missing and exactly how to supply it. */
export function explain(result) {
  const pr = result.pr ? `PR #${result.pr.number}` : 'the pull request'
  const tail = '\nNothing was bumped and nothing was deployed. Fix the pull request description, then re-run this workflow run.'
  switch (result.reason) {
    case 'no-pr':
      return 'Automatic release stopped: the tip of main is not the merge of a pull request, so there is no description to take the release note from.\n'
        + 'Release by hand instead: node scripts/release.mjs --zh "…" --en "…", commit release.json, push.\n'
        + 'Nothing was bumped and nothing was deployed.'
    case 'no-notes':
      return `Automatic release stopped: ${pr} has no usable 「${NOTES_HEADING}」 section.\n`
        + 'Its description needs:\n\n'
        + `  ## ${NOTES_HEADING}\n  - 中文：一句话\n  - English: one sentence\n` + tail
    case 'no-review':
      return `Automatic release stopped: ${pr} has no review record.\n`
        + 'Its description (or the merge commit message) needs one of:\n\n'
        + '  Reviewed-by: <reviewer> — <verdict>\n  Unreviewed: <author model>\n' + tail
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
    `Pull requests: ${result.prs.map(n => '#' + n).join(', ')}`,
    result.review,
  ].join('\n')
}

async function main() {
  const argv = process.argv.slice(2)
  const value = flag => { const i = argv.indexOf(flag); return i > -1 ? argv[i + 1] : null }
  const repo = value('--repo') ? resolve(value('--repo')) : resolve(dirname(fileURLToPath(import.meta.url)), '..')
  const push = argv.includes('--push'), dry = argv.includes('--dry-run')
  const fromFile = value('--prs') ? JSON.parse(readFileSync(value('--prs'), 'utf-8')) : null
  const prOf = fromFile ? async sha => fromFile[sha] || null : prFromApi

  for (let attempt = 1; attempt <= 3; attempt++) {
    if (push) {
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
    console.log(`Release ${row.version} for ${result.prs.map(n => '#' + n).join(', ')}`)
    console.log(`  ZH: ${row.summary_zh}`)
    console.log(`  EN: ${row.summary_en}`)
    console.log(`  ${result.review}`)
    if (dry) { console.log('Dry run: release.json not written.'); return 0 }

    writeRelease(row, file)
    if (!push) { console.log('release.json written; not committed (no --push).'); return 0 }
    git(repo, ['add', RELEASE_FILE])
    git(repo, ['commit', '--quiet', '-m', commitMessage(row, result)], BOT)
    try {
      git(repo, ['push', '--quiet', 'origin', 'HEAD:main'])
      console.log(`Pushed ${git(repo, ['rev-parse', '--short', 'HEAD']).trim()} to main.`)
      return 0
    } catch (e) {
      console.log(`main moved while releasing (attempt ${attempt} of 3); starting over from its new tip.`)
    }
  }
  console.error('Automatic release stopped: main kept moving for three attempts. Re-run this workflow run.')
  return 1
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  // exitCode, not exit(): let the fetch sockets close on their own.
  main().then(code => { process.exitCode = code }, e => {
    console.error(`Automatic release could not run: ${e.message}`)
    process.exitCode = 2
  })
}
