// Run via `npm test` (from frontend/). The automatic release against real
// git: a throwaway repository with a bare "origin", PR data from a file in
// place of the GitHub API.
import { test, after } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseUserNotes, reviewRecordOf, joinNotes, NOTES_HEADING } from '../auto-release.mjs'
import { checkReleaseBump } from '../check-release-bump.mjs'

const HERE = dirname(fileURLToPath(import.meta.url))
const SCRIPT = resolve(HERE, '../auto-release.mjs')
const ROOT = resolve(HERE, '../..')
const ZH = String.fromCharCode(0x8bbe, 0x7f6e, 0x9875, 0x7248, 0x672c, 0x53f7, 0x7edf, 0x4e00)

const made = []
after(() => { for (const d of made) rmSync(d, { recursive: true, force: true }) })
const tmp = name => { const d = mkdtempSync(join(tmpdir(), name)); made.push(d); return d }

const ENV = {
  ...process.env,
  GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@example.invalid',
  GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@example.invalid',
  GIT_CONFIG_GLOBAL: process.platform === 'win32' ? 'NUL' : '/dev/null',
  GIT_CONFIG_NOSYSTEM: '1',
  GITHUB_TOKEN: '', GITHUB_REPOSITORY: '',
}

const body = ({ zh = ZH, en = 'Settings shows the release version.', review = 'Reviewed-by: Opus — SHIP' } = {}) => [
  '## What changed', 'text', '',
  `## ${NOTES_HEADING}`, '<!-- one sentence each -->',
  zh === null ? '' : `- 中文：${zh}`, en === null ? '' : `- English: ${en}`, '',
  '## Review', review || '',
].join('\n')

/** A checkout of main at 1.0.76 with a bare origin, plus helpers to merge "PRs". */
function world() {
  const origin = tmp('auto-rel-origin-'), dir = tmp('auto-rel-work-')
  execFileSync('git', ['init', '-q', '--bare', '-b', 'main', origin], { env: ENV })
  const git = (...args) => execFileSync('git', args, { cwd: dir, env: ENV, encoding: 'utf-8' })
  const commit = (message, files) => {
    for (const [path, text] of Object.entries(files)) {
      mkdirSync(dirname(join(dir, path)), { recursive: true })
      writeFileSync(join(dir, path), text)
    }
    git('add', '-A'); git('commit', '-q', '-m', message)
  }
  git('init', '-q', '-b', 'main')
  git('remote', 'add', 'origin', origin)
  commit('chore(release): 1.0.76', { 'release.json': JSON.stringify({ version: '1.0.76', git_sha: 'aaaaaaa', summary_zh: 'old', summary_en: 'old' }, null, 2) + '\n', 'app.py': 'a = 0\n' })
  git('push', '-q', 'origin', 'main')
  const prs = {}
  let n = 0
  /** Merge a one-commit branch the way the GitHub button does; returns the merge sha. */
  const mergePr = (prBody, { files, message } = {}) => {
    n += 1
    git('checkout', '-q', '-b', `pr-${n}`)
    commit(`feat: change ${n}`, files || { 'app.py': `a = ${n}\n` })
    git('checkout', '-q', 'main')
    git('merge', '-q', '--no-ff', `pr-${n}`, '-m', message || `Merge pull request #${n} from x/pr-${n}`)
    const sha = git('rev-parse', 'HEAD').trim()
    if (prBody !== undefined) prs[sha] = { number: n, title: `change ${n}`, body: prBody }
    return sha
  }
  const run = (...flags) => {
    const file = join(tmp('auto-rel-prs-'), 'prs.json')
    const extra = flags.indexOf('--extra-prs')
    if (extra > -1) Object.assign(prs, JSON.parse(flags.splice(extra, 2)[1]))
    writeFileSync(file, JSON.stringify(prs))
    return spawnSync(process.execPath, [SCRIPT, '--repo', dir, '--prs', file, ...flags], { env: ENV, encoding: 'utf-8' })
  }
  const release = () => JSON.parse(readFileSync(join(dir, 'release.json'), 'utf-8'))
  const remote = (...args) => execFileSync('git', ['--git-dir', origin, ...args], { env: ENV, encoding: 'utf-8' })
  return { dir, origin, git, commit, mergePr, run, release, remote }
}

test('parseUserNotes reads one Chinese and one English line from the section', () => {
  assert.deepEqual(parseUserNotes(body()), { zh: ZH, en: 'Settings shows the release version.' })
  assert.deepEqual(parseUserNotes(`### ${NOTES_HEADING} / User-visible update\r\n中文： a \r\nEN: b\r\n`), { zh: 'a', en: 'b' })
  assert.deepEqual(parseUserNotes(`## ${NOTES_HEADING}\n* **中文**：甲\n* **English**: two   words\n## Next\n- 中文：no`), { zh: '甲', en: 'two words' })
  assert.deepEqual(parseUserNotes(`## ${NOTES_HEADING}\n- **中文：** 甲\n- **English:** b`), { zh: '甲', en: 'b' }, 'colon inside the bold')
  assert.deepEqual(parseUserNotes(`## ${NOTES_HEADING}\n- 中文：甲，\n  乙。\n- English: one\ntwo.\n\nnot part of it`), { zh: '甲， 乙。', en: 'one two.' }, 'a wrapped sentence')
})

test('parseUserNotes refuses a missing section, a missing line, template text or an example', () => {
  assert.equal(parseUserNotes(''), null)
  assert.equal(parseUserNotes(null), null)
  assert.equal(parseUserNotes('- 中文：a\n- English: b'), null, 'lines outside the section')
  assert.equal(parseUserNotes(body({ en: null })), null)
  assert.equal(parseUserNotes(body({ zh: null })), null)
  assert.equal(parseUserNotes(`## ${NOTES_HEADING}\n- 中文：<!-- 一句话 -->\n- English: <!-- one sentence -->`), null)
  assert.equal(parseUserNotes(`## ${NOTES_HEADING}\n- 中文：<一句话>\n- English: <one sentence>`), null, 'placeholders')
  assert.equal(parseUserNotes(`## ${NOTES_HEADING}\n## Other\n- 中文：a\n- English: b`), null, 'lines under another heading')
  assert.equal(parseUserNotes(body({ en: 'x'.repeat(401) })), null, 'too long is refused, not cut')
  const fenced = 'Write it like this:\n```\n## ' + NOTES_HEADING + '\n- 中文：例子\n- English: example\n```\n'
  assert.equal(parseUserNotes(fenced), null, 'an example in a code fence is not a note')
  assert.deepEqual(parseUserNotes(fenced + `\n## ${NOTES_HEADING}\n- 中文：真\n- English: real`), { zh: '真', en: 'real' })
})

test('reviewRecordOf: the description outranks the commit message; hints, examples, placeholders and refusals do not count', () => {
  assert.equal(reviewRecordOf('Unreviewed: B', 'Merge\n\nReviewed-by: A — SHIP'), 'Unreviewed: B')
  assert.equal(reviewRecordOf('no record here', 'Merge\n\nReviewed-by: A — SHIP'), 'Reviewed-by: A — SHIP')
  assert.equal(reviewRecordOf('x\n<!-- Reviewed-by: someone — SHIP -->\n', 'Merge pull request #1'), null)
  assert.equal(reviewRecordOf('```\nReviewed-by: someone — SHIP\n```\n', ''), null)
  assert.equal(reviewRecordOf('Reviewed-by: <reviewer> — <verdict>', ''), null)
  assert.equal(reviewRecordOf('Reviewed-by:\n', ''), null)
  assert.equal(reviewRecordOf('Reviewed-by: Opus — DO-NOT-SHIP', ''), null)
  assert.equal(reviewRecordOf('Reviewed-by: Opus — DO-NOT-SHIP', 'feat: x\n\nUnreviewed: Fable'), null, 'a refusal in the description is final')
  assert.equal(reviewRecordOf('Reviewed-by: Opus — DO-NOT-SHIP\nReviewed-by: Opus — SHIP', ''), 'Reviewed-by: Opus — SHIP', 'a later round')
  assert.equal(reviewRecordOf('Reviewed-by: Opus — SHIP\nReviewed-by: Opus — DO-NOT-SHIP', ''), null, 'the last verdict decides')
  assert.equal(reviewRecordOf('Unreviewed: Fable\nReviewed-by: Opus — DO-NOT-SHIP', 'Unreviewed: Fable'), null)
  assert.equal(reviewRecordOf('Reviewed-by: Opus — SHIP (first round DO-NOT-SHIP, fixed)', ''), 'Reviewed-by: Opus — SHIP (first round DO-NOT-SHIP, fixed)')
  assert.equal(reviewRecordOf('Reviewed-by: Opus <noreply@example.com> — SHIP', ''), 'Reviewed-by: Opus <noreply@example.com> — SHIP')
  assert.equal(reviewRecordOf('we say Reviewed-by: in prose', ''), null)
  assert.equal(reviewRecordOf(undefined, 'fix: x\n\nUnreviewed: Fable'), 'Unreviewed: Fable')
  // A squash commit repeats every branch commit's message; the description decides.
  assert.equal(reviewRecordOf('Reviewed-by: Opus — SHIP', 'feat: a\n\nUnreviewed: Fable\n\nfix: b'), 'Reviewed-by: Opus — SHIP')
})

test('joinNotes keeps the order, and drops the oldest first when the whole is too long', () => {
  assert.deepEqual(joinNotes([{ zh: '甲。', en: 'One.' }, { zh: '乙。', en: 'Two.' }]), { zh: '甲。 乙。', en: 'One. Two.' })
  const long = 'x'.repeat(390)
  const out = joinNotes([{ zh: 'old', en: 'old' }, { zh: long, en: long }, { zh: long, en: long }, { zh: long, en: long }, { zh: 'newest', en: 'newest' }])
  assert.ok(out.en.endsWith('newest'))
  assert.ok(!out.en.startsWith('old'))
  assert.ok(out.en.length <= 1000)
})

test('a merged PR with a note and a review record is bumped and committed locally, not pushed', () => {
  const w = world()
  const merge = w.mergePr(body())
  w.git('push', '-q', 'origin', 'main')
  const out = w.run('--commit')
  assert.equal(out.status, 0, out.stderr)
  const row = w.release()
  assert.equal(row.version, '1.0.77')
  assert.equal(row.summary_zh, ZH)
  assert.equal(row.summary_en, 'Settings shows the release version.')
  assert.equal(row.git_sha, merge.slice(0, row.git_sha.length))
  // One commit on top of the merge, release.json only, by the bot; origin untouched until the workflow pushes.
  assert.equal(w.git('rev-parse', 'HEAD^').trim(), merge)
  assert.equal(w.remote('rev-parse', 'main').trim(), merge)
  assert.deepEqual(w.git('show', '--name-only', '--format=', 'HEAD').trim().split('\n'), ['release.json'])
  const message = w.git('log', '-1', '--format=%an%n%B', 'HEAD')
  assert.match(message, /^github-actions\[bot\]\nchore\(release\): 1\.0\.77\n\nRelease: 1\.0\.77\n/)
  assert.match(message, /\n  PR #1: Reviewed-by: Opus — SHIP/)
  assert.equal(checkReleaseBump(w.dir).ok, true)
  // Once the workflow has pushed it, a later run finds nothing to do.
  w.git('push', '-q', 'origin', 'HEAD:main')
  const again = w.run('--commit')
  assert.equal(again.status, 0)
  assert.match(again.stdout, /No release needed/)
  assert.equal(w.release().version, '1.0.77')
})

test('a release commit that was never pushed is not kept: the next run starts from main again', () => {
  const w = world()
  const merge = w.mergePr(body())
  w.git('push', '-q', 'origin', 'main')
  assert.equal(w.run('--commit').status, 0)
  assert.equal(w.run('--commit').status, 0)        // e.g. the build failed and the run was started again
  assert.equal(w.release().version, '1.0.77')
  assert.equal(w.git('rev-parse', 'HEAD^').trim(), merge)
})

const REVIEWED = '\n\nReviewed-by: Opus — SHIP'
for (const [name, prBody, message, pattern] of [
  ['no 「用户可见更新」 section', '## What changed\ntext' + REVIEWED, undefined, /PR #1 has no usable 「用户可见更新」/],
  ['no review record', body({ review: '' }), undefined, /no review record for\n\n  PR #1\n/],
  ['a refused review', body({ review: 'Reviewed-by: Opus — DO-NOT-SHIP' }), undefined, /no review record for\n\n  PR #1\n/],
  ['no pull request behind the newest change', undefined, 'Merge by hand' + REVIEWED, /not the merge of a pull request/],
]) {
  test(`${name}: nothing is bumped, nothing is committed, exit 1`, () => {
    const w = world()
    const merge = w.mergePr(prBody, { message })
    w.git('push', '-q', 'origin', 'main')
    const out = w.run('--commit')
    assert.equal(out.status, 1)
    assert.match(out.stderr, pattern)
    assert.match(out.stderr, /Nothing was bumped and nothing was deployed/)
    assert.equal(w.release().version, '1.0.76')
    assert.equal(w.git('rev-parse', 'HEAD').trim(), merge)
    assert.equal(w.remote('rev-parse', 'main').trim(), merge)
  })
}

test('an unreviewed PR is not released by a reviewed PR landing on top of it', () => {
  const w = world()
  w.mergePr(body({ review: '' }))
  w.mergePr(undefined, { message: 'fix by hand' })
  const tip = w.mergePr(body())
  w.git('push', '-q', 'origin', 'main')
  const out = w.run('--commit')
  assert.equal(out.status, 1)
  assert.match(out.stderr, /no review record for\n\n  PR #1\n  commit [0-9a-f]{7} \(fix by hand\)\n/)
  assert.doesNotMatch(out.stderr, /PR #3/)
  assert.equal(w.release().version, '1.0.76')
  assert.equal(w.git('rev-parse', 'HEAD').trim(), tip)
})

test('the review record may sit in the merge commit message instead', () => {
  const w = world()
  w.mergePr(body({ review: '' }), { message: 'Merge pull request #1 from x/pr-1' + REVIEWED })
  w.git('push', '-q', 'origin', 'main')
  assert.equal(w.run('--commit').status, 0)
  assert.equal(w.release().version, '1.0.77')
})

test('a docs-only merge is not a release, and one on top of a good PR does not hold that PR back', () => {
  const w = world()
  w.mergePr(undefined, { files: { 'Doc/log.md': '# log\n' } })
  w.git('push', '-q', 'origin', 'main')
  const none = w.run('--commit')
  assert.equal(none.status, 0)
  assert.match(none.stdout, /No release needed/)
  assert.equal(w.release().version, '1.0.76')

  w.mergePr(body({ zh: '甲。', en: 'One.' }))
  w.mergePr(undefined, { files: { 'Doc/log.md': '# log 2\n' } })   // a docs PR with no note and no record
  w.commit('docs: typo', { 'README.md': '# readme\n' })              // and a direct docs push
  w.git('push', '-q', 'origin', 'main')
  const out = w.run('--commit')
  assert.equal(out.status, 0, out.stderr)
  assert.equal(w.release().summary_en, 'One.')
  assert.match(w.git('log', '-1', '--format=%B', 'HEAD'), /with the review record each one carried:\n  PR #2: Reviewed-by: Opus — SHIP\n*$/)
})

test('two PRs merged back to back share one release, and a stale checkout is brought up to date first', () => {
  const w = world()
  const first = w.mergePr(body({ zh: '甲。', en: 'One.' }))
  w.git('push', '-q', 'origin', 'main')
  const second = w.mergePr(body({ zh: '乙。', en: 'Two.', review: 'Unreviewed: Codex' }))
  w.git('push', '-q', 'origin', 'main')
  w.git('reset', '-q', '--hard', first)          // the run for the first merge starts late, on a stale tree
  const out = w.run('--commit')
  assert.equal(out.status, 0, out.stderr)
  const row = w.release()
  assert.equal(row.version, '1.0.77')
  assert.equal(row.summary_zh, '甲。 乙。')
  assert.equal(row.summary_en, 'One. Two.')
  assert.equal(w.git('rev-parse', 'HEAD^').trim(), second)
  assert.match(w.git('log', '-1', '--format=%B', 'HEAD'), /\n  PR #1: Reviewed-by: Opus — SHIP\n  PR #2: Unreviewed: Codex/)
})

test('an earlier PR with a record but no note rides along; a reviewed direct push does too', () => {
  const w = world()
  w.mergePr('no section here\n\nUnreviewed: Codex')
  w.commit('fix: hot fix\n\nReviewed-by: Opus — SHIP', { 'app.py': 'a = 50\n' })
  w.mergePr(body({ zh: '乙。', en: 'Two.' }))
  w.git('push', '-q', 'origin', 'main')
  const out = w.run('--commit')
  assert.equal(out.status, 0, out.stderr)
  assert.equal(w.release().summary_en, 'Two.')
  assert.match(w.git('log', '-1', '--format=%B', 'HEAD'), /\n  PR #1: Unreviewed: Codex\n  commit [0-9a-f]{7} \(fix: hot fix\): Reviewed-by: Opus — SHIP\n  PR #2: /)
})

test('a PR that brings its own version bump is refused, and stays refused whatever lands on top', () => {
  const w = world()
  const bumped = JSON.stringify({ ...w.release(), version: '1.0.77' }, null, 2) + '\n'
  const merge = w.mergePr(body({ review: '' }), { files: { 'app.py': 'a = 77\n', 'release.json': bumped } })
  w.git('push', '-q', 'origin', 'main')
  assert.equal(checkReleaseBump(w.dir).ok, true, 'the gate alone would let it through')
  const refused = () => {
    const out = w.run('--commit')
    assert.equal(out.status, 1)
    assert.match(out.stderr, /PR #1 set the version to 1\.0\.77 in release\.json itself/)
    assert.match(out.stderr, /Nothing was deployed/)
    assert.match(out.stderr, /git commit --allow-empty -m "Reviewed-by: /)
    assert.equal(w.release().version, '1.0.77')
  }
  refused()
  assert.equal(w.git('rev-parse', 'HEAD').trim(), merge)

  w.commit('docs: note', { 'Doc/log.md': '# log\n' })           // a docs push on top
  w.git('push', '-q', 'origin', 'main')
  refused()

  w.mergePr(body())                                             // a reviewed PR on top
  w.git('push', '-q', 'origin', 'main')
  refused()

  // The way out: someone looks at what came in and releases by hand, on main.
  const manual = JSON.stringify({ ...w.release(), version: '1.0.78' }, null, 2) + '\n'
  w.commit('chore(release): 1.0.78\n\nReviewed-by: Opus — SHIP', { 'release.json': manual })
  w.git('push', '-q', 'origin', 'main')
  const after = w.run('--commit')
  assert.equal(after.status, 0, after.stderr)
  assert.match(after.stdout, /No release needed/)
  w.mergePr(body({ zh: '丙。', en: 'Three.' }))
  w.git('push', '-q', 'origin', 'main')
  assert.equal(w.run('--commit').status, 0)
  assert.equal(w.release().version, '1.0.79')
})

test('a direct push without a record points at the manual release, not at a description', () => {
  const w = world()
  w.commit('fix: hot fix', { 'app.py': 'a = 50\n' })
  w.mergePr(body())
  w.git('push', '-q', 'origin', 'main')
  const out = w.run('--commit')
  assert.equal(out.status, 1)
  assert.match(out.stderr, /commit [0-9a-f]{7} \(fix: hot fix\)/)
  assert.match(out.stderr, /pushed straight to main cannot be given one afterwards/)
})

test('a rebase merge, several commits of one PR on main, is one unit', () => {
  const w = world()
  w.commit('feat: part one', { 'app.py': 'a = 1\n' })
  const one = w.git('rev-parse', 'HEAD').trim()
  w.commit('feat: part two', { 'app.py': 'a = 2\n' })
  const two = w.git('rev-parse', 'HEAD').trim()
  w.git('push', '-q', 'origin', 'main')
  const pr = { number: 9, title: 'two parts', body: body() }
  const out = w.run('--commit', '--extra-prs', JSON.stringify({ [one]: pr, [two]: pr }))
  assert.equal(out.status, 0, out.stderr)
  assert.match(w.git('log', '-1', '--format=%B', 'HEAD'), /carried:\n  PR #9: Reviewed-by: Opus — SHIP\n*$/)
})

test('--dry-run reports the release and writes nothing', () => {
  const w = world()
  const merge = w.mergePr(body())
  const out = w.run('--dry-run')
  assert.equal(out.status, 0)
  assert.match(out.stdout, /Release 1\.0\.77\n/)
  assert.match(out.stdout, /PR #1: Reviewed-by: Opus — SHIP/)
  assert.equal(w.release().version, '1.0.76')
  assert.equal(w.git('rev-parse', 'HEAD').trim(), merge)
  assert.equal(w.git('status', '--porcelain').trim(), '')
})

test('deploy.yml: release at the tip of main, gate, build, then push, then deploy that exact commit', () => {
  const yml = readFileSync(join(ROOT, '.github/workflows/deploy.yml'), 'utf-8').replace(/\r\n/g, '\n')
  assert.match(yml, /permissions:\n\s+contents: write\n\s+pull-requests: read/)
  assert.match(yml, /concurrency:\n\s+group: deploy-main\n\s+cancel-in-progress: false/)
  assert.match(yml, /ref: main\n/)
  const at = text => { const i = yml.indexOf(text); assert.ok(i > -1, text); return i }
  const order = [
    at('node scripts/auto-release.mjs --commit'),
    at('node scripts/check-release-bump.mjs'),
    at('npm test'),
    at('npm run build'),
    at('git push origin HEAD:main'),
    at('scp-action'),
    at('scripts/deploy.sh'),
  ]
  assert.deepEqual(order, [...order].sort((a, b) => a - b), 'steps are in this order')
  assert.match(yml.slice(0, order[1]), /GITHUB_TOKEN: \$\{\{ secrets\.GITHUB_TOKEN \}\}/)
  assert.doesNotMatch(yml, /auto-release\.mjs --push/)
  // main's protection asks for this one check, on pull requests and on the release commit
  const check = /name: (Frontend .+)/.exec(readFileSync(join(ROOT, '.github/workflows/frontend-tests.yml'), 'utf-8').split('jobs:')[1])[1]
  assert.ok(order[3] < at(`context='${check}'`) && at(`context='${check}'`) < order[4])
  assert.match(yml, /DEPLOY_SHA: \$\{\{ steps\.released\.outputs\.sha \}\}/)
  assert.match(yml, /envs: DEPLOY_SHA/)
  const deploy = readFileSync(join(ROOT, 'scripts/deploy.sh'), 'utf-8')
  assert.match(deploy, /git reset --hard "\$\{DEPLOY_SHA:-origin\/main\}"/)
})

test('the PR template carries the section the release reads', () => {
  const tpl = readFileSync(join(ROOT, '.github/pull_request_template.md'), 'utf-8')
  assert.ok(tpl.includes(`## ${NOTES_HEADING}`))
  assert.equal(parseUserNotes(tpl), null, 'an untouched template is not a release note')
  assert.equal(reviewRecordOf(tpl, ''), null, 'an untouched template is not a review record')
  const filled = tpl.replace('- 中文：', `- 中文：${ZH}`).replace('- English:', '- English: Done.')
  assert.deepEqual(parseUserNotes(filled), { zh: ZH, en: 'Done.' })
})
