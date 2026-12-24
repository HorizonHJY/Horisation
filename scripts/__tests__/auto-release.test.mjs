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
})

test('parseUserNotes refuses a missing section, a missing line, or template text only', () => {
  assert.equal(parseUserNotes(''), null)
  assert.equal(parseUserNotes(null), null)
  assert.equal(parseUserNotes('- 中文：a\n- English: b'), null, 'lines outside the section')
  assert.equal(parseUserNotes(body({ en: null })), null)
  assert.equal(parseUserNotes(body({ zh: null })), null)
  assert.equal(parseUserNotes(`## ${NOTES_HEADING}\n- 中文：<!-- 一句话 -->\n- English: <!-- one sentence -->`), null)
  assert.equal(parseUserNotes(`## ${NOTES_HEADING}\n## Other\n- 中文：a\n- English: b`), null, 'lines under another heading')
})

test('reviewRecordOf takes the merge commit message first, then the description; comments do not count', () => {
  assert.equal(reviewRecordOf('Merge\n\nReviewed-by: A — SHIP', 'Unreviewed: B'), 'Reviewed-by: A — SHIP')
  assert.equal(reviewRecordOf('Merge pull request #1', 'x\nUnreviewed: Fable\n'), 'Unreviewed: Fable')
  assert.equal(reviewRecordOf('Merge pull request #1', 'x\n<!-- Reviewed-by: someone — SHIP -->\n'), null)
  assert.equal(reviewRecordOf('Merge pull request #1', 'Reviewed-by:\n'), null)
  assert.equal(reviewRecordOf('we say Reviewed-by: in prose', ''), null)
})

test('joinNotes keeps the order and stays one line', () => {
  assert.deepEqual(joinNotes([{ zh: '甲。', en: 'One.' }, { zh: '乙。', en: 'Two.' }]), { zh: '甲。 乙。', en: 'One. Two.' })
})

test('a merged PR with a note and a review record is bumped, committed and pushed', () => {
  const w = world()
  const merge = w.mergePr(body())
  w.git('push', '-q', 'origin', 'main')
  const out = w.run('--push')
  assert.equal(out.status, 0, out.stderr)
  const row = w.release()
  assert.equal(row.version, '1.0.77')
  assert.equal(row.summary_zh, ZH)
  assert.equal(row.summary_en, 'Settings shows the release version.')
  assert.equal(row.git_sha, merge.slice(0, row.git_sha.length))
  // The bump is on origin, one commit on top of the merge, and clears the gate.
  assert.equal(w.remote('rev-parse', 'main').trim(), w.git('rev-parse', 'HEAD').trim())
  assert.equal(w.remote('rev-parse', 'main^').trim(), merge)
  assert.deepEqual(w.remote('show', '--name-only', '--format=', 'main').trim().split('\n'), ['release.json'])
  const message = w.remote('log', '-1', '--format=%an%n%B', 'main')
  assert.match(message, /^github-actions\[bot\]\nchore\(release\): 1\.0\.77\n\nRelease: 1\.0\.77\n/)
  assert.match(message, /Pull requests: #1\nReviewed-by: Opus — SHIP/)
  assert.equal(checkReleaseBump(w.dir).ok, true)
  // A second run (the queued one) finds nothing to do.
  const again = w.run('--push')
  assert.equal(again.status, 0)
  assert.match(again.stdout, /No release needed/)
  assert.equal(w.release().version, '1.0.77')
})

for (const [name, prBody, pattern] of [
  ['no 「用户可见更新」 section', '## What changed\ntext\n\nReviewed-by: Opus — SHIP', /用户可见更新/],
  ['no review record', body({ review: '' }), /no review record/],
  ['no pull request behind the tip', undefined, /not the merge of a pull request/],
]) {
  test(`${name}: nothing is bumped, nothing is pushed, exit 1`, () => {
    const w = world()
    const merge = w.mergePr(prBody)
    w.git('push', '-q', 'origin', 'main')
    const out = w.run('--push')
    assert.equal(out.status, 1)
    assert.match(out.stderr, pattern)
    assert.match(out.stderr, /Nothing was bumped and nothing was deployed/)
    assert.equal(w.release().version, '1.0.76')
    assert.equal(w.remote('rev-parse', 'main').trim(), merge)
  })
}

test('the review record may sit in the merge commit message instead', () => {
  const w = world()
  w.mergePr(body({ review: '' }), { message: 'Merge pull request #1 from x/pr-1\n\nReviewed-by: Opus — SHIP' })
  w.git('push', '-q', 'origin', 'main')
  assert.equal(w.run('--push').status, 0)
  assert.equal(w.release().version, '1.0.77')
})

test('a docs-only or tagged merge is not a release', () => {
  const w = world()
  w.mergePr(undefined, { files: { 'Doc/log.md': '# log\n' } })
  w.git('push', '-q', 'origin', 'main')
  const out = w.run('--push')
  assert.equal(out.status, 0)
  assert.match(out.stdout, /No release needed/)
  assert.equal(w.release().version, '1.0.76')
})

test('two PRs merged back to back share one release, and a stale checkout is brought up to date first', () => {
  const w = world()
  const first = w.mergePr(body({ zh: '甲。', en: 'One.' }))
  w.git('push', '-q', 'origin', 'main')
  const second = w.mergePr(body({ zh: '乙。', en: 'Two.' }))
  w.git('push', '-q', 'origin', 'main')
  w.git('reset', '-q', '--hard', first)          // the run for the first merge starts late, on a stale tree
  const out = w.run('--push')
  assert.equal(out.status, 0, out.stderr)
  const row = w.release()
  assert.equal(row.version, '1.0.77')
  assert.equal(row.summary_zh, '甲。 乙。')
  assert.equal(row.summary_en, 'One. Two.')
  assert.equal(w.remote('rev-parse', 'main^').trim(), second)
  assert.match(w.remote('log', '-1', '--format=%B', 'main'), /Pull requests: #1, #2/)
})

test('an earlier unreleased PR without a note rides along silently', () => {
  const w = world()
  w.mergePr('no section here')
  w.mergePr(body({ zh: '乙。', en: 'Two.' }))
  w.git('push', '-q', 'origin', 'main')
  assert.equal(w.run('--push').status, 0)
  assert.equal(w.release().summary_en, 'Two.')
  assert.match(w.remote('log', '-1', '--format=%B', 'main'), /Pull requests: #1, #2/)
})

test('--dry-run reports the release and writes nothing', () => {
  const w = world()
  const merge = w.mergePr(body())
  const out = w.run('--dry-run')
  assert.equal(out.status, 0)
  assert.match(out.stdout, /Release 1\.0\.77 for #1/)
  assert.equal(w.release().version, '1.0.76')
  assert.equal(w.git('rev-parse', 'HEAD').trim(), merge)
  assert.equal(w.git('status', '--porcelain').trim(), '')
})

test('deploy.yml releases at the tip of main, before the gate and the build, one run at a time', () => {
  const yml = readFileSync(join(ROOT, '.github/workflows/deploy.yml'), 'utf-8').replace(/\r\n/g, '\n')
  assert.match(yml, /permissions:\n\s+contents: write\n\s+pull-requests: read/)
  assert.match(yml, /concurrency:\n\s+group: deploy-main\n\s+cancel-in-progress: false/)
  assert.match(yml, /ref: main\n/)
  const auto = yml.indexOf('node scripts/auto-release.mjs --push')
  const gate = yml.indexOf('node scripts/check-release-bump.mjs')
  assert.ok(auto > -1 && auto < gate, 'the release step runs before the gate')
  assert.ok(gate < yml.indexOf('npm run build'), 'the gate runs before the build')
  assert.match(yml.slice(0, gate), /GITHUB_TOKEN: \$\{\{ secrets\.GITHUB_TOKEN \}\}/)
})

test('the PR template carries the section the release reads', () => {
  const tpl = readFileSync(join(ROOT, '.github/pull_request_template.md'), 'utf-8')
  assert.ok(tpl.includes(`## ${NOTES_HEADING}`))
  assert.equal(parseUserNotes(tpl), null, 'an untouched template is not a release note')
  assert.equal(reviewRecordOf('', tpl), null, 'an untouched template is not a review record')
  const filled = tpl.replace('- 中文：', `- 中文：${ZH}`).replace('- English:', '- English: Done.')
  assert.deepEqual(parseUserNotes(filled), { zh: ZH, en: 'Done.' })
})
