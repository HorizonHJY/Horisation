// Run via `npm test` (from frontend/). Each case builds a throwaway git
// repository, so the gate is tested against real history, not a mock.
import { test, after } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  checkReleaseBump, report, isDeployable, DEPLOY_PATHS_IGNORE, SKIP_TAG,
} from '../check-release-bump.mjs'

const HERE = dirname(fileURLToPath(import.meta.url))
const SCRIPT = resolve(HERE, '../check-release-bump.mjs')
const DEPLOY_YML = resolve(HERE, '../../.github/workflows/deploy.yml')

const made = []
after(() => { for (const d of made) rmSync(d, { recursive: true, force: true }) })

const ENV = {
  ...process.env,
  GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@example.invalid',
  GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@example.invalid',
  GIT_CONFIG_GLOBAL: process.platform === 'win32' ? 'NUL' : '/dev/null',
  GIT_CONFIG_NOSYSTEM: '1',
}

function repo() {
  const dir = mkdtempSync(join(tmpdir(), 'release-gate-'))
  made.push(dir)
  const git = (...args) => execFileSync('git', args, { cwd: dir, env: ENV, encoding: 'utf-8' })
  const write = (path, text) => {
    mkdirSync(dirname(join(dir, path)), { recursive: true })
    writeFileSync(join(dir, path), text)
  }
  const commit = (message, files) => {
    for (const [path, text] of Object.entries(files)) write(path, text)
    git('add', '-A')
    git('commit', '-q', '-m', message)
  }
  const release = (version, extra = {}) => JSON.stringify({ version, ...extra }, null, 2) + '\n'
  git('init', '-q', '-b', 'main')
  commit('chore(release): 1.0.76', { 'release.json': release('1.0.76'), 'app.py': 'a = 1\n' })
  return { dir, git, commit, release }
}

test('code changed and the version did not move: blocked, and the message names the command', () => {
  const r = repo()
  r.commit('feat: new thing', { 'frontend/src/App.jsx': 'export default 1\n' })
  const result = checkReleaseBump(r.dir)
  assert.equal(result.ok, false)
  assert.equal(result.reason, 'unreleased-changes')
  assert.deepEqual(result.offenders.map(o => o.files), [['frontend/src/App.jsx']])
  const text = report(result)
  assert.match(text, /still at 1\.0\.76/)
  assert.match(text, /node scripts\/release\.mjs --zh/)
  assert.match(text, /feat: new thing/)
})

test('the CLI exits 1 when blocked and 0 when clear', () => {
  const r = repo()
  const run = () => spawnSync(process.execPath, [SCRIPT, '--repo', r.dir], { env: ENV, encoding: 'utf-8' })
  assert.equal(run().status, 0)
  r.commit('fix: backend', { 'app.py': 'a = 2\n' })
  const blocked = run()
  assert.equal(blocked.status, 1)
  assert.match(blocked.stderr, /node scripts\/release\.mjs/)
})

test('code changed and the version was bumped after it: passes', () => {
  const r = repo()
  r.commit('feat: new thing', { 'frontend/src/App.jsx': 'export default 1\n' })
  r.commit('chore(release): 1.0.77', { 'release.json': r.release('1.0.77') })
  const result = checkReleaseBump(r.dir)
  assert.equal(result.ok, true)
  assert.equal(result.reason, 'bumped')
  assert.equal(result.version, '1.0.77')
})

test('a commit tagged [no-release] passes; an untagged one next to it does not', () => {
  const r = repo()
  r.commit(`chore: rename a test helper\n\n${SKIP_TAG}`, { 'tests/helper.py': 'x = 1\n' })
  assert.equal(checkReleaseBump(r.dir).ok, true)
  r.commit('docs: note', { 'Doc/log.md': '# log\n' })   // the tagged commit is no longer HEAD
  assert.equal(checkReleaseBump(r.dir).ok, true)
  assert.equal(checkReleaseBump(r.dir).reason, 'nothing-deployable')
  r.commit('feat: real change', { 'app.py': 'a = 3\n' })
  const result = checkReleaseBump(r.dir)
  assert.equal(result.ok, false)
  assert.deepEqual(result.offenders.map(o => o.subject), ['feat: real change'])
})

test('[no-release] on the HEAD (merge) commit lets the whole push through', () => {
  const r = repo()
  r.git('checkout', '-q', '-b', 'topic')
  r.commit('chore: ci tooling', { 'scripts/tool.mjs': '1\n' })
  r.git('checkout', '-q', 'main')
  r.git('merge', '-q', '--no-ff', 'topic', '-m', `Merge topic\n\n${SKIP_TAG}`)
  const result = checkReleaseBump(r.dir)
  assert.equal(result.ok, true)
  assert.equal(result.reason, 'head-tagged')
})

test('a merged branch is judged by its commits, and a bump on top clears it', () => {
  const r = repo()
  r.git('checkout', '-q', '-b', 'topic')
  r.commit('feat: on a branch', { 'Backend/x.py': 'x = 1\n' })
  r.git('checkout', '-q', 'main')
  r.git('merge', '-q', '--no-ff', 'topic', '-m', 'Merge pull request #1')
  assert.equal(checkReleaseBump(r.dir).ok, false)
  r.commit('chore(release): 1.0.77', { 'release.json': r.release('1.0.77') })
  assert.equal(checkReleaseBump(r.dir).ok, true)
})

test('docs-only commits never need a bump', () => {
  const r = repo()
  r.commit('docs: log', { 'Doc/log.md': '# log\n', 'README.md': '# readme\n', '.github/workflows/x.yml': 'on: push\n' })
  const result = checkReleaseBump(r.dir)
  assert.equal(result.ok, true)
  assert.equal(result.reason, 'nothing-deployable')
})

test('rewriting the summary without changing the version is not a bump', () => {
  const r = repo()
  r.commit('feat: new thing', { 'app.py': 'a = 4\n' })
  r.commit('chore: reword summary', { 'release.json': r.release('1.0.76', { summary_en: 'reworded' }) })
  const result = checkReleaseBump(r.dir)
  assert.equal(result.ok, false)
  assert.equal(result.offenders.length, 2)
})

test('a repository without release.json fails instead of passing silently', () => {
  const r = repo()
  r.git('rm', '-q', 'release.json')
  r.git('commit', '-q', '-m', 'remove release.json')
  const result = checkReleaseBump(r.dir)
  assert.equal(result.ok, false)
  assert.equal(result.reason, 'no-release-file')
})

test('isDeployable follows the deploy workflow paths-ignore list', () => {
  for (const p of ['README.md', 'Doc/log.md', 'Doc/fix-shots/a/b.png', 'frontend/tests/README.md',
    '.impeccable/x.json', '.github/workflows/deploy.yml', 'LICENSE']) {
    assert.equal(isDeployable(p), false, p)
  }
  for (const p of ['app.py', 'release.json', 'frontend/src/App.jsx', 'scripts/deploy.sh',
    'frontend/package.json', 'LICENSE.txt', 'Docs/x.txt']) {
    assert.equal(isDeployable(p), true, p)
  }
})

test('the ignore list is the one in deploy.yml, and the gate runs there with full history', () => {
  const yml = readFileSync(DEPLOY_YML, 'utf-8').replace(/\r\n/g, '\n')
  const block = /paths-ignore:\n((?:\s+- .+\n)+)/.exec(yml)
  assert.ok(block, 'deploy.yml has a paths-ignore block')
  const listed = block[1].trim().split('\n').map(l => l.trim().replace(/^- /, '').replace(/^'(.*)'$/, '$1'))
  assert.deepEqual(listed, DEPLOY_PATHS_IGNORE)
  assert.match(yml, /fetch-depth: 0/)
  const gate = yml.indexOf('scripts/check-release-bump.mjs')
  assert.ok(gate > -1, 'deploy.yml runs the gate')
  assert.ok(gate < yml.indexOf('npm run build'), 'the gate runs before the build')
  assert.ok(gate < yml.indexOf('scp-action'), 'the gate runs before the upload')
})
