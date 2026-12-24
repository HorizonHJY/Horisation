// Run via `npm test` (from frontend/). Each case builds a throwaway git
// repository, so the gate is tested against real history, not a mock.
import { test, after } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import {
  checkReleaseBump, report, isDeployable, isTagged, compareVersions, DEPLOY_PATHS_IGNORE, SKIP_TAG,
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
  assert.equal(checkReleaseBump(r.dir).reason, 'nothing-deployable')
  r.commit('feat: real change', { 'app.py': 'a = 3\n' })
  const result = checkReleaseBump(r.dir)
  assert.equal(result.ok, false)
  assert.deepEqual(result.offenders.map(o => o.subject), ['feat: real change'])
})

test('a message that only mentions the tag is not exempt', () => {
  const r = repo()
  r.commit(`feat: gate\n\nThe deploy refuses unreleased code unless the\ncommit says ${SKIP_TAG}.`, { 'app.py': 'a = 5\n' })
  assert.equal(checkReleaseBump(r.dir).ok, false)
  assert.equal(isTagged(`x\n\n${SKIP_TAG}`), true)
  assert.equal(isTagged(`x\r\n\r\n  ${SKIP_TAG}  \r\n`), true)
  assert.equal(isTagged(`docs: log ${SKIP_TAG}`), false)
  assert.equal(isTagged(`says ${SKIP_TAG}.`), false)
  assert.equal(isTagged(''), false)
})

test('a tagged commit on top does not clear an earlier unreleased one', () => {
  const r = repo()
  r.commit('feat: unreleased', { 'app.py': 'a = 6\n' })
  r.commit(`chore: tests only\n\n${SKIP_TAG}`, { 'tests/t.py': 'x = 1\n' })
  const plain = checkReleaseBump(r.dir)
  assert.equal(plain.ok, false)
  assert.deepEqual(plain.offenders.map(o => o.subject), ['feat: unreleased'])

  r.git('checkout', '-q', '-b', 'topic')
  r.commit('chore: more tooling', { 'scripts/tool.mjs': '1\n' })
  r.git('checkout', '-q', 'main')
  r.git('merge', '-q', '--no-ff', 'topic', '-m', `Merge topic\n\n${SKIP_TAG}`)
  const merged = checkReleaseBump(r.dir)
  assert.equal(merged.ok, false)
  assert.deepEqual(merged.offenders.map(o => o.subject), ['feat: unreleased'])
})

test('a tagged merge covers what it brought in, and stays covered on later pushes', () => {
  const r = repo()
  r.git('checkout', '-q', '-b', 'topic')
  r.commit('chore: ci tooling', { 'scripts/tool.mjs': '1\n' })
  r.git('checkout', '-q', 'main')
  r.git('merge', '-q', '--no-ff', 'topic', '-m', `Merge topic\n\n${SKIP_TAG}`)
  assert.equal(checkReleaseBump(r.dir).ok, true)
  assert.equal(checkReleaseBump(r.dir).reason, 'nothing-deployable')
  r.commit('docs: note', { 'Doc/log.md': '# log\n' })
  assert.equal(checkReleaseBump(r.dir).ok, true)
})

test('a tagged sync merge inside a topic does not clear what main was waiting to release', () => {
  const r = repo()
  r.git('checkout', '-q', '-b', 'topic')
  r.commit(`chore: tooling\n\n${SKIP_TAG}`, { 'scripts/tool.mjs': '1\n' })
  r.git('checkout', '-q', 'main')
  r.commit('feat: unreleased on main', { 'app.py': 'a = 10\n' })
  r.git('checkout', '-q', 'topic')
  r.git('merge', '-q', '--no-ff', 'main', '-m', `Merge main into topic\n\n${SKIP_TAG}`)
  r.git('checkout', '-q', 'main')
  r.git('merge', '-q', '--no-ff', 'topic', '-m', 'Merge pull request #2')
  const result = checkReleaseBump(r.dir)
  assert.equal(result.ok, false)
  assert.deepEqual(result.offenders.map(o => o.subject), ['feat: unreleased on main'])
})

test('code changed by hand inside a merge commit is seen', () => {
  const r = repo()
  r.git('checkout', '-q', '-b', 'topic')
  r.commit('docs: on a branch', { 'Doc/a.md': 'a\n' })
  r.git('checkout', '-q', 'main')
  r.commit('docs: on main', { 'Doc/b.md': 'b\n' })
  r.git('merge', '-q', '--no-ff', '--no-commit', 'topic')
  r.commit('Merge topic', { 'app.py': 'a = 7\n' })
  const result = checkReleaseBump(r.dir)
  assert.equal(result.ok, false)
  assert.deepEqual(result.offenders.map(o => o.files), [['app.py']])
})

test('a docs file with a non-ASCII name is still a docs file', () => {
  const r = repo()
  r.git('config', 'core.quotepath', 'true')
  r.commit('docs: notes', { ['Doc/' + String.fromCharCode(0x8bf4, 0x660e) + '.md']: 'x\n' })
  assert.equal(checkReleaseBump(r.dir).ok, true)
})

test('going back to an older version number is not a bump', () => {
  const r = repo()
  r.commit('chore(release): 1.0.77', { 'release.json': r.release('1.0.77'), 'app.py': 'a = 8\n' })
  assert.equal(checkReleaseBump(r.dir).ok, true)
  r.commit('revert the release', { 'release.json': r.release('1.0.76'), 'app.py': 'a = 1\n' })
  assert.equal(checkReleaseBump(r.dir).ok, false)
  assert.equal(compareVersions('1.0.77', '1.0.76'), 1)
  assert.equal(compareVersions('1.1.00', '1.0.99'), 1)
  assert.equal(compareVersions('1.0.76', '1.0.76'), 0)
  assert.equal(compareVersions('1.0.9', '1.0.10'), -1)
  assert.equal(compareVersions('1.0.76', null), 1)
})

test('a shallow clone is refused, not read as freshly bumped', () => {
  const r = repo()
  r.commit('feat: unreleased', { 'app.py': 'a = 9\n' })
  const shallow = mkdtempSync(join(tmpdir(), 'release-gate-shallow-'))
  made.push(shallow)
  execFileSync('git', ['clone', '-q', '--depth', '1', pathToFileURL(r.dir).href, shallow], { env: ENV })
  assert.throws(() => checkReleaseBump(shallow), /shallow/)
  const run = spawnSync(process.execPath, [SCRIPT, '--repo', shallow], { env: ENV, encoding: 'utf-8' })
  assert.equal(run.status, 2)
  assert.match(run.stderr, /fetch-depth: 0/)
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
