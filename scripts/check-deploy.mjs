#!/usr/bin/env node
// Deploy gate: a deploy is complete only when the live /api/version reports
// the sha that was pushed. Fetches <url>/api/version, compares
// release.git_sha with the expected sha, exits 0 on match, 1 on mismatch,
// 2 on usage / network error. With --wait the check polls until the sha
// appears or the time runs out, which covers the backend restart window;
// if the endpoint never answered during the wait, that is exit 2 (unknown),
// not 1 (known mismatch).
//
//   node scripts/check-deploy.mjs --url https://archbay.example --sha $(git rev-parse HEAD)
//   node scripts/check-deploy.mjs --url https://… --sha abc1234 --wait 120
//   DEPLOY_URL=https://… node scripts/check-deploy.mjs --sha abc1234
//
// Both shas may be short; they are compared on the shorter length (≥ 7).

function parseArgs(argv) {
  const out = { url: process.env.DEPLOY_URL || null, sha: null, wait: 0, interval: 5 }
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--url') out.url = argv[++i]
    else if (a === '--sha') out.sha = argv[++i]
    else if (a === '--wait') out.wait = numberArg(a, argv[++i])
    else if (a === '--interval') out.interval = numberArg(a, argv[++i])
    else if (a === '-h' || a === '--help') { usage(); process.exit(0) }
    else if (!a.startsWith('-') && !out.sha) out.sha = a
    else { console.error(`Unknown argument: ${a}`); usage(); process.exit(2) }
  }
  return out
}

function numberArg(flag, raw) {
  const n = Number(raw)
  if (raw === undefined || raw === '' || !Number.isFinite(n) || n < 0) {
    console.error(`${flag} needs a non-negative number of seconds, got "${raw ?? ''}"`)
    process.exit(2)
  }
  return n
}

function usage() {
  console.log('Usage: node scripts/check-deploy.mjs --url <base-url> --sha <git-sha> [--wait <seconds>] [--interval <seconds>]')
}

export function shaMatches(live, expected) {
  const a = String(live || '').trim().toLowerCase()
  const b = String(expected || '').trim().toLowerCase()
  if (!a || !b) return false
  const n = Math.min(a.length, b.length)
  if (n < 7) return false
  return a.slice(0, n) === b.slice(0, n)
}

export async function fetchVersion(base) {
  const url = base.replace(/\/+$/, '') + '/api/version'
  const res = await fetch(url, { headers: { Accept: 'application/json' }, signal: AbortSignal.timeout(10_000) })
  if (!res.ok) throw new Error(`${url} → HTTP ${res.status}`)
  const body = await res.json()
  return { url, release: body?.release ?? null }
}

const isMain = process.argv[1] && new URL(`file://${process.argv[1]}`).pathname.endsWith('check-deploy.mjs')
if (isMain) {
  const args = parseArgs(process.argv)
  if (!args.url || !args.sha) { usage(); process.exit(2) }
  if (!/^[0-9a-f]{7,40}$/i.test(args.sha)) { console.error(`--sha must be a 7–40 char hex git sha, got "${args.sha}"`); process.exit(2) }

  const deadline = Date.now() + args.wait * 1000
  let last = null
  let answered = false   // did /api/version ever respond during the wait?
  for (;;) {
    try {
      const { url, release } = await fetchVersion(args.url)
      answered = true
      const live = release?.git_sha || ''
      last = `live ${live || '(none)'} v${release?.version ?? '?'} from ${url}`
      if (shaMatches(live, args.sha)) {
        console.log(`deploy OK: ${last} matches ${args.sha}`)
        process.exit(0)
      }
    } catch (e) {
      last = `fetch failed: ${e.message}`
    }
    if (Date.now() >= deadline) break
    await new Promise(r => setTimeout(r, Math.max(1, args.interval) * 1000))
  }
  if (!answered) {
    console.error(`deploy check error: ${last}`)
    process.exit(2)
  }
  console.error(`deploy MISMATCH: expected ${args.sha}; ${last}`)
  process.exit(1)
}
