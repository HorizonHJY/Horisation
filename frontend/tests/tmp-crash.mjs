import { ensureServer, launchBrowser, loadPlaywright, mockApi, quietInit, sleep } from './smoke-lib.mjs'
const { chromium } = await loadPlaywright()
const server = await ensureServer()
const noop = {
  none: () => {},
  shadow: () => Object.defineProperty(CanvasRenderingContext2D.prototype, 'shadowBlur', { set() {}, get: () => 0 }),
  draw: () => { CanvasRenderingContext2D.prototype.drawImage = () => {} },
  transform: () => { CanvasRenderingContext2D.prototype.transform = () => {} },
  smoothing: () => Object.defineProperty(CanvasRenderingContext2D.prototype, 'imageSmoothingQuality', { set() {} }),
}
const run = async (name, opt, off = 'none') => {
  const browser = await launchBrowser(chromium)
  const c = await browser.newContext(opt); await mockApi(c)
  const p = await c.newPage(); await quietInit(p, 'en'); await p.addInitScript(noop[off])
  let crashed = false; p.on('crash', () => { crashed = true })
  await p.goto(server.base + '/tarot', { waitUntil: 'commit' }).catch(() => {})
  const t = Date.now(); while (!crashed && Date.now() - t < 5000) await sleep(50)
  console.log('RESULT', name, off, crashed ? `CRASH after ${Date.now() - t} ms` : 'ok')
  await browser.close()
}
const v = (w, h, dpr, m) => ({ viewport: { width: w, height: h }, deviceScaleFactor: dpr, isMobile: m, hasTouch: m })
await run('390x1', v(390, 844, 1, false))
await run('390x3', v(390, 844, 3, false))
await run('390x1m', v(390, 844, 1, true))
await run('390x3m', v(390, 844, 3, true))
await run('1440x2', v(1440, 900, 2, false))
for (const off of ['shadow', 'draw', 'transform', 'smoothing']) await run('390x1', v(390, 844, 1, false), off)
process.exit(0)
