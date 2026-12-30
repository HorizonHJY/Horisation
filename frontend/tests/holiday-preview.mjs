// Records the holiday top bar as timed frames, to look at before a merge.
// Same environment as holiday-ui-check.mjs; writes to SHOT_DIR, one folder per
// recording. Put one together with:
//   ffmpeg -f concat -i <folder>/frames.txt -pix_fmt yuv420p out.mp4
//
// Env: HOLIDAY (default springFestival).
import fs from 'node:fs/promises'
import path from 'node:path'
import { ensureServer, mockApi, quietInit, launchBrowser, loadPlaywright, sleep } from './smoke-lib.mjs'

const holiday = process.env.HOLIDAY || 'springFestival'
const out = process.env.SHOT_DIR
if (!out) throw new Error('Set SHOT_DIR to a folder outside the repo')

const server = await ensureServer({ port: 5196 })
const browser = await launchBrowser((await loadPlaywright()).chromium)

// 700 is still the phone layout, with a long track. Long enough for two rounds.
for (const [width, theme, seconds] of [
  [390, 'light', 10], [390, 'dark', 6], [700, 'light', 40], [1440, 'light', 55], [1440, 'dark', 30],
]) {
  const context = await browser.newContext({ viewport: { width, height: 100 }, deviceScaleFactor: 2 })
  await mockApi(context)
  const page = await context.newPage()
  await quietInit(page, 'zh', theme)
  await page.goto(`${server.base}/home?holiday=${holiday}`, { waitUntil: 'networkidle' })
  await page.waitForSelector('.holiday-decor', { state: 'attached' })

  const dir = path.join(out, `${holiday}-${width}-${theme}`)
  await fs.mkdir(dir, { recursive: true })
  const cdp = await context.newCDPSession(page)
  const frames = []
  cdp.on('Page.screencastFrame', ({ data, metadata, sessionId }) => {
    frames.push({ data, at: metadata.timestamp })
    cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {})
  })
  await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92 })
  await sleep(seconds * 1000)
  await cdp.send('Page.stopScreencast')
  if (frames.length < 2) throw new Error(`No frames at ${width} ${theme}`)

  const name = (i) => `${String(i).padStart(5, '0')}.jpg`
  await Promise.all(frames.map((f, i) => fs.writeFile(path.join(dir, name(i)), f.data, 'base64')))
  await fs.writeFile(path.join(dir, 'frames.txt'), frames.slice(0, -1)
    .map((f, i) => `file ${name(i)}\nduration ${(frames[i + 1].at - f.at).toFixed(4)}\n`).join(''))
  const track = await page.evaluate(() => document.querySelector('.holiday-decor [data-phase]')?.clientWidth)
  console.log(`${path.basename(dir)}: ${frames.length} frames in ${seconds} s, track ${track} px`)
  await context.close()
}
await browser.close()
await server.stop()
