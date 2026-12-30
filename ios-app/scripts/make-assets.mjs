// Draws the App icon (1024, no transparency: App Store rule) and the launch
// image from the site's arch mark. Run from ios-app/ after changing the mark:
//   node scripts/make-assets.mjs
// Needs Playwright with Chromium on the machine; nothing in the app depends on it.
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import { dirname, resolve } from 'node:path'
import { copyFileSync } from 'node:fs'

// require() so a global install found through NODE_PATH works too.
const { chromium } = createRequire(import.meta.url)('playwright')
const assets = resolve(dirname(fileURLToPath(import.meta.url)), '../ios/App/App/Assets.xcassets')
const GREEN = '#304e42'
const ARCH = `
  <path d="M14 118 C14 118 14 34 80 16 C146 34 146 118 146 118 L128 118 C128 118 128 50 80 34 C32 50 32 118 32 118 Z" fill="${GREEN}"/>
  <path d="M48 118 C48 92 112 92 112 118 Z" fill="${GREEN}"/>`

const page = (size, bg, markWidth) => `<!doctype html><body style="margin:0;background:${bg}">
  <div style="width:${size}px;height:${size}px;display:flex;align-items:center;justify-content:center">
    <svg viewBox="10 12 140 110" width="${markWidth}" xmlns="http://www.w3.org/2000/svg">${ARCH}</svg>
  </div></body>`

const browser = await chromium.launch()
async function shot(size, bg, markWidth, out) {
  const p = await browser.newPage({ viewport: { width: size, height: size }, deviceScaleFactor: 1 })
  await p.setContent(page(size, bg, markWidth))
  await p.screenshot({ path: out, omitBackground: false })
  await p.close()
}
await shot(1024, '#f7f7f7', 760, resolve(assets, 'AppIcon.appiconset/AppIcon-512@2x.png'))
// One square launch image, centred and cropped to fill by the storyboard, so
// the mark stays small enough to survive the crop on a phone.
const splash = resolve(assets, 'Splash.imageset/splash-2732x2732.png')
await shot(2732, '#f7f5f0', 420, splash)
copyFileSync(splash, resolve(assets, 'Splash.imageset/splash-2732x2732-1.png'))
copyFileSync(splash, resolve(assets, 'Splash.imageset/splash-2732x2732-2.png'))
await browser.close()
