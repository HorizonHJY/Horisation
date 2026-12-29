import { test, after, afterEach } from 'node:test'
import assert from 'node:assert/strict'
import { isNativeApp, syncNativeStatusBar } from '../platform.js'

const originalWindow = globalThis.window
afterEach(() => {
  if (originalWindow === undefined) delete globalThis.window
  else globalThis.window = originalWindow
})

test('no window and ordinary browsers default to web', () => {
  delete globalThis.window
  assert.equal(isNativeApp(), false)
  globalThis.window = {}
  assert.equal(isNativeApp(), false)
  window.Capacitor = {}
  assert.equal(isNativeApp(), false)
})

test('only an explicit native platform result enables the App flag', () => {
  globalThis.window = { Capacitor: { isNativePlatform: () => true } }
  assert.equal(isNativeApp(), true)
  window.Capacitor.isNativePlatform = () => false
  assert.equal(isNativeApp(), false)
  window.Capacitor.isNativePlatform = () => 'true'
  assert.equal(isNativeApp(), false)
})

test('status bar style goes to the shell only inside the App', () => {
  delete globalThis.window
  assert.equal(syncNativeStatusBar(true), null)
  globalThis.window = { Capacitor: { isNativePlatform: () => false } }
  assert.equal(syncNativeStatusBar(true), null)

  const calls = []
  globalThis.window = { Capacitor: {
    isNativePlatform: () => true,
    nativePromise: (...args) => { calls.push(args); return Promise.reject(new Error('old shell')) },
  } }
  assert.equal(syncNativeStatusBar(true), 'DARK')
  assert.equal(syncNativeStatusBar(false), 'LIGHT')
  assert.deepEqual(calls, [
    ['SystemBars', 'setStyle', { style: 'DARK' }],
    ['SystemBars', 'setStyle', { style: 'LIGHT' }],
  ])

  // A shell without the bridge call, or one that throws, must not break the page.
  globalThis.window = { Capacitor: { isNativePlatform: () => true } }
  assert.equal(syncNativeStatusBar(true), 'DARK')
  window.Capacitor.nativePromise = () => { throw new Error('boom') }
  assert.equal(syncNativeStatusBar(true), null)
})

// Use the same Vite SSR rendering pattern as the component regression tests.
const { createServer } = await import('vite')
const { default: React } = await import('react')
const { renderToStaticMarkup } = await import('react-dom/server')
const { StaticRouter } = await import('react-router-dom/server.js')
const { fileURLToPath } = await import('node:url')
const root = fileURLToPath(new URL('../../../', import.meta.url))
const vite = await createServer({
  root, configFile: `${root}/vite.config.js`, appType: 'custom', logLevel: 'error',
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true, include: [] },
})
after(() => vite.close())
const { default: Sidebar } = await vite.ssrLoadModule('/src/components/Sidebar.jsx')
const { default: Profile } = await vite.ssrLoadModule('/src/pages/Profile.jsx')
const { LoadingProvider } = await vite.ssrLoadModule('/src/components/LoadingOverlay.jsx')
const { default: PushToggle } = await vite.ssrLoadModule('/src/components/PushToggle.jsx')
const { AuthContext, NotificationsContext } = await vite.ssrLoadModule('/src/App.jsx')
const { LangProvider } = await vite.ssrLoadModule('/src/i18n/index.jsx')
const { registerServiceWorker } = await vite.ssrLoadModule('/src/pwa/badgeClient.js')
const user = { username: 'horizon', role: 'horizon', role_info: { permissions: ['admin'] } }
const render = (Component, as = user, location = '/home') => renderToStaticMarkup(
  React.createElement(StaticRouter, { location },
    React.createElement(AuthContext.Provider, { value: { user: as } },
      React.createElement(NotificationsContext.Provider, { value: { badgeTotal: 0, marketNew: 0 } },
        React.createElement(LangProvider, { user: null }, React.createElement(Component)),
      ),
    ),
  ),
)

test('the admin links live in Settings, on the web only; the sidebar keeps member navigation', () => {
  const Settings = () => React.createElement(LoadingProvider, null, React.createElement(Profile))
  globalThis.window = { location: { hash: '' } }
  assert.ok(!render(Sidebar).includes('href="/admin'))
  assert.ok(render(Settings, user, '/profile#admin').includes('href="/admin/system"'))
  const member = render(Settings, { ...user, role_info: { permissions: ['read'] } }, '/profile#admin')
  assert.ok(!member.includes('data-tab="Admin"') && !member.includes('href="/admin'))
  window.Capacitor = { isNativePlatform: () => true }
  assert.ok(!render(Settings).includes('data-tab="Admin"'))
  const native = render(Sidebar)
  assert.ok(!native.includes('href="/admin'))
  for (const path of ['/home', '/market', '/friends', '/profile']) {
    assert.ok(native.includes(`href="${path}"`), `${path} stays visible`)
  }
})

test('native hides the web push toggle; browsers keep it', () => {
  globalThis.window = {}
  assert.ok(render(PushToggle).includes('id="enable-notifications"'))
  window.Capacitor = { isNativePlatform: () => true }
  assert.equal(render(PushToggle), '')
})

test('native never registers the web service worker; browsers still register it', async () => {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
  const calls = []
  const registration = { scope: '/' }
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: {
    serviceWorker: { register: async (...args) => { calls.push(args); return registration } },
  } })
  try {
    globalThis.window = { Capacitor: { isNativePlatform: () => true } }
    assert.equal(await registerServiceWorker(), null)
    assert.deepEqual(calls, [])
    window.Capacitor.isNativePlatform = () => false
    assert.equal(await registerServiceWorker(), registration)
    assert.deepEqual(calls, [['/sw.js', { scope: '/' }]])
  } finally {
    if (descriptor) Object.defineProperty(globalThis, 'navigator', descriptor)
    else delete globalThis.navigator
  }
})
