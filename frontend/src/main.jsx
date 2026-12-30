import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App.jsx'
import ErrorBoundary from './components/ErrorBoundary.jsx'
import './index.css'
import './tarot-night.css'
import { registerServiceWorker } from './pwa/badgeClient'

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    {/* A render error anywhere in the routed app shows a readable fallback
        instead of a blank page; see components/ErrorBoundary.jsx. */}
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </React.StrictMode>
)

// PWA: register the SW once the page is idle so it never blocks first paint.
if (typeof window !== 'undefined') {
  const start = () => { registerServiceWorker() }
  if ('requestIdleCallback' in window) window.requestIdleCallback(start, { timeout: 2000 })
  else window.addEventListener('load', start, { once: true })
}
