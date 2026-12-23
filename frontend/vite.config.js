import { readFileSync } from 'node:fs'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// package.json's version, shown on Settings → System Settings.
const { version } = JSON.parse(readFileSync(new URL('./package.json', import.meta.url), 'utf8'))

export default defineConfig({
  plugins: [react()],
  define: {
    __APP_VERSION__: JSON.stringify(version),
  },
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:5000',
        changeOrigin: true,
      },
      '/socket.io': {
        target: 'http://127.0.0.1:5000',
        changeOrigin: true,
        ws: true,
      },
    }
  },
  build: {
    outDir: 'dist',
    // Vite 5's default floor, pinned: Vite 8's own default needs iOS / Safari
    // 16.4, which would shut out older iPhones. Applies to JS and CSS.
    target: ['es2020', 'edge88', 'firefox78', 'chrome87', 'safari14'],
  }
})
