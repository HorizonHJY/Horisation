// Vite config for the browser checks: the project config with the API proxy
// pointed at a Flask started on another port (macOS holds 5000 for AirPlay).
//   API_PORT=5100 npx vite --config tests/vite.check.config.js --host 127.0.0.1 --port 5187
import base from '../vite.config.js'

const port = process.env.API_PORT || '5000'
const target = `http://127.0.0.1:${port}`

export default {
  ...base,
  server: {
    ...base.server,
    proxy: Object.fromEntries(Object.entries(base.server.proxy).map(([k, v]) => [k, { ...v, target }])),
  },
}
