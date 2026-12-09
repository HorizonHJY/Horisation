// Vite config for tests/chat-new-pill-check.mjs: the project config with
// `socket.io-client` swapped for tests/fake-socket-io.js, so the check can
// push `chat_message` events into the page without a backend.
//   npx vite --config tests/vite.chatpill.config.js --host 127.0.0.1 --port 5189
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import base from '../vite.config.js'

const here = path.dirname(fileURLToPath(import.meta.url))

export default {
  ...base,
  resolve: {
    ...(base.resolve || {}),
    alias: {
      ...((base.resolve && base.resolve.alias) || {}),
      'socket.io-client': path.join(here, 'fake-socket-io.js'),
    },
  },
}
