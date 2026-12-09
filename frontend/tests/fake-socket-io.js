// A stand-in for `socket.io-client` used only by tests/vite.chatpill.config.js.
// No transport: the browser check pushes server events itself through
// window.__hzFakeSocket.receive(event, payload), so an incoming chat line can
// be simulated without a Flask behind the dev server.
export function io() {
  const handlers = new Map()
  const socket = {
    connected: true,
    emitted: [],
    on(event, fn) { if (!handlers.has(event)) handlers.set(event, new Set()); handlers.get(event).add(fn); return socket },
    off(event, fn) { handlers.get(event)?.delete(fn); return socket },
    emit(event, ...args) { socket.emitted.push({ event, args }); return socket },
    disconnect() { socket.connected = false },
    receive(event, ...args) { handlers.get(event)?.forEach(fn => fn(...args)) },
  }
  window.__hzFakeSocket = socket
  return socket
}
export default { io }
