import { useEffect, useState } from 'react'

/** A running (or stopped) time. `ms` was true at `at` on this tab's own
 *  clock; the phone's wall clock is never compared with the server's.
 *  `down` counts towards zero. `children(ms)` renders it. `now` is the clock `at`
 *  was read from: performance.now() may stand still while a phone is locked. */
export default function Clock({ ms, at, running, down = false, every = 200, now = () => performance.now(), children }) {
  const [, tick] = useState(0)
  useEffect(() => {
    if (!running) return undefined
    const timer = setInterval(() => tick(n => n + 1), every)
    return () => clearInterval(timer)
  }, [running, every])
  const passed = running ? Math.max(0, now() - at) : 0
  return children(Math.max(0, down ? ms - passed : ms + passed))
}
