import React, { useEffect, useLayoutEffect, useRef } from 'react'
import { fitTeam } from './fit.js'

/**
 * Santa's sleigh in the top bar: sleigh on the left, reins running right to
 * two reindeer in line, the whole team facing right.
 *
 * It waits at the left of the free space, runs off to the right, comes back
 * in from the left and waits again. The run is a transform on one layer; the
 * track clips it, so it can never draw over the menu button or the controls
 * on the right. With "reduce motion" on it stays parked.
 *
 * Original artwork. The colours belong to the drawing, not to the theme.
 */

const REST_MS = 22000        // parked between runs
const FIRST_REST_MS = 6000   // the first run comes sooner, so a visit sees one
const ENTER_MS = 2600
const SPEED = 260            // px per second on the way out
const MIN_RUN_MS = 1800

function Deer({ x, lead }) {
  // Placed by the outer group; the inner one is free to be animated in CSS,
  // which would otherwise replace the placement.
  return (
    <g transform={`translate(${x} 0)`} className={lead ? 'xm-deer-slot xm-deer--lead' : 'xm-deer-slot'}>
    <g className="xm-deer">
      {/* far-side legs */}
      <g className="xm-leg xm-leg--rear xm-leg--far">
        <path d="M13.5 38 L12.4 48 L13.2 57" />
        <path className="xm-hoof" d="M12.2 56.4 h2.6 v2.4 h-3 z" />
      </g>
      <g className="xm-leg xm-leg--front xm-leg--far">
        <path d="M32.5 38 L33.4 48 L32.6 57" />
        <path className="xm-hoof" d="M31.6 56.4 h2.6 v2.4 h-3 z" />
      </g>
      {/* tail */}
      <path d="M7.6 30.4 C4.6 28.6 3.6 31.6 5.4 34.2 C6.4 33.2 7.4 32.2 8.4 31.6 Z" fill="#f4ece0" />
      {/* body */}
      <path
        d="M7 33.5 C7 27.6 13 25.6 21 26 C28 26.3 33 27 36.4 30.4 C38.6 33.6 37.6 39.4 33 41 C27 42.8 15 42.8 10.6 41 C8 39.8 7 37 7 33.5 Z"
        fill="url(#xm-fur)"
      />
      <path d="M11 39.6 C16 42.6 27 42.8 33 40.4 C28 43.6 15 43.8 11 39.6 Z" fill="#e3c8a2" opacity=".9" />
      {/* neck */}
      <path d="M29 28.4 C33 25 36 21 37.4 15.6 L44 18.4 C43.6 25 41 31.6 36.6 36.4 C33 36.6 30 33 29 28.4 Z" fill="url(#xm-fur)" />
      <path d="M38.6 24 C40.4 27 39.6 32 36.6 36.4 C40.4 33.4 42.6 28 43.4 22.4 Z" fill="#e3c8a2" opacity=".85" />
      {/* antlers: the far one first, paler */}
      <path className="xm-antler xm-antler--far" d="M41.6 12 C41.4 8 43.4 5.4 46.4 3.6 M42 8.4 L39.4 6.2 M43.8 5.6 L44 2.6" />
      <path className="xm-antler" d="M39.6 12.4 C38.4 8.4 39.4 5 41.6 2.2 M39.2 8.6 L36 6.8 M39.9 5.2 L37.6 2.6 M41 3.4 L44 2.4" />
      {/* ear */}
      <path d="M38.4 13.4 L34.6 10.4 L39.6 10.6 Z" fill="#8a5a31" />
      {/* head */}
      <path d="M37.6 13.6 C38.4 10.6 42.4 10 45.4 11.6 C48.4 13 51.4 14.6 52 17 C52.2 19 50 20.2 47.6 20 C43.6 20 39 19.4 37.6 16.6 Z" fill="url(#xm-fur)" />
      <path d="M46.4 16 C48.6 15.2 51.6 15.8 52 17.4 C52 19.2 50 20.2 47.6 20 C46 19.6 45.4 17.4 46.4 16 Z" fill="#ead6b6" />
      <ellipse cx="51.3" cy="16.9" rx="1.35" ry="1.15" fill="#2b1d14" />
      <circle cx="43.6" cy="14.4" r="1" fill="#2b1d14" />
      <circle cx="43.9" cy="14.1" r=".32" fill="#fff" />
      {/* harness */}
      <path d="M30.6 27.4 C33 30 34.6 33 35.6 36.6" stroke="#b3261e" strokeWidth="2.6" strokeLinecap="round" fill="none" />
      <path d="M30.9 27.6 C33.2 30.2 34.7 33 35.7 36.4" stroke="#f1c75b" strokeWidth=".55" strokeLinecap="round" fill="none" strokeDasharray=".1 1.7" />
      <circle className="xm-bell" cx="35.9" cy="38" r="1.75" fill="url(#xm-gold)" stroke="#8a6414" strokeWidth=".35" />
      <path d="M20 26 C19 31 19 37 20.4 42.2" stroke="#b3261e" strokeWidth="2.1" strokeLinecap="round" fill="none" />
      {/* near-side legs */}
      <g className="xm-leg xm-leg--rear">
        <path d="M11 38 L10 48 L10.8 57" />
        <path className="xm-hoof" d="M9.8 56.4 h2.6 v2.4 h-3 z" />
      </g>
      <g className="xm-leg xm-leg--front">
        <path d="M30 38 L31 48 L30.2 57" />
        <path className="xm-hoof" d="M29.2 56.4 h2.6 v2.4 h-3 z" />
      </g>
    </g>
    </g>
  )
}

function Team() {
  return (
    <svg className="xm-team__art" viewBox="0 0 244 62" focusable="false">
      <defs>
        <linearGradient id="xm-fur" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#b98250" />
          <stop offset="1" stopColor="#8a5a31" />
        </linearGradient>
        <linearGradient id="xm-red" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#d8382c" />
          <stop offset="1" stopColor="#9c1f1a" />
        </linearGradient>
        <linearGradient id="xm-gold" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#f7dc86" />
          <stop offset="1" stopColor="#c8962a" />
        </linearGradient>
        <linearGradient id="xm-sack" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#3f7a55" />
          <stop offset="1" stopColor="#24523a" />
        </linearGradient>
      </defs>

      {/* snow kicked up behind the runner, only while moving */}
      <g className="xm-spray">
        <circle cx="7" cy="57" r="1.6" />
        <circle cx="3" cy="54.5" r="1.1" />
        <circle cx="11" cy="59" r="1" />
      </g>

      <g className="xm-sleigh">
        {/* gift sack behind the seat */}
        <path d="M15 31 C9 20 17 9 27 12.4 C35 15 37 25 33 35 Z" fill="url(#xm-sack)" />
        <path d="M22 12.6 C20 9 23 6.6 26 8.6 C28.6 7 31 9.6 28.6 12.6 Z" fill="#2f6647" />
        <path d="M21.4 12.9 C24 14 27 14 29.2 12.9" stroke="#f1c75b" strokeWidth="1.1" strokeLinecap="round" fill="none" />
        <rect x="28.5" y="16.5" width="8" height="8" rx="1" fill="#f3efe6" transform="rotate(12 32.5 20.5)" />
        <path d="M31.2 16.6 L33.6 25 M28.4 21.4 L36.8 19.4" stroke="#b3261e" strokeWidth="1.2" fill="none" />

        {/* Santa */}
        <path d="M41 40 C38.6 28 43.6 20.4 51.6 20.4 C59.6 20.4 64.6 28 63.6 40 Z" fill="url(#xm-red)" />
        <path d="M41.4 32.6 H63.6 V36 H41.2 Z" fill="#231815" />
        <rect x="52" y="32" width="4.4" height="4.6" rx=".8" fill="none" stroke="url(#xm-gold)" strokeWidth="1.1" />
        <path d="M54.2 22 V32.4" stroke="#fbf7ef" strokeWidth="2.2" strokeLinecap="round" />
        {/* hat tail, blown back */}
        <path className="xm-hat-tail" d="M49 6.4 C44.6 2 39.6 4.6 38.4 10.4" stroke="url(#xm-red)" strokeWidth="3.4" strokeLinecap="round" fill="none" />
        <circle className="xm-hat-tail" cx="38.2" cy="11.6" r="2.5" fill="#fbf7ef" />
        {/* head */}
        <circle cx="53" cy="14" r="5.8" fill="#f3cba6" />
        <path d="M47 9.8 C47.6 2.6 57.6 1.8 59.8 9.4 Z" fill="url(#xm-red)" />
        <rect x="45.8" y="8.4" width="15" height="3.4" rx="1.7" fill="#fbf7ef" />
        <path d="M47.2 14.4 C46.4 21 50 25.6 54.4 25.4 C58.6 25.2 60.6 21 59.4 16.4 C57.4 18 54.4 17.6 53 16 C51 17.4 48.6 16.6 47.2 14.4 Z" fill="#fbf7ef" />
        <path d="M53 16 C54.4 15 57 15 59.4 16.4 C57.6 18.2 54.4 17.8 53 16 Z" fill="#eee6d8" />
        <circle cx="58.4" cy="14.6" r="1.25" fill="#e8a48c" />
        <circle cx="55.6" cy="12.8" r=".75" fill="#231815" />
        <circle cx="52" cy="15" r="1.1" fill="#f0a999" opacity=".7" />

        {/* sleigh body */}
        <path
          d="M11 31 C11 44 17 51 29 51 H71 C81 51 87 45 89 33 C89.6 29.6 92.4 28.6 94.4 30.4 C94 23.4 85.4 22.4 81.6 28.4 C79.6 34 75.6 37 67 37 H41 C36.6 37 34.6 27.6 28.6 23 C20.6 18 11 22.6 11 31 Z"
          fill="url(#xm-red)"
        />
        <path
          d="M11 31 C11 22.6 20.6 18 28.6 23 C34.6 27.6 36.6 37 41 37 H67 C75.6 37 79.6 34 81.6 28.4 C85.4 22.4 94 23.4 94.4 30.4"
          stroke="url(#xm-gold)" strokeWidth="1.5" strokeLinecap="round" fill="none"
        />
        <path d="M22 41 C28 37.6 33 44 27.6 46 C24.6 46.8 23.6 43.6 26 43 M44 44.4 H70" stroke="#f1c75b" strokeWidth="1" strokeLinecap="round" fill="none" opacity=".9" />
        <path d="M14 34 C15 42 19 47.6 27 49" stroke="#fff" strokeWidth="1" strokeLinecap="round" fill="none" opacity=".22" />
        {/* arm and mitten, over the body */}
        <path d="M54 26 C59 27 64 28.4 69 30.4" stroke="url(#xm-red)" strokeWidth="4.6" strokeLinecap="round" fill="none" />
        <path d="M66.8 28 L68.4 32.6" stroke="#fbf7ef" strokeWidth="2.2" strokeLinecap="round" />
        <circle cx="71" cy="30.8" r="2.5" fill="#24523a" />
        {/* runner */}
        <path d="M25 51 V57.6 M63 51 V57.6" stroke="#b78a2b" strokeWidth="2" />
        <path d="M8.6 51.4 C3 51.4 3 58.6 9.6 58.6 H79 C88.6 58.6 93.6 52 92.6 45.6" stroke="url(#xm-gold)" strokeWidth="2.3" strokeLinecap="round" fill="none" />
      </g>

      {/* shaft and traces */}
      <path d="M90 41 C100 40 108 38.6 118 37.4" stroke="#6b4a2c" strokeWidth="1.3" strokeLinecap="round" fill="none" />
      <path className="xm-trace" d="M140 37 C156 39.4 176 39.4 205 37" stroke="#6b4a2c" strokeWidth="1.1" strokeLinecap="round" fill="none" />

      {/* reins: from the mitten to each harness */}
      <g className="xm-reins" fill="none" strokeLinecap="round">
        <path className="xm-rein xm-rein--lead" d="M72 30 C104 20.4 168 22 217 29.4" stroke="#4a2f1b" strokeWidth=".9" />
        <path className="xm-rein" d="M72 30.6 C92 35.6 118 33 139.4 29.4" stroke="#4a2f1b" strokeWidth="1" />
        <circle cx="96" cy="33.6" r="1.1" fill="url(#xm-gold)" />
        <circle cx="116" cy="33" r="1.1" fill="url(#xm-gold)" />
      </g>

      <Deer x={108} />
      <Deer x={186} lead />
    </svg>
  )
}

export default function Sleigh() {
  const trackRef = useRef(null)
  const laneRef = useRef(null)

  // Size the team to the space between the menu button and the controls.
  useLayoutEffect(() => {
    const track = trackRef.current
    if (!track) return undefined
    const fit = () => {
      const phone = window.matchMedia('(max-width: 767.98px)').matches
      const { deer, height } = fitTeam(track.clientWidth, phone)
      track.dataset.deer = String(deer)
      track.style.setProperty('--xm-h', `${height}px`)
    }
    fit()
    if (typeof ResizeObserver === 'undefined') return undefined
    const observer = new ResizeObserver(fit)
    observer.observe(track)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const track = trackRef.current
    const lane = laneRef.current
    if (!track || !lane || !window.matchMedia) return undefined
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)')
    let stopped = false
    let timer = null

    const wait = (ms) => new Promise((resolve) => { timer = setTimeout(resolve, ms) })
    const park = () => {
      lane.style.transition = 'none'
      lane.style.transform = 'translate3d(0, 0, 0)'
      track.dataset.phase = 'rest'
    }
    const whileHidden = async () => {
      while (!stopped && document.hidden) await wait(1000)
    }

    async function runOut() {
      const distance = track.clientWidth
      const ms = Math.max(MIN_RUN_MS, (distance / SPEED) * 1000)
      track.dataset.phase = 'run'
      lane.style.transition = `transform ${ms}ms cubic-bezier(.5, 0, .85, .55)`
      lane.style.transform = `translate3d(${distance}px, 0, 0)`
      await wait(ms)
    }
    async function comeIn() {
      const team = lane.firstElementChild
      const width = team ? team.getBoundingClientRect().width + 24 : 260
      lane.style.transition = 'none'
      lane.style.transform = `translate3d(${-width}px, 0, 0)`
      void lane.offsetWidth                       // apply the jump before easing in
      track.dataset.phase = 'enter'
      lane.style.transition = `transform ${ENTER_MS}ms cubic-bezier(.15, .7, .3, 1)`
      lane.style.transform = 'translate3d(0, 0, 0)'
      await wait(ENTER_MS)
    }

    async function loop() {
      let rest = FIRST_REST_MS
      while (!stopped) {
        track.dataset.phase = 'rest'
        await wait(rest)
        rest = REST_MS
        await whileHidden()
        if (stopped) break
        await runOut()
        if (stopped) break
        await comeIn()
      }
    }

    const start = () => {
      stopped = true
      clearTimeout(timer)
      park()
      if (reduce.matches) return
      stopped = false
      loop()
    }
    start()
    reduce.addEventListener?.('change', start)
    return () => {
      stopped = true
      clearTimeout(timer)
      reduce.removeEventListener?.('change', start)
    }
  }, [])

  return (
    <div className="xm-track" ref={trackRef} data-phase="rest">
      <div className="xm-lane" ref={laneRef}>
        <div className="xm-team"><Team /></div>
      </div>
    </div>
  )
}
