import React, { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { layoutFestival, lionPose, LIFT } from './layout.js'

/**
 * The Spring Festival top bar: a lion dance hopping along a row of
 * plum-blossom posts with a little string of firecrackers bouncing after it,
 * two lanterns, and a string of firecrackers going off at each end.
 *
 * Everything is inside the free space between the menu button and the
 * controls, and clipped to it. With "reduce motion" on nothing moves.
 * Original artwork; the colours belong to the drawings.
 */

const HOP_MS = 430
const LAND_MS = 170
const TURN_REST_MS = 2600     // at the far end, before coming back
const REST_MS = 20000         // at home between trips
const FIRST_REST_MS = 4000

function Lion() {
  return (
    <svg className="sf-lion__art" viewBox="0 0 72 44" focusable="false">
      <defs>
        <linearGradient id="sf-red" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#e2402f" />
          <stop offset="1" stopColor="#a81d17" />
        </linearGradient>
        <linearGradient id="sf-gold" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#fbe08a" />
          <stop offset="1" stopColor="#d49a22" />
        </linearGradient>
        <radialGradient id="sf-head" cx=".4" cy=".3" r=".8">
          <stop offset="0" stopColor="#f0503c" />
          <stop offset="1" stopColor="#a81d17" />
        </radialGradient>
      </defs>

      {/* the firecrackers that chase it */}
      <g className="sf-chaser">
        <path d="M6 24 C2 27 -3 28 -7 31 C-10 33 -13 32 -16 34" stroke="#7a5a2a" strokeWidth=".7" fill="none" />
        <g>
          <rect x="-4.6" y="26.6" width="3.4" height="7.6" rx=".9" fill="url(#sf-red)" transform="rotate(18 -2.9 30.4)" />
          <rect x="-10.6" y="29.4" width="3.4" height="7.6" rx=".9" fill="url(#sf-red)" transform="rotate(-14 -8.9 33.2)" />
          <rect x="-16.4" y="31" width="3.4" height="7.6" rx=".9" fill="url(#sf-red)" transform="rotate(22 -14.7 34.8)" />
          <path d="M-4.4 28.6 l3.2 1 M-10.4 31.4 l3.3 -.8 M-16.2 33 l3.2 1.3" stroke="#fbe08a" strokeWidth=".9" />
        </g>
        <path className="sf-chaser__spark" d="M-19 38 l1.2 2.8 3 .4 -2.3 1.9 .7 2.9 -2.6 -1.6 -2.6 1.6 .7 -2.9 -2.3 -1.9 3 -.4 z" fill="#ffd257" stroke="#f08a1c" strokeWidth=".4" />
      </g>

      {/* dancers' legs */}
      <g className="sf-leg sf-leg--rear">
        <path d="M17 29 V40 M22 29 V40" stroke="#f2b632" strokeWidth="3.3" strokeLinecap="round" />
        <path d="M17 33.4 V35.6 M22 33.4 V35.6" stroke="#b3261e" strokeWidth="3.3" />
        <path d="M15.2 39.6 h3.6 M20.2 39.6 h3.6" stroke="#fff7e6" strokeWidth="1.8" strokeLinecap="round" />
        <path d="M15.4 42.6 h4.6 M20.4 42.6 h4.6" stroke="#241a16" strokeWidth="2.4" strokeLinecap="round" />
      </g>
      <g className="sf-leg sf-leg--front">
        <path d="M50 29 V40 M55 29 V40" stroke="#f2b632" strokeWidth="3.3" strokeLinecap="round" />
        <path d="M50 33.4 V35.6 M55 33.4 V35.6" stroke="#b3261e" strokeWidth="3.3" />
        <path d="M48.2 39.6 h3.6 M53.2 39.6 h3.6" stroke="#fff7e6" strokeWidth="1.8" strokeLinecap="round" />
        <path d="M48.4 42.6 h4.6 M53.4 42.6 h4.6" stroke="#241a16" strokeWidth="2.4" strokeLinecap="round" />
      </g>

      {/* tail */}
      <path className="sf-tail" d="M10.4 19 C4.4 18.6 2 12 5.6 7.4 C5.6 11.4 7.6 13.6 11.6 15 Z" fill="url(#sf-gold)" stroke="#b07a14" strokeWidth=".4" />

      {/* the cloth body */}
      <path
        d="M8 21 C9.6 12.6 21 9.4 33 10.6 C40 11.4 45 13.6 47.6 18 L48 31.4 C45 33.6 43 30.4 40.4 32.4 C37.8 34.4 35.4 30.4 32.8 32.4 C30.2 34.4 27.8 30.4 25.2 32.4 C22.6 34.4 20.2 30.4 17.6 32.4 C15 34.4 12.6 30.6 10.4 32 C8.4 28.4 7.4 24.6 8 21 Z"
        fill="url(#sf-red)"
      />
      <path
        d="M10.4 32 C12.6 30.6 15 34.4 17.6 32.4 C20.2 30.4 22.6 34.4 25.2 32.4 C27.8 30.4 30.2 34.4 32.8 32.4 C35.4 30.4 37.8 34.4 40.4 32.4 C43 30.4 45 33.6 48 31.4"
        stroke="#fff7e6" strokeWidth="1.7" strokeLinecap="round" fill="none"
      />
      <path d="M13 19 q3 3.4 6 0 M21 17.6 q3 3.4 6 0 M29 17.4 q3 3.4 6 0 M37 18.6 q3 3.4 6 0 M17 24.6 q3 3.4 6 0 M25 24 q3 3.4 6 0 M33 24.2 q3 3.4 6 0"
        stroke="url(#sf-gold)" strokeWidth="1.05" strokeLinecap="round" fill="none" />
      <path d="M10 15.6 C18 9.6 32 8 46 13.6" stroke="#fff7e6" strokeWidth="2.7" strokeLinecap="round" strokeDasharray=".1 3.3" fill="none" />

      {/* the head */}
      <g className="sf-head">
        <path d="M43.4 8.6 C40.4 4.6 42 1.4 46.6 2.6 C46.6 5 47 6.6 48.4 8 Z" fill="url(#sf-gold)" stroke="#b07a14" strokeWidth=".4" />
        <path d="M42 16.6 C42 8 49 2.6 57 3.4 C65 4.2 70.4 10.6 69.6 18 C69 24 65 27.4 60 28 C50 29 42 25 42 16.6 Z" fill="url(#sf-head)" />
        <path d="M53.4 5 C53.6 1.2 57.4 .6 58.6 4.6 Z" fill="url(#sf-gold)" stroke="#b07a14" strokeWidth=".4" />
        <path d="M43.6 13 C46 6.4 53 3 60 4.6 C64 5.6 67 8 68.6 11.6" stroke="#fff7e6" strokeWidth="2.5" strokeLinecap="round" strokeDasharray=".1 3" fill="none" />
        <circle cx="50" cy="11.6" r="1.9" fill="url(#sf-gold)" stroke="#b07a14" strokeWidth=".35" />
        {/* eye */}
        <path d="M54.2 11 C56.6 8 61.6 8 64.2 11" stroke="url(#sf-gold)" strokeWidth="1.7" strokeLinecap="round" fill="none" />
        <ellipse cx="59.4" cy="14.6" rx="3.9" ry="4.2" fill="#fffdf6" stroke="#241a16" strokeWidth=".5" />
        <circle className="sf-pupil" cx="60.6" cy="15.2" r="2" fill="#241a16" />
        <circle cx="61.3" cy="14.4" r=".65" fill="#fff" />
        <path d="M46.6 19 c1.6 -3.2 6 -2.4 5.4 .8 c-.5 2 -3 1.6 -3 -.1" stroke="url(#sf-gold)" strokeWidth="1" strokeLinecap="round" fill="none" />
        {/* nose */}
        <circle cx="68" cy="18.4" r="2.7" fill="#3f9e6a" stroke="#256b47" strokeWidth=".4" />
        <circle cx="67.2" cy="17.5" r=".8" fill="#bfe9cf" />
        {/* jaw and beard */}
        <g className="sf-jaw">
          <path d="M50 24.6 C56 27 63.6 26 69 21.6 C70 27 65.6 32 58.6 32 C53.6 32 50.4 28.8 50 24.6 Z" fill="#8f1a14" />
          <path d="M53 26.2 C57 27.6 62.6 27 66.6 24.6" stroke="#fffdf6" strokeWidth="1.5" strokeLinecap="round" strokeDasharray="1.2 1.5" fill="none" />
          <path d="M52.4 31 C55.4 36.4 62 36.4 65.6 30" stroke="#fff7e6" strokeWidth="3.1" strokeLinecap="round" strokeDasharray=".1 2.7" fill="none" />
        </g>
      </g>
    </svg>
  )
}

function Post({ x, h, w }) {
  // A wooden post with a red plum-blossom top.
  return (
    <svg className="sf-post" style={{ left: x - w / 2, width: w, height: h + 3 }} viewBox={`0 0 ${w} ${h + 3}`} focusable="false">
      <rect x={w * 0.14} y="2.4" width={w * 0.72} height={h + 1} fill="url(#sf-wood)" />
      <rect x={w * 0.14} y="2.4" width={w * 0.2} height={h + 1} fill="#fff" opacity=".14" />
      <ellipse cx={w / 2} cy="2.6" rx={w * 0.46} ry="2.3" fill="#c5302a" stroke="#f2c14e" strokeWidth=".7" />
      <circle cx={w / 2} cy="2.6" r=".8" fill="#f9dd87" />
    </svg>
  )
}

function Lantern({ x, w }) {
  return (
    <div className="sf-lantern" style={{ left: x, width: w }}>
      <svg viewBox="0 0 24 40" focusable="false">
        <path d="M12 0 V6" stroke="#b07a14" strokeWidth="1" />
        <rect x="8" y="5.4" width="8" height="2.8" rx="1" fill="url(#sf-gold2)" />
        <ellipse cx="12" cy="17" rx="10.4" ry="9.4" fill="url(#sf-lantern)" />
        <path d="M12 7.8 V26.2 M7.4 8.8 C4.4 14 4.4 20 7.4 25.2 M16.6 8.8 C19.6 14 19.6 20 16.6 25.2" stroke="#f6cf63" strokeWidth=".8" fill="none" opacity=".85" />
        <path d="M5 11.6 C7 9.6 9 8.8 10.4 8.6" stroke="#fff" strokeWidth="1.3" strokeLinecap="round" fill="none" opacity=".35" />
        <rect x="8" y="25.6" width="8" height="2.6" rx="1" fill="url(#sf-gold2)" />
        <path d="M12 28 V31" stroke="#b07a14" strokeWidth="1" />
        <circle cx="12" cy="31.6" r="1.3" fill="url(#sf-gold2)" />
        <path d="M10.4 32.6 V39 M12 32.8 V40 M13.6 32.6 V39" stroke="#d8382c" strokeWidth=".9" strokeLinecap="round" />
      </svg>
    </div>
  )
}

function Crackers({ side, w }) {
  // A hanging string. The bursts are separate elements so they can flash on
  // the compositor without repainting the string.
  return (
    <div className={`sf-crackers sf-crackers--${side}`} style={{ width: w }}>
      <svg viewBox="0 0 14 46" focusable="false">
        <path d="M7 0 V40" stroke="#7a5a2a" strokeWidth=".8" />
        <path d="M4 1.4 h6 l-1.2 2.6 h-3.6 z" fill="url(#sf-gold2)" />
        {[6, 12, 18, 24, 30, 36].map((y, i) => (
          <g key={y} transform={`rotate(${i % 2 ? 24 : -24} 7 ${y})`}>
            <rect x={i % 2 ? 7.4 : 1.4} y={y - 1.4} width="5.2" height="3.4" rx=".9" fill="url(#sf-lantern)" />
            <path d={`M${i % 2 ? 8.6 : 2.6} ${y - 1.4} v3.4 M${i % 2 ? 11.4 : 5.4} ${y - 1.4} v3.4`} stroke="#f6cf63" strokeWidth=".7" />
          </g>
        ))}
        <rect x="5" y="38.6" width="4" height="6" rx="1" fill="url(#sf-lantern)" />
        <path d="M5 40.4 h4 M5 42.8 h4" stroke="#f6cf63" strokeWidth=".7" />
      </svg>
      <i className="sf-pop sf-pop--1" />
      <i className="sf-pop sf-pop--2" />
      <i className="sf-pop sf-pop--3" />
    </div>
  )
}

export default function LionDance() {
  const trackRef = useRef(null)
  const lionRef = useRef(null)
  const flipRef = useRef(null)
  const arcRef = useRef(null)
  const [layout, setLayout] = useState({ mode: 'none' })

  // Lay the scene out for the space between the menu button and the controls.
  useLayoutEffect(() => {
    const track = trackRef.current
    if (!track) return undefined
    let last = -1
    const fit = () => {
      const width = track.clientWidth
      if (width === last) return
      last = width
      setLayout(layoutFestival(width, window.matchMedia('(max-width: 767.98px)').matches))
    }
    fit()
    if (typeof ResizeObserver === 'undefined') return undefined
    const observer = new ResizeObserver(fit)
    observer.observe(track)
    return () => observer.disconnect()
  }, [])

  const count = layout.mode === 'none' ? 0 : layout.posts.length

  useEffect(() => {
    const lion = lionRef.current
    const flip = flipRef.current
    const arc = arcRef.current
    const track = trackRef.current
    if (!lion || !flip || !arc || !track || count < 2 || !window.matchMedia) return undefined
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)')
    let stopped = false
    let timer = null
    let jump = null
    const wait = (ms) => new Promise((resolve) => { timer = setTimeout(resolve, ms) })

    const stand = (i, animate) => {
      const { x, y, tilt } = lionPose(layout, i)
      lion.style.transition = animate ? `transform ${HOP_MS}ms cubic-bezier(.4, 0, .5, 1)` : 'none'
      lion.style.transform = `translate3d(${x}px, ${-y}px, 0) rotate(${tilt}deg)`
    }
    const face = (dir) => { flip.style.transform = dir < 0 ? 'scaleX(-1)' : 'none' }

    async function hopTo(i) {
      track.dataset.phase = 'hop'
      stand(i, true)
      const lift = LIFT * layout.scale
      jump = arc.animate?.(
        [{ transform: 'translateY(0)' }, { transform: `translateY(${-lift}px)`, offset: 0.45 }, { transform: 'translateY(0)' }],
        { duration: HOP_MS, easing: 'ease-in-out' },
      ) || null
      await wait(HOP_MS)
      track.dataset.phase = 'land'
      await wait(LAND_MS)
    }

    async function loop() {
      const last = count - 2
      let rest = FIRST_REST_MS
      while (!stopped) {
        track.dataset.phase = 'rest'
        await wait(rest)
        rest = REST_MS
        while (!stopped && document.hidden) await wait(1000)
        for (let i = 1; i <= last && !stopped; i++) await hopTo(i)
        if (stopped) break
        track.dataset.phase = 'greet'
        await wait(TURN_REST_MS)
        if (stopped) break
        face(-1)
        for (let i = last - 1; i >= 0 && !stopped; i--) await hopTo(i)
        if (stopped) break
        face(1)
      }
    }

    const start = () => {
      stopped = true
      clearTimeout(timer)
      jump?.cancel()
      stand(0, false)
      face(1)
      track.dataset.phase = 'rest'
      if (reduce.matches) return
      stopped = false
      loop()
    }
    start()
    reduce.addEventListener?.('change', start)
    return () => {
      stopped = true
      clearTimeout(timer)
      jump?.cancel()
      reduce.removeEventListener?.('change', start)
    }
  }, [layout, count])

  const shown = layout.mode !== 'none'
  const postW = shown ? Math.max(6, layout.spacing * 0.5) : 0

  return (
    <div className="sf-track" ref={trackRef} data-phase="rest" data-mode={layout.mode}>
      {shown && (
        <>
          {/* shared paints for the small drawings */}
          <svg className="sf-defs" width="0" height="0" focusable="false">
            <defs>
              <linearGradient id="sf-wood" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0" stopColor="#9a6a3c" />
                <stop offset="1" stopColor="#6e4826" />
              </linearGradient>
              <linearGradient id="sf-gold2" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor="#fbe08a" />
                <stop offset="1" stopColor="#d49a22" />
              </linearGradient>
              <radialGradient id="sf-lantern" cx=".38" cy=".3" r=".85">
                <stop offset="0" stopColor="#f25a45" />
                <stop offset="1" stopColor="#b01f18" />
              </radialGradient>
            </defs>
          </svg>
          <Crackers side="left" w={layout.crackerW} />
          <Crackers side="right" w={layout.crackerW} />
          {layout.lanterns.map((x, i) => <Lantern key={i} x={x} w={layout.lanternW} />)}
          {layout.posts.map((p, i) => <Post key={i} x={p.x} h={p.h} w={postW} />)}
          <div className="sf-lion" ref={lionRef} style={{ width: layout.lion.w, height: layout.lion.h }}>
            <div className="sf-lion__flip" ref={flipRef}>
              <div className="sf-lion__arc" ref={arcRef}><Lion /></div>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
