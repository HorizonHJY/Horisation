import React, { useLayoutEffect, useRef, useState } from 'react'
import { layoutFestival, dancePlan, dancePose, STRIDE, LION } from './layout.js'

/**
 * The Spring Festival top bar: a lion dance hopping along plum-blossom posts
 * from the left end to the right with a little string of firecrackers bouncing
 * after it, two lanterns, and a string of firecrackers going off at each end.
 * It leaps out of the bar on the right and in again on the left, round after
 * round.
 *
 * Everything is inside the free space between the menu button and the
 * controls, and clipped to it. With "reduce motion" on nothing moves.
 * Original artwork; the colours belong to the drawings.
 */

function Eye({ side }) {
  return (
    <g data-part={side}>
      <ellipse cx="0" cy="3" rx="42" ry="43" fill="#b51e0d" stroke="#662711" strokeWidth="3" />
      <g data-part={side + 'Lid'}>
        <ellipse cx="0" cy="0" rx="38" ry="38" fill="#fff2d4" strokeWidth="5" />
        <ellipse cx="5" cy="0" rx="29" ry="30" fill="#fff2d4" strokeWidth="4.2" />
        <ellipse cx="9" cy="1" rx="17.5" ry="20" fill="#291612" strokeWidth="3" />
        <ellipse cx="15" cy="-5" rx="4.8" ry="4.8" fill="#fff9e9" stroke="none" />
        <ellipse cx="2" cy="9" rx="1.7" ry="1.7" fill="#ffc660" stroke="none" />
      </g>
      <g data-part={side + 'Brow'}>
        <path d="M39 28 Q31 22 24 8 C13 -10 -11 -9 -25 10 Q-29 22 -41 20 L-38 16 Q-57 19 -50 -1 L-55 2 Q-56 -13 -43 -20 L-47 -20 Q-40 -33 -22 -32 L-27 -35 Q-9 -43 14 -32 Q43 -21 39 28Z" fill="#fff2d4" />
        <path d="M-48 6 Q-43 3 -38 1 L-44 10 Q-23 -8 -12 -9 Q-28 -3 -34 10 L-39 16 Q-43 15 -48 6 M20 -18 Q31 -10 32 4 L25 -6Z" fill="#e9b979" stroke="none" />
        <path d="M-43 -10 Q-34 -20 -24 -19 M-17 -29 L-6 -27 M12 -25 Q19 -22 22 -18" fill="none" stroke="#edc680" strokeWidth="1.8" />
      </g>
    </g>
  )
}

function Ear({ side }) {
  return (
    <g data-part={side}>
      <path d="M33 19 Q-3 57 -35 29 Q-44 27 -42 16 L-46 18 Q-58 6 -48 -10 Q-52 -23 -33 -28 L-37 -31 Q-26 -45 -6 -42 L-10 -46 Q16 -50 29 -33 L29 -37 Q50 -15 33 19Z" fill="#fff2d4" />
      <path d="M22 17 Q-3 45 -19 21 Q-34 6 -24 -10 Q-16 -31 9 -19 Q22 -17 22 17Z" fill="url(#sf-ear)" stroke="none" />
      <path d="M-36 16 Q-44 -8 -25 -13 M-19 -28 L-4 -24 M10 -31 Q23 -23 25 -12" fill="none" stroke="#e9b979" strokeWidth="2" />
    </g>
  )
}

function Legs({ part }) {
  return (
    <g data-part={part}>
      <g transform="translate(16 -5) scale(.85)">
        <path d="M-28 -71 Q-39 -73 -36 -50 L-30 -12 L25 -9 Q42 -55 25 -73 Q-4 -93 -28 -71Z" fill="#a82611" />
        <path d="M-29 -15 Q-39 -25 -27 -48 Q-24 -61 -11 -60 L19 -71 Q35 -43 31 -19Z" fill="#a4180c" stroke="none" />
        <path d="M-36 -47 Q-43 -33 -32 -33 L-34 -30 Q-24 -27 -5 -39 Q16 -23 25 -33 L26 -30 Q42 -32 33 -49 L29 -56 Q10 -49 -4 -63 Q-23 -48 -32 -55Z" fill="#cc8449" />
        <g transform="translate(0 -9)">
          <path d="M-33 1 C-32 -16 -22 -16 -13 -13 Q-4 -21 7 -14 C24 -20 38 -6 35 6 Q34 12 15 10 Q-14 12 -27 9 Q-35 8 -33 1Z" fill="#e4a861" />
          <path d="M-17 8 Q-19 -3 -12 -9 M6 8 Q4 -4 11 -10 M22 7 Q24 2 21 -5" fill="none" stroke="#ab6233" strokeWidth="2.2" />
        </g>
      </g>
      <g transform="translate(-16 0)">
        <path d="M-28 -71 Q-39 -73 -36 -50 L-30 -12 L25 -9 Q42 -55 25 -73 Q-4 -93 -28 -71Z" fill="#e22e15" />
        <path d="M-29 -15 Q-39 -25 -27 -48 Q-24 -61 -11 -60 L19 -71 Q35 -43 31 -19Z" fill="#e22e15" stroke="none" />
        <path d="M-36 -47 Q-43 -33 -32 -33 L-34 -30 Q-24 -27 -5 -39 Q16 -23 25 -33 L26 -30 Q42 -32 33 -49 L29 -56 Q10 -49 -4 -63 Q-23 -48 -32 -55Z" fill="#fff2d4" />
        <g transform="translate(0 -9)">
          <path d="M-33 1 C-32 -16 -22 -16 -13 -13 Q-4 -21 7 -14 C24 -20 38 -6 35 6 Q34 12 15 10 Q-14 12 -27 9 Q-35 8 -33 1Z" fill="#fff2d4" />
          <path d="M-17 8 Q-19 -3 -12 -9 M6 8 Q4 -4 11 -10 M22 7 Q24 2 21 -5" fill="none" stroke="#ab6233" strokeWidth="2.2" />
        </g>
      </g>
    </g>
  )
}

function Whisker() {
  return (
    <g>
      <path d="M-3 1 Q30 28 75 15 Q108 -6 115 17 L111 18 Q124 26 114 36 L119 33 Q117 51 96 51 L99 55 Q78 66 50 53 L54 58 Q30 58 -1 37" fill="#fff2d4" />
      <path d="M16 36 Q40 49 58 49 L47 45 Q80 58 104 44 L95 51 Q70 60 46 50 L49 55 Q33 51 16 36" fill="#e9b979" stroke="none" />
      <ellipse cx="25" cy="4" rx="12" ry="13" fill="#168653" stroke="#662711" strokeWidth="3" />
      <ellipse cx="25" cy="0" rx="6" ry="7" fill="#ffb718" stroke="none" />
    </g>
  )
}

function Lion() {
  return (
    <svg className="sf-lion__art" viewBox="0 0 72 44" focusable="false"
      stroke="#492212" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round">
      <defs>
        <linearGradient id="sf-cloth" x2="0" y2="1">
          <stop stopColor="#ff5726" />
          <stop offset="1" stopColor="#9e160a" />
        </linearGradient>
        <linearGradient id="sf-fur" x2="0" y2="1">
          <stop stopColor="#f74c1e" />
          <stop offset="1" stopColor="#c31b0d" />
        </linearGradient>
        <linearGradient id="sf-ear" x2="0" y2="1">
          <stop stopColor="#fa3519" />
          <stop offset="1" stopColor="#a31108" />
        </linearGradient>
        <linearGradient id="sf-head" x2="0" y2="1">
          <stop stopColor="#ff4c1e" />
          <stop offset="1" stopColor="#be170b" />
        </linearGradient>
        <linearGradient id="sf-mirror" x2="0" y2="1">
          <stop stopColor="#fef7e9" />
          <stop offset="1" stopColor="#b5855a" />
        </linearGradient>
        <linearGradient id="sf-nose" x2="0" y2="1">
          <stop stopColor="#38af6c" />
          <stop offset="1" stopColor="#056043" />
        </linearGradient>
      </defs>
      <g transform={`translate(${LION.rear} ${LION.h}) scale(${(LION.front - LION.rear) / STRIDE})`}>
        <g data-part="chaser">
          <path d="M-194 2 Q-100 38 0 0" fill="none" stroke="#a56025" strokeWidth="7" />
          {[0, 1, 2, 3].map(i => (
            <g key={i} transform={`translate(${-48 - i * 38} ${31 - Math.abs(i - 1) * 5})`}>
              <rect x="-12" y="-24" width="24" height="42" fill="#e22e15" />
              <path d="M-10 -16H10 M-10 10H10" stroke="#ffbc25" strokeWidth="5" />
            </g>
          ))}
          <path className="sf-chaser__spark" d="M-200 -22l6 15 16 7-16 6-6 16-6-16-16-6 16-7Z" fill="#ffd257" stroke="#f08a1c" />
        </g>
        <Legs part="rear" />
        <Legs part="front" />
        <g data-part="body">
          <g data-part="tail">
            <path d="M5 -3 Q-17 22 -46 2 Q-59 5 -56 -11 Q-66 -12 -57 -28 L-61 -27 Q-59 -43 -44 -46 L-49 -46 Q-44 -58 -24 -56 L-28 -60 Q5 -69 21 -40 Q39 -12 11 -1Z" fill="#fff2d4" />
            <path d="M-28 1 Q-26 -36 -1 -26 Q14 -21 8 -7 Q-6 -17 -10 9Z" fill="#e22e15" stroke="#662711" strokeWidth="3" />
            <path d="M-39 -37 Q-23 -55 -9 -42 Q-35 -49 -49 -21Z" fill="#e9b979" stroke="none" />
          </g>
          <path d="M-49 -100 Q-28 -156 32 -152 Q80 -149 109 -144 Q140 -145 179 -171 Q225 -197 270 -134 L263 -76 Q217 -55 170 -65 Q113 -40 76 -63 L-20 -65Z" fill="url(#sf-cloth)" />
          <path d="M-50 -85 Q-63 -55 -27 -56 L-29 -53 Q-12 -53 3 -66 Q23 -36 53 -56 Q67 -34 96 -38 Q118 -40 126 -63 Q156 -52 182 -75 L185 -70 Q214 -66 232 -90 L185 -147 Q147 -159 65 -140Z" fill="#fff2d4" />
          <path d="M-51 -81 Q-54 -99 -9 -132 Q-8 -144 4 -139 Q19 -135 46 -149 Q69 -163 97 -151 C123 -141 134 -136 172 -155 L248 -112 Q225 -75 181 -83 Q156 -63 137 -78 Q135 -69 123 -75 C105 -39 66 -55 61 -74 Q36 -51 12 -80 Q-13 -57 -39 -77 Q-45 -72 -51 -81Z" fill="url(#sf-fur)" stroke="none" />
          <path d="M-51 -82 Q-52 -100 -8 -132 Q-9 -145 5 -139 Q19 -135 46 -149 Q69 -163 97 -151 Q134 -134 167 -154" fill="none" strokeWidth="4.6" />
          <path d="M-44 -94 Q-32 -113 -11 -125 Q14 -133 46 -143 M52 -150 Q48 -103 122 -140 Q65 -127 71 -155" fill="none" stroke="#ffb718" strokeWidth="6" />
          <path d="M-21 -92 C-39 -106 -22 -113 -18 -108 Q-32 -110 -24 -103 C-8 -89 8 -111 -4 -112 C-20 -111 -8 -93 10 -96 M75 -93 C57 -103 77 -110 79 -100 Q70 -103 76 -97 C93 -84 103 -109 94 -109 C79 -112 83 -83 115 -102" fill="none" stroke="#ffb718" strokeWidth="7" />
          <path d="M-31 -62 Q-7 -59 2 -72 M58 -63 Q75 -34 110 -51 M134 -69 Q163 -61 179 -82" fill="none" stroke="#e9b979" strokeWidth="2.2" />
          <path d="M-27 -119 Q-6 -145 13 -137 Q39 -134 57 -151" fill="none" strokeWidth="3.4" />
        </g>
        <g data-part="head">
          <Ear side="farEar" />
          <path d="M-93 10 C-110 -62 -78 -92 -16 -98 Q71 -111 91 -40 Q110 19 73 45 Q-16 82 -85 40Z" fill="url(#sf-head)" />
          <Ear side="nearEar" />
          <g data-part="cheek">
            <path d="M29 -41 Q-31 -34 -27 0 L-31 -4 Q-38 25 -13 32 L-17 35 Q8 49 37 21Z" fill="#fff2d4" />
            <ellipse cx="3" cy="0" rx="29" ry="29" fill="#e22e15" stroke="#662711" strokeWidth="3" />
            <path d="M8 23 C-15 22 -22 -3 -5 -9 Q13 -16 14 -1 Q12 11 2 5" fill="none" stroke="#ffb718" strokeWidth="9" />
          </g>
          <g data-part="horn">
            <path d="M-25 -5 Q-33 -13 -19 -21 Q-24 -29 -12 -37 Q-9 -50 4 -46 Q17 -43 15 -32 Q25 -27 21 -17 Q32 -12 24 -3 Q0 11 -25 -5Z" fill="#ffb718" />
            <path d="M-18 -28 Q-5 -16 16 -27 M-22 -15 Q-4 -4 22 -15" fill="none" stroke="#bc280c" strokeWidth="6" />
            <path d="M-8 -39 L-3 -41 M-15 -11 L-10 -9" fill="none" stroke="#fff4aa" strokeWidth="3" />
          </g>
          <g data-part="mirror">
            <ellipse cx="0" cy="0" rx="27" ry="26" fill="#ffb718" stroke="#662711" />
            <ellipse cx="0" cy="0" rx="18" ry="18" fill="url(#sf-mirror)" stroke="#662711" strokeWidth="2.7" />
            <ellipse cx="-5" cy="-6" rx="5" ry="4" fill="white" stroke="none" />
            <path d="M-12 33 L0 41 L11 32 L0 29Z" fill="none" stroke="#ffb718" />
          </g>
          <Eye side="far" />
          <Eye side="near" />
          <g data-part="snout">
            <g data-part="jaw">
              <g data-part="beard">
                <path d="M-64 -19 Q-68 16 -49 35 L-47 26 Q-44 46 -30 53 L-29 45 Q-17 66 -10 62 L0 78 Q12 69 15 56 L18 61 Q30 51 34 38 L37 47 Q49 41 50 23 L53 29 Q70 14 64 -19Z" fill="#fff2d4" />
                <path d="M-51 11 L-45 28 L-48 3 M-27 26 L-19 47 L-22 22 M1 37 L0 69 L5 34 M27 22 L23 39 L33 18 M48 20 L50 6 L44 11" fill="#e9b979" stroke="none" />
              </g>
              <path d="M-62 -9 Q-51 50 0 48 Q47 48 62 -9Z" fill="#ce2510" />
              <path d="M-55 -6 Q0 86 55 -6Z" fill="#fff2d4" stroke="#662711" strokeWidth="2.5" />
              <path d="M-45 -6 Q0 67 45 -6Z" fill="#731108" stroke="#662711" strokeWidth="2" />
              <path d="M-26 19 Q-19 5 1 13 Q19 5 27 19 Q0 41 -26 19Z" fill="#fd4421" stroke="none" />
              <path d="M-29 24 L-34 31 M-9 32 L-11 40 M12 31 L13 39 M32 21 L36 29" fill="none" stroke="#aa6134" strokeWidth="1.6" />
            </g>
            <Whisker />
            <g transform="scale(-1 1)"><Whisker /></g>
            <ellipse cx="0" cy="1" rx="18" ry="16" fill="url(#sf-nose)" strokeWidth="3.6" />
            <ellipse cx="-5" cy="-5" rx="4.3" ry="2.9" fill="#f4dd6b" stroke="none" />
          </g>
        </g>
      </g>
    </svg>
  )
}

// Each group has a local pivot. Only transform changes after mounting.
function bindLion(lion) {
  const parts = {}
  for (const node of lion.querySelectorAll('[data-part]')) parts[node.dataset.part] = node
  function move(part, x, y, angle = 0, sx = 1, sy = sx) {
    parts[part].setAttribute('transform', `translate(${x} ${y}) rotate(${angle * 180 / Math.PI}) scale(${sx} ${sy})`)
  }
  return pose => {
    const { x, y, t, air, launch, front, rear, press, slope, bob, pitch, shake, proud, headY, turn, blink, open } = pose
    lion.style.transform = `translate3d(${x}px, ${-y}px, 0)`
    const tuck = (front + rear) * 14 - 16 * launch
    move('rear', tuck, -slope - 37 * rear, 0, 1, 1 - .32 * press - .22 * rear)
    move('front', STRIDE - tuck, slope - 49 * front, 0, 1, 1 - .32 * press - .22 * front)
    move('body', 0, .76 * bob - .83 * slope, .0064 * slope - .052 * launch, 1 + .038 * air, 1 - .05 * press)
    move('tail', 6, -132, .36 * Math.sin(14 * t) + .5 * air - .34 * press + .25 * shake)
    move('chaser', -32, -95, .21 * Math.sin(14 * t - .5) - .39 * launch - .14)

    // Turn through three-quarter view by foreshortening the far eye and ear.
    move('head', 232 + 8 * turn + 11 * shake + 10 * air, headY, pitch, 1 + .035 * proud)
    const ear = -.08 + .17 * air + .1 * Math.sin(9 * t) + .16 * shake
    const visibleFar = Math.max(0, 1 - turn * turn * 1.14)
    move('farEar', 82 + 10 * turn, -70 - 8 * turn + 5 * shake, ear, -visibleFar, visibleFar)
    move('nearEar', -82 + 19 * turn, -70 - 8 * turn + 5 * shake, -ear)
    move('cheek', -84 + 24 * turn, 5, 0, .58 + .44 * turn, 1)
    move('horn', 45 * turn, -91, .41 * turn)
    move('mirror', 71.4 * turn, -62 - 8 * turn, -.55 * turn, 1 - .45 * turn * turn, 1)
    move('far', 54 + 34 * turn, -23 - 6 * turn, .07, -visibleFar, 1)
    move('near', -54 + 89 * turn, -23 - 6 * turn, -.07)
    for (const side of ['near', 'far']) {
      move(side + 'Lid', 0, 3, 0, 1, 1 - .97 * blink)
      move(side + 'Brow', 0, -22 + 9 * blink - 5 * proud, -.1 * proud + .05 * shake)
    }
    move('snout', 85 * turn, 0, .15 * turn, 1 - .54 * turn * turn, 1)
    move('jaw', 0, 21 + 22 * open, -.08 * shake + .25 * open * turn)
    move('beard', 0, 27, .12 * Math.sin(14 * t) + .22 * shake + .16 * air)
  }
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

  useLayoutEffect(() => {
    const lion = lionRef.current
    const track = trackRef.current
    if (!lion || count < 2) return undefined
    const plan = dancePlan(layout)
    const draw = bindLion(lion)
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)')
    let frame
    let elapsed = 0
    let previous

    function tick(now) {
      elapsed += Math.max(0, now - previous) / 1000
      previous = now
      draw(dancePose(plan, elapsed))
      frame = requestAnimationFrame(tick)
    }
    function sync() {
      cancelAnimationFrame(frame)
      track.dataset.phase = reduce.matches ? 'rest' : 'dance'
      if (reduce.matches) {
        draw(dancePose(plan, plan.show + .62))
      } else if (!document.hidden) {
        previous = performance.now()
        draw(dancePose(plan, elapsed))
        frame = requestAnimationFrame(tick)
      }
    }
    sync()
    reduce.addEventListener('change', sync)
    document.addEventListener('visibilitychange', sync)
    return () => {
      cancelAnimationFrame(frame)
      reduce.removeEventListener('change', sync)
      document.removeEventListener('visibilitychange', sync)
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
            <Lion />
          </div>
        </>
      )}
    </div>
  )
}
