import React, { useId } from 'react'
import { ACCESSORIES, INK, SleepingMouse } from './MouseArt'

/* Cheese Thief — the kitchen at night.

   One fixed view: we stand at the table, a little above it, looking at the
   window wall. The only light is the moon through the window (a cool pool on
   the table), until dawn swaps it for the sun. Everything is painted in its
   daylight colour and the night is one tint laid over the room, cut out where
   the window panes are, so every object darkens by the same rule.

   What the scene shows is public: the hour (moon and clock), whether the
   cheese dish is open or covered, and one mouse per player. It never shows
   whether the cheese is still under the lid; that is private until dawn.

   Props
     time     'evening' | 'night' | 'dawn'
     hour     0..7   moon position and the clock hand (0 = before the night)
     cheese   'open'    wedge on the dish, lid beside it
              'covered' lid on
              'gone'    lid off, crumbs
              'stolen'  the wedge travels to `thiefAt`
     mice     [{ key, coat, accessory, no, awake }] in seat order; `no` is the number
     thiefAt index into `mice`, for 'stolen' */

const SLOTS = [
  { x: 104, y: 199, s: 0.8 },
  { x: 296, y: 199, s: 0.8, flip: true },
  { x: 96, y: 241, s: 1.05 },
  { x: 304, y: 241, s: 1.05, flip: true },
  { x: 40, y: 217, s: 0.9 },
  { x: 360, y: 217, s: 0.9, flip: true },
  { x: 166, y: 248, s: 1 },
  { x: 234, y: 248, s: 1, flip: true },
]
const CENTRE = { x: 200, y: 248, s: 1 }

export function seatSlots(n) {
  const slots = SLOTS.slice(0, Math.min(n, 8))
  if (n === 5 || n === 7) slots[n - 1] = CENTRE
  return slots
}

const STARS = [
  [146, 34, 1.1], [163, 58, 0.8], [181, 30, 0.9], [190, 52, 0.7], [208, 36, 1], [222, 60, 0.8],
  [236, 30, 0.9], [252, 48, 1.1], [244, 78, 0.7], [156, 84, 0.8], [176, 96, 0.7], [214, 90, 0.9],
]

function moonAt(hour) {
  const t = Math.max(0, Math.min(7, hour)) / 7
  return { x: 152 + t * 98, y: 90 - Math.sin(Math.PI * t) * 52 }
}

function Wedge() {
  return (
    <g stroke={INK} strokeWidth="1.5" strokeLinejoin="round">
      <path d="M168 190 L232 184 L232 204 L168 204 Z" fill="#ffc93f" />
      <path d="M168 190 L216 168 L232 184 Z" fill="#ffe07a" />
      <path d="M170.5 190.4 L230.6 184.8" stroke="#fff6c6" strokeWidth="1.6" strokeLinecap="round" />
      <g stroke="none">
        <ellipse cx="189" cy="197" rx="4.2" ry="3.8" fill="#e9a52c" />
        <ellipse cx="189.6" cy="197.8" rx="3" ry="2.5" fill="#d68f1c" />
        <ellipse cx="212" cy="194" rx="5.6" ry="5" fill="#e9a52c" />
        <ellipse cx="212.8" cy="195" rx="4.1" ry="3.5" fill="#d68f1c" />
        <ellipse cx="225" cy="200" rx="2.8" ry="2.5" fill="#e9a52c" />
        <ellipse cx="176.5" cy="200" rx="2" ry="1.8" fill="#e9a52c" />
        <ellipse cx="207" cy="178.6" rx="5" ry="2.3" fill="#f3c44e" />
        <ellipse cx="220" cy="181.6" rx="2.8" ry="1.4" fill="#f3c44e" />
      </g>
    </g>
  )
}

export default function KitchenScene({ time = 'evening', hour = 0, cheese = 'open', mice = [], thiefAt = -1, className = '' }) {
  const id = useId().replace(/:/g, '')
  const u = (name) => `${id}-${name}`
  const moon = moonAt(hour)
  const slots = seatSlots(mice.length)
  const placed = mice.map((m, i) => ({ ...m, ...slots[i], i })).filter(m => m.x != null)
  const back = placed.filter(m => m.y < 205)
  const front = placed.filter(m => m.y >= 205).sort((a, b) => a.y - b.y)
  const thief = placed.find(m => m.i === thiefAt)
  const loot = thief ? { x: thief.x + (thief.flip ? -30 : 30) * thief.s, y: thief.y - 2 } : null

  const renderMouse = (m) => (
    <SleepingMouse key={m.key} coat={m.coat} accessory={ACCESSORIES[m.accessory % ACCESSORIES.length]}
                   awake={m.awake} x={m.x} y={m.y} scale={m.s} flip={m.flip} />
  )

  return (
    <svg className={`ct-scene ${className}`.trim()} data-time={time} data-cheese={cheese}
         viewBox="0 0 400 250" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <linearGradient id={u('wall')} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#f6e3c8" /><stop offset="1" stopColor="#eccba6" />
        </linearGradient>
        <linearGradient id={u('panel')} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#c9916a" /><stop offset="1" stopColor="#a8724f" />
        </linearGradient>
        <linearGradient id={u('skyNight')} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#141b4d" /><stop offset=".7" stopColor="#2c3a86" /><stop offset="1" stopColor="#4a5cab" />
        </linearGradient>
        <linearGradient id={u('skyDawn')} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#8ec3ee" /><stop offset=".55" stopColor="#ffd9b0" /><stop offset="1" stopColor="#ffb07a" />
        </linearGradient>
        <radialGradient id={u('moonGlow')}>
          <stop offset="0" stopColor="#fff6d2" stopOpacity=".75" /><stop offset=".45" stopColor="#dfe6ff" stopOpacity=".28" /><stop offset="1" stopColor="#dfe6ff" stopOpacity="0" />
        </radialGradient>
        <radialGradient id={u('sunGlow')}>
          <stop offset="0" stopColor="#fff7cf" stopOpacity="1" /><stop offset=".4" stopColor="#ffd98a" stopOpacity=".6" /><stop offset="1" stopColor="#ffd98a" stopOpacity="0" />
        </radialGradient>
        <linearGradient id={u('table')} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#c78e62" /><stop offset="1" stopColor="#a56d47" />
        </linearGradient>
        <linearGradient id={u('lid')} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#fffdf6" /><stop offset=".55" stopColor="#f3ead8" /><stop offset="1" stopColor="#d6c7ad" />
        </linearGradient>
        <linearGradient id={u('night')} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#1b2460" /><stop offset="1" stopColor="#0e1338" />
        </linearGradient>
        <linearGradient id={u('beam')} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#ffffff" stopOpacity=".5" /><stop offset="1" stopColor="#ffffff" stopOpacity="0" />
        </linearGradient>
        <radialGradient id={u('pool')}>
          <stop offset="0" stopColor="#ffffff" stopOpacity=".55" /><stop offset="1" stopColor="#ffffff" stopOpacity="0" />
        </radialGradient>
        <radialGradient id={u('vignette')} cx=".5" cy=".42" r=".75">
          <stop offset=".55" stopColor="#0b0f2e" stopOpacity="0" /><stop offset="1" stopColor="#0b0f2e" stopOpacity=".55" />
        </radialGradient>
        <pattern id={u('paper')} width="22" height="22" patternUnits="userSpaceOnUse">
          <path d="M11 6.4 L13 9 L11 11.6 L9 9 Z" fill="#d9a77c" opacity=".38" />
          <circle cx="0" cy="20" r="1.1" fill="#d9a77c" opacity=".3" /><circle cx="22" cy="20" r="1.1" fill="#d9a77c" opacity=".3" />
        </pattern>
        <clipPath id={u('panes')}><rect x="134" y="22" width="132" height="106" rx="3" /></clipPath>
        <clipPath id={u('dome')}><path d="M154 204 C154 140 246 140 246 204 Z" /></clipPath>
        {/* The night tint covers the room and leaves the four panes alone. */}
        <mask id={u('room')}>
          <rect width="400" height="250" fill="#fff" />
          <rect x="134" y="22" width="63" height="49" fill="#000" /><rect x="203" y="22" width="63" height="49" fill="#000" />
          <rect x="134" y="77" width="63" height="51" fill="#000" /><rect x="203" y="77" width="63" height="51" fill="#000" />
        </mask>
      </defs>

      {/* ── wall ── */}
      <rect width="400" height="250" fill={`url(#${u('wall')})`} />
      <rect width="400" height="160" fill={`url(#${u('paper')})`} />
      <rect y="152" width="400" height="98" fill={`url(#${u('panel')})`} />
      {[28, 78, 128, 178, 228, 278, 328, 378].map(x => (
        <path key={x} d={`M${x} 160 L${x} 250`} stroke="#8a5a3c" strokeWidth="1.2" opacity=".55" />
      ))}
      <rect y="148" width="400" height="7" fill="#dba77e" stroke={INK} strokeWidth="1.2" />
      <rect y="155" width="400" height="3" fill="#7d5237" opacity=".45" />

      {/* ── clock ── */}
      <g transform="translate(62 66)">
        <ellipse cx="2.5" cy="4" rx="29" ry="29" fill="#b98d68" opacity=".45" />
        <circle r="28" fill="#c9564b" stroke={INK} strokeWidth="1.6" />
        <circle r="22.4" fill="#fff8e8" stroke={INK} strokeWidth="1.3" />
        <path d="M-18 -10 A20.6 20.6 0 0 1 4 -20.2" fill="none" stroke="#fff" strokeWidth="2.4" strokeLinecap="round" opacity=".7" />
        {Array.from({ length: 12 }, (_, i) => (
          <path key={i} d="M0 -19.6 L0 -16.4" stroke={INK} strokeWidth={i % 3 ? 1 : 1.8} strokeLinecap="round" transform={`rotate(${i * 30})`} />
        ))}
        <path d="M0 2 L0 -15.4" stroke={INK} strokeWidth="1.6" strokeLinecap="round" />
        <g className="ct-clock__hand" style={{ transform: `rotate(${hour * 30}deg)` }}>
          <path d="M0 2.4 L0 -10.4" stroke="#c9564b" strokeWidth="2.8" strokeLinecap="round" />
        </g>
        <circle r="2.3" fill={INK} />
      </g>

      {/* ── pan and ladle on their rail ── */}
      <g stroke={INK} strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round">
        <path d="M22 108 L104 108" stroke="#6b4a3a" strokeWidth="3" />
        <path d="M22 108 L104 108" stroke="#a27a5c" strokeWidth="1" />
        <ellipse cx="46.5" cy="137" rx="15" ry="15" fill="#5a4a6a" opacity=".25" />
        <path d="M44 108 L44 122" stroke={INK} strokeWidth="5.4" /><path d="M44 109 L44 122" stroke="#4d4f6b" strokeWidth="3" />
        <circle cx="44" cy="134" r="14" fill="#565a7a" />
        <circle cx="44" cy="134" r="10" fill="#444867" stroke="none" />
        <path d="M34.6 129 A11.6 11.6 0 0 1 44 122.4" fill="none" stroke="#9aa0c4" strokeWidth="1.8" />
        <path d="M82 108 L82 132" stroke={INK} strokeWidth="4.4" /><path d="M82 109 L82 132" stroke="#c9ccdb" strokeWidth="2" />
        <path d="M74 131 C74 142 90 142 90 131 Z" fill="#c9ccdb" />
        <path d="M76.6 133 C78 137 81 138.6 84 138.4" fill="none" stroke="#fff" strokeWidth="1.3" opacity=".8" />
      </g>

      {/* ── shelf with jars and a teapot ── */}
      <g stroke={INK} strokeWidth="1.4" strokeLinejoin="round" strokeLinecap="round">
        <path d="M300 106 L394 106 L394 120 L300 120 Z" fill="#b98d68" opacity=".35" stroke="none" />
        <rect x="298" y="98" width="96" height="7" rx="2" fill="#b07a55" />
        <path d="M308 105 L308 116 L318 105 Z M384 105 L384 116 L374 105 Z" fill="#8f5f41" />
        <rect x="306" y="66" width="22" height="32" rx="5" fill="#f2c9a0" />
        <rect x="306" y="74" width="22" height="13" fill="#fff5e2" stroke="none" />
        <path d="M306 74 L328 74 M306 87 L328 87" strokeWidth="1" />
        <path d="M312 80.5 L322 80.5" stroke="#c9564b" strokeWidth="1.6" />
        <rect x="304" y="60" width="26" height="7.4" rx="2.4" fill="#c9564b" />
        <rect x="334" y="74" width="17" height="24" rx="4.4" fill="#a9d1c7" />
        <path d="M337.6 79 L337.6 92" stroke="#fff" strokeWidth="1.6" opacity=".7" />
        <rect x="333" y="69" width="19" height="6.4" rx="2.2" fill="#6d5a8c" />
        <path d="M358 84 C352 82 351 76 355 74" fill="none" strokeWidth="2.6" stroke={INK} /><path d="M358 84 C352 82 351 76 355 74" fill="none" strokeWidth="1" stroke="#f2ead9" />
        <path d="M384 80 C392 78 394 86 388 90" fill="none" strokeWidth="1.5" />
        <path d="M358 80 C358 70 388 70 388 80 C390 90 386 98 373 98 C360 98 356 90 358 80 Z" fill="#f7efe0" />
        <path d="M361 84 C362 90 366 94 372 95" fill="none" stroke="#d8cbb3" strokeWidth="2" />
        <path d="M360 80 C366 83 380 83 386 80" fill="none" stroke="#5b7fd0" strokeWidth="2.2" />
        <path d="M364 73 C366 69 380 69 382 73" fill="#f7efe0" /><circle cx="373" cy="68.4" r="2.6" fill="#5b7fd0" />
      </g>
      {/* a small framed picture above the shelf */}
      <g stroke={INK} strokeWidth="1.4" strokeLinejoin="round">
        <rect x="330" y="20" width="44" height="32" rx="2.5" fill="#8f5f41" />
        <rect x="334.5" y="24.5" width="35" height="23" fill="#fdf4df" strokeWidth="1" />
        <path d="M341 42 L358 31 C361 33.4 362 37.4 361.6 42 Z" fill="#ffd45c" strokeWidth="1.1" />
        <circle cx="354.4" cy="38.6" r="1.5" fill="#e9a52c" stroke="none" />
      </g>

      {/* ── window ── */}
      <rect x="128" y="18" width="150" height="128" rx="9" fill="#a8825f" opacity=".4" />
      <rect x="124" y="12" width="152" height="126" rx="9" fill="#9a6b4c" stroke={INK} strokeWidth="1.6" />
      <g clipPath={`url(#${u('panes')})`}>
        <rect x="134" y="22" width="132" height="106" fill={`url(#${u('skyNight')})`} />
        <g className="ct-stars">
          {STARS.map(([x, y, r], i) => <circle key={i} cx={x} cy={y} r={r} fill="#fff" className={`ct-star ct-star--${i % 3}`} />)}
        </g>
        <rect className="ct-dawnsky" x="134" y="22" width="132" height="106" fill={`url(#${u('skyDawn')})`} />
        <g className="ct-sun">
          <circle cx="238" cy="122" r="44" fill={`url(#${u('sunGlow')})`} />
          <circle cx="238" cy="122" r="13" fill="#fff3bf" />
        </g>
        <g className="ct-moon" style={{ transform: `translate(${moon.x}px, ${moon.y}px)` }}>
          <circle r="30" fill={`url(#${u('moonGlow')})`} />
          <circle r="10.5" fill="#fff5cf" />
          <circle cx="-3.4" cy="-2.6" r="2.3" fill="#f0dfa4" /><circle cx="3.6" cy="2.8" r="1.6" fill="#f0dfa4" /><circle cx="2" cy="-4.6" r="1" fill="#f0dfa4" />
        </g>
        {/* roofs across the yard */}
        <path className="ct-roofs" d="M134 128 L134 110 L148 100 L162 110 L162 114 L176 114 L176 102 L181 102 L181 108 L196 96 L214 110 L214 116 L232 116 L232 106 L250 94 L266 106 L266 128 Z" />
        <rect className="ct-roofwin" x="190" y="113" width="5" height="6" rx="1" />
        <rect className="ct-roofwin" x="246" y="109" width="5" height="6" rx="1" />
      </g>
      <g stroke={INK} strokeWidth="1.3">
        <rect x="197" y="22" width="6" height="106" fill="#9a6b4c" />
        <rect x="134" y="71" width="132" height="6" fill="#9a6b4c" />
        <rect x="134" y="22" width="132" height="106" rx="3" fill="none" strokeWidth="1.6" />
      </g>
      <path d="M135.4 23.4 L196 23.4 M204.4 23.4 L264.6 23.4" stroke="#fff" strokeWidth="1" opacity=".3" />
      <rect x="114" y="136" width="172" height="10" rx="3.4" fill="#b98562" stroke={INK} strokeWidth="1.5" />
      <path d="M118 138.6 L282 138.6" stroke="#e0b28d" strokeWidth="1.4" strokeLinecap="round" />
      {/* curtains, tied back */}
      <g stroke={INK} strokeWidth="1.4" strokeLinejoin="round" strokeLinecap="round">
        <path d="M98 9 L302 9" stroke={INK} strokeWidth="4.6" /><path d="M98 9 L302 9" stroke="#c9a06a" strokeWidth="2.2" />
        <circle cx="97" cy="9" r="3.6" fill="#c9a06a" /><circle cx="303" cy="9" r="3.6" fill="#c9a06a" />
        <path d="M104 10 C112 12 124 12 133 10 C134 40 130 62 118 82 C126 96 131 110 132 124 C124 128 112 128 104 124 C103 86 103 48 104 10 Z" fill="#e6776b" />
        <path d="M296 10 C288 12 276 12 267 10 C266 40 270 62 282 82 C274 96 269 110 268 124 C276 128 288 128 296 124 C297 86 297 48 296 10 Z" fill="#e6776b" />
        <g stroke="#f7b3a6" strokeWidth="1.3" fill="none" opacity=".9">
          <path d="M111 12 C111 40 110 62 108.6 80 M120 12 C121 40 119 62 114 79 M127 12 C128 36 126 58 119 76" />
          <path d="M289 12 C289 40 290 62 291.4 80 M280 12 C279 40 281 62 286 79 M273 12 C272 36 274 58 281 76" />
          <path d="M110 92 C110 104 110 114 110.4 124 M120 92 C122 104 123.6 114 124 125" />
          <path d="M290 92 C290 104 290 114 289.6 124 M280 92 C278 104 276.4 114 276 125" />
        </g>
        <path d="M104 80 C110 85 120 85 121 80 L120 86 C114 90 108 89 104 86 Z" fill="#f3c54a" />
        <path d="M296 80 C290 85 280 85 279 80 L280 86 C286 90 292 89 296 86 Z" fill="#f3c54a" />
      </g>

      {/* ── table ── */}
      <ellipse cx="200" cy="231" rx="222" ry="60" fill="#5e3c28" opacity=".5" />
      <ellipse cx="200" cy="226" rx="220" ry="58" fill="#8a5a3c" stroke={INK} strokeWidth="1.6" />
      <ellipse cx="200" cy="221" rx="220" ry="57" fill={`url(#${u('table')})`} stroke={INK} strokeWidth="1.6" />
      <g fill="none" stroke="#b67b52" strokeWidth="1.3" opacity=".7" strokeLinecap="round">
        <path d="M24 204 C80 182 150 174 214 174" /><path d="M238 174.6 C300 177 352 190 384 208" />
        <path d="M10 228 C40 212 70 204 96 200" /><path d="M306 201 C336 206 366 216 392 232" />
        <path d="M60 244 C80 238 96 236 110 236" />
      </g>
      <ellipse cx="200" cy="170.4" rx="150" ry="4" fill="#e7b68c" opacity=".5" />
      {/* the mat under the dish */}
      <ellipse cx="200" cy="208" rx="80" ry="20" fill="#7d5237" opacity=".35" />
      <ellipse cx="200" cy="206" rx="80" ry="20" fill="#f6ecd9" stroke={INK} strokeWidth="1.4" />
      <ellipse cx="200" cy="206" rx="72" ry="17" fill="none" stroke="#d9534a" strokeWidth="1.4" strokeDasharray="5 4" />
      <ellipse cx="200" cy="206" rx="64" ry="14.4" fill="none" stroke="#e9b7a4" strokeWidth="1" />

      {back.map(renderMouse)}

      {/* ── the dish ── */}
      <ellipse cx="202" cy="208" rx="50" ry="10.5" fill="#5e3c28" opacity=".38" />
      <ellipse cx="200" cy="204.5" rx="50" ry="11" fill="#fdf8ee" stroke={INK} strokeWidth="1.5" />
      <ellipse cx="200" cy="203.6" rx="40" ry="8" fill="#ece2cf" />
      <path d="M156 204.4 C170 211 230 211 244 204.4" fill="none" stroke="#fff" strokeWidth="1.2" opacity=".8" />
      <g className="ct-crumbs">
        <circle cx="186" cy="203" r="2" fill="#f0b53a" stroke={INK} strokeWidth=".8" />
        <circle cx="205" cy="205.6" r="1.5" fill="#ffd45c" stroke={INK} strokeWidth=".8" />
        <circle cx="214" cy="202" r="2.3" fill="#ffd45c" stroke={INK} strokeWidth=".8" />
        <circle cx="196" cy="200.4" r="1.1" fill="#f0b53a" /><circle cx="222" cy="205" r="1" fill="#f0b53a" /><circle cx="178" cy="205.4" r="1" fill="#ffd45c" />
      </g>
      <g className="ct-wedge"><Wedge /></g>
      <g className="ct-lid">
        <ellipse className="ct-lid__shadow" cx="200" cy="205" rx="48" ry="6" fill="#5e3c28" opacity=".35" />
        <path d="M154 204 C154 140 246 140 246 204 C232 209.6 168 209.6 154 204 Z" fill={`url(#${u('lid')})`} stroke={INK} strokeWidth="1.6" strokeLinejoin="round" />
        <g clipPath={`url(#${u('dome')})`}>
          <path d="M150 192 Q200 205 250 192" fill="none" stroke="#5b7fd0" strokeWidth="5.4" />
          <path d="M150 184.6 Q200 197 250 184.6" fill="none" stroke="#5b7fd0" strokeWidth="1.5" />
          <path d="M226 160 C240 172 245 188 244.6 204 L250 204 L250 150 Z" fill="#b9a98c" opacity=".4" />
        </g>
        <path d="M166 186 C167 170 176 159 188 155" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" opacity=".9" />
        <ellipse cx="200" cy="156.6" rx="8" ry="2.8" fill="#e7dcc6" stroke={INK} strokeWidth="1.3" />
        <circle cx="200" cy="150" r="6.4" fill="#5b7fd0" stroke={INK} strokeWidth="1.5" />
        <circle cx="198" cy="148" r="1.9" fill="#fff" opacity=".75" />
      </g>

      {front.map(renderMouse)}

      {cheese === 'stolen' && loot && (
        <g className="ct-loot" style={{ '--ct-tx': `${loot.x - 200}px`, '--ct-ty': `${loot.y - 196}px` }}><Wedge /></g>
      )}

      {/* ── light ── */}
      <g mask={`url(#${u('room')})`}>
        <rect className="ct-night" width="400" height="250" fill={`url(#${u('night')})`} />
      </g>
      <path className="ct-beam" d="M134 138 L266 138 L330 250 L70 250 Z" fill={`url(#${u('beam')})`} />
      <ellipse className="ct-pool" cx="200" cy="214" rx="150" ry="40" fill={`url(#${u('pool')})`} />
      <rect className="ct-warm" width="400" height="250" fill="#ffb469" />
      <rect className="ct-vignette" width="400" height="250" fill={`url(#${u('vignette')})`} />

      {/* numbers and sleep, above the tint so they stay readable */}
      {placed.map(m => (
        <g key={m.key} className="ct-no" transform={`translate(${m.x + (m.flip ? 14 : -14) * m.s} ${m.y - 8 * m.s})`}>
          <circle r="7.5" /><text y="3.6" textAnchor="middle">{m.no}</text>
        </g>
      ))}
      <g className="ct-zzz">
        {placed.filter(m => !m.awake).map((m, k) => (
          <g key={m.key} transform={`translate(${m.x + (m.flip ? -20 : 20) * m.s} ${m.y - 30 * m.s})`}>
            <g className={`ct-z ct-z--${k % 3}`}>
              <path d="M0 0 L5 0 L0 6 L5 6" /><path d="M7.4 -6 L10.6 -6 L7.4 -2 L10.6 -2" />
            </g>
          </g>
        ))}
      </g>
    </svg>
  )
}
