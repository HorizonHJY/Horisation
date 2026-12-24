import React from 'react'

/* Cheese Thief — the cast, drawn here and nowhere else.

   <SleepingMouse>  a loafed mouse seen from the side, for the kitchen table
   <MouseHead>      the same mouse face-on, for rosters, tiles and cards
   <SheepHead>      what a sleeping player counts at night
   <Die>            one die face
   <Crumb>          the mark on a witness tile

   Every player keeps one coat and one accessory for the whole sitting (seat
   order in the room), so "the one with the red scarf" means the same mouse on
   the table, in the roster and on the result card. One outline colour and one
   stroke width throughout. Original artwork: nothing here is traced from the
   board game. */

export const INK = '#252a4d'

export const COATS = [
  { fur: '#c9c5d6', shade: '#a39fb8', light: '#ecebf3' },   // dove grey
  { fur: '#c79a78', shade: '#a2775a', light: '#ecd3bd' },   // hazel
  { fur: '#efe1c6', shade: '#d3bf9b', light: '#fbf4e4' },   // cream
  { fur: '#8f8aa6', shade: '#6f6a88', light: '#c3bfd4' },   // slate
  { fur: '#f4eff1', shade: '#d5cdd3', light: '#ffffff' },   // snow
  { fur: '#e0a06c', shade: '#bd7c4c', light: '#f5d1b0' },   // ginger
  { fur: '#a9b8d4', shade: '#8795b5', light: '#dbe3f1' },   // blue-grey
  { fur: '#b7a19a', shade: '#93807a', light: '#e2d3cd' },   // taupe
]

export const ACCESSORIES = ['scarf', 'nightcap', 'glasses', 'bow', 'flower', 'bandana', 'bell', 'star']

const EAR_PINK = '#f0b3b0'
const NOSE = '#e58f8f'
const line = { stroke: INK, strokeWidth: 1.4, strokeLinejoin: 'round', strokeLinecap: 'round' }

/* A five-point star path centred on (cx, cy). */
function starPath(cx, cy, r) {
  const pts = []
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5
    const rad = i % 2 ? r * 0.45 : r
    pts.push(`${(cx + Math.cos(a) * rad).toFixed(2)},${(cy + Math.sin(a) * rad).toFixed(2)}`)
  }
  return `M${pts.join('L')}Z`
}

// ── On the table: side view, 62 × 42, facing right ───────────────────────────

function BodyAccessory({ kind }) {
  switch (kind) {
    case 'scarf':
      return (
        <g {...line}>
          <path d="M33.5 19.5 C36 23 36.5 29 34.5 33.5 L39.5 34.5 C41.5 29.5 40.5 23 38 18.5 Z" fill="#d9534a" />
          <path d="M35 32 L31.5 39 L36.5 39.5 L38.5 33.5 Z" fill="#c2433b" />
          <path d="M35.2 24 L39.6 23 M35.6 28.5 L40.4 28" stroke="#f6c9b8" strokeWidth="1" />
        </g>
      )
    case 'nightcap':
      return (
        <g {...line}>
          <path d="M39.5 13.5 C42 6 49 4.5 53 9 C48 8.5 37 12 30.5 7.5 C33 12 36 14 39.5 13.5 Z" fill="#5b7fd0" />
          <path d="M40 13.6 C44 11.2 49.5 10 53.4 10.4" stroke="#e9f0ff" strokeWidth="2.6" fill="none" />
          <circle cx="29.6" cy="7" r="2.9" fill="#f6f2ff" />
        </g>
      )
    case 'glasses':
      return (
        <g {...line} fill="none">
          <circle cx="49.8" cy="23" r="4.3" fill="#ffffff" fillOpacity=".28" stroke="#3b3355" strokeWidth="1.5" />
          <path d="M45.6 22.4 L39.5 20.5" stroke="#3b3355" strokeWidth="1.5" />
          <path d="M54 23.2 L56.4 23.8" stroke="#3b3355" strokeWidth="1.5" />
        </g>
      )
    case 'bow':
      return (
        <g {...line}>
          <path d="M44 8 L37 4.2 L37.6 11.6 Z" fill="#ee7fa6" />
          <path d="M44 8 L51 4.2 L50.4 11.6 Z" fill="#ee7fa6" />
          <circle cx="44" cy="8" r="2.1" fill="#d85c88" />
        </g>
      )
    case 'flower':
      return (
        <g {...line} strokeWidth="1.1">
          {[0, 72, 144, 216, 288].map(a => (
            <ellipse key={a} cx="41" cy="4.6" rx="2.2" ry="3.2" fill="#fff6f0" transform={`rotate(${a} 41 8.4)`} />
          ))}
          <circle cx="41" cy="8.4" r="2.2" fill="#f5c043" />
        </g>
      )
    case 'bandana':
      return (
        <g {...line}>
          <path d="M34 20 C36.5 24 39 27.5 43.5 30.5 L34.4 36.4 C32.6 31 32.4 25 34 20 Z" fill="#f1c645" />
          <circle cx="36.4" cy="27" r="1" fill="#fff8dc" stroke="none" />
          <circle cx="36.6" cy="32" r="1" fill="#fff8dc" stroke="none" />
          <circle cx="39.4" cy="30" r="1" fill="#fff8dc" stroke="none" />
        </g>
      )
    case 'bell':
      return (
        <g {...line}>
          <path d="M34.2 20.5 C36.6 24.8 37 29.6 35.4 33.8" fill="none" stroke="#3f8f86" strokeWidth="3" />
          <circle cx="38.4" cy="33.4" r="3.1" fill="#f3c54a" />
          <path d="M36.6 33.8 L40.2 33.8 M38.4 33.9 L38.4 35.6" stroke={INK} strokeWidth="1" />
        </g>
      )
    case 'star':
      return (
        <g {...line}>
          <path d="M9 30 C8 20 17 12.4 27.5 11 C29.5 17.5 29.5 26 27 35.6 L13 35.6 C10.5 35.4 9.2 33 9 30 Z" fill="#8f7ad6" />
          <path d={starPath(15.6, 24.4, 2.9)} fill="#ffe9a3" stroke="none" />
          <path d={starPath(22.6, 17.6, 2.3)} fill="#ffe9a3" stroke="none" />
          <path d={starPath(22.4, 30, 2.1)} fill="#ffe9a3" stroke="none" />
        </g>
      )
    default:
      return null
  }
}

export function SleepingMouse({ coat = 0, accessory = 'scarf', awake = false, x = 0, y = 0, scale = 1, flip = false, children }) {
  const c = COATS[coat % COATS.length]
  const t = `translate(${x} ${y}) scale(${flip ? -scale : scale} ${scale}) translate(-31 -38)`
  return (
    <g transform={t} className={`ct-mouse${awake ? ' is-awake' : ''}`}>
      <ellipse cx="31" cy="38.4" rx="28" ry="3.8" fill="#161a3a" opacity=".3" />
      <path d="M10 31.5 C-2 33 -1 40.6 13 39.6 C22 39 28 38.6 34 38.4" fill="none" stroke={INK} strokeWidth="4.2" strokeLinecap="round" />
      <path d="M10 31.5 C-2 33 -1 40.6 13 39.6 C22 39 28 38.6 34 38.4" fill="none" stroke={EAR_PINK} strokeWidth="2" strokeLinecap="round" />
      <path d="M7 31.5 C4 17 20 8.4 35 10.2 C49 12 56 22 54 31.5 C54 35 50 36.4 46 36.4 L14 36.4 C10 36.4 7 35 7 31.5 Z" fill={c.fur} {...line} />
      <path d="M8 29.5 C17 34 40 35 53.6 29.5 C54.6 34 50.6 35.6 46 35.6 L14 35.6 C10.4 35.6 7.6 33.6 8 29.5 Z" fill={c.shade} opacity=".7" />
      <path d="M15 16 C21 11.6 29 10.8 36 12" fill="none" stroke={c.light} strokeWidth="2.2" strokeLinecap="round" opacity=".85" />
      {accessory === 'star' && <BodyAccessory kind="star" />}
      <g className="ct-mouse__head">
        <circle cx="36.5" cy="14" r="6.2" fill={c.shade} {...line} />
        <circle cx="36.5" cy="14" r="3.3" fill={EAR_PINK} opacity=".8" />
        <path d="M33 25 C33 17 39 13 45 13.5 C51 14 54.2 19 55.8 23 C57.2 26 60 27 59.4 29.6 C58.8 32.2 53 34.2 47 34.2 C39 34.2 33 31.4 33 25 Z" fill={c.fur} {...line} />
        <path d="M35.5 28.5 C40 32.6 51 33.2 58.6 30.4 C56.6 33 52 34.2 47 34.2 C41.6 34.2 37.2 32.6 35.5 28.5 Z" fill={c.shade} opacity=".55" />
        <circle cx="45.6" cy="12" r="6.9" fill={c.fur} {...line} />
        <circle cx="45.6" cy="12" r="3.9" fill={EAR_PINK} />
        <ellipse cx="50" cy="28.2" rx="2.8" ry="1.7" fill="#f3a3a3" opacity=".55" />
        {awake
          ? <><circle cx="49.8" cy="23" r="2" fill={INK} /><circle cx="50.5" cy="22.3" r=".7" fill="#fff" /></>
          : <path d="M47.4 23.2 q2.4 2.2 4.8 0" fill="none" stroke={INK} strokeWidth="1.4" strokeLinecap="round" />}
        <path d="M55.4 30 l5 1.6 M55 31.4 l4.2 3.2" fill="none" stroke={INK} strokeWidth=".8" strokeLinecap="round" opacity=".55" />
        <circle cx="59" cy="29" r="1.8" fill={NOSE} stroke={INK} strokeWidth="1" />
        {accessory !== 'star' && accessory !== 'scarf' && accessory !== 'bandana' && accessory !== 'bell' && <BodyAccessory kind={accessory} />}
      </g>
      {(accessory === 'scarf' || accessory === 'bandana' || accessory === 'bell') && <BodyAccessory kind={accessory} />}
      <ellipse cx="45.5" cy="36" rx="3.8" ry="2" fill={c.light} stroke={INK} strokeWidth="1.1" />
      {children}
    </g>
  )
}

// ── Face-on, 48 × 48 ─────────────────────────────────────────────────────────

function HeadAccessory({ kind, tone }) {
  // `tone` flattens the colour for the night tiles, where every tile has to
  // look the same from across the table.
  const f = (colour) => tone || colour
  switch (kind) {
    case 'scarf':
      return (
        <g {...line}>
          <path d="M11.5 37.5 C18 43.5 30 43.5 36.5 37.5 L38 42 C31 47.6 17 47.6 10 42 Z" fill={f('#d9534a')} />
          <path d="M30 43.2 L33.4 47.6 L37 45 L34.6 41.4 Z" fill={f('#c2433b')} />
        </g>
      )
    case 'nightcap':
      return (
        <g {...line}>
          <path d="M12 15.5 C14 6 27 2.4 35 8.4 C39 11.6 42.6 12 45 10 C44.4 15.4 39.4 17.6 34 15.4 Z" fill={f('#5b7fd0')} />
          <path d="M11.6 16.2 C18.6 12.6 28 12.4 35.4 15.8" fill="none" stroke={tone ? INK : '#e9f0ff'} strokeWidth={tone ? 1.4 : 3} />
          <circle cx="45" cy="9.6" r="2.9" fill={f('#f6f2ff')} />
        </g>
      )
    case 'glasses':
      return (
        <g {...line} fill="none" stroke={tone ? INK : '#3b3355'} strokeWidth="1.5">
          <circle cx="17.2" cy="26" r="5" fill="#fff" fillOpacity=".25" />
          <circle cx="30.8" cy="26" r="5" fill="#fff" fillOpacity=".25" />
          <path d="M22.2 26 L25.8 26 M12.2 25.4 L8.6 24 M35.8 25.4 L39.4 24" />
        </g>
      )
    case 'bow':
      return (
        <g {...line}>
          <path d="M36 8.6 L28.6 4.8 L29.4 12.6 Z" fill={f('#ee7fa6')} />
          <path d="M36 8.6 L43.4 4.8 L42.6 12.6 Z" fill={f('#ee7fa6')} />
          <circle cx="36" cy="8.6" r="2.2" fill={f('#d85c88')} />
        </g>
      )
    case 'flower':
      return (
        <g {...line} strokeWidth="1.1">
          {[0, 72, 144, 216, 288].map(a => (
            <ellipse key={a} cx="12" cy="5.2" rx="2.4" ry="3.4" fill={f('#fff6f0')} transform={`rotate(${a} 12 9.2)`} />
          ))}
          <circle cx="12" cy="9.2" r="2.3" fill={f('#f5c043')} />
        </g>
      )
    case 'bandana':
      return (
        <g {...line}>
          <path d="M11 37 C18 42.6 30 42.6 37 37 L24 47.6 Z" fill={f('#f1c645')} />
          {!tone && <><circle cx="20" cy="41.6" r="1" fill="#fff8dc" stroke="none" /><circle cx="27.6" cy="41.4" r="1" fill="#fff8dc" stroke="none" /><circle cx="24" cy="44.6" r="1" fill="#fff8dc" stroke="none" /></>}
        </g>
      )
    case 'bell':
      return (
        <g {...line}>
          <path d="M12 38 C18.6 43 29.4 43 36 38" fill="none" stroke={tone ? INK : '#3f8f86'} strokeWidth={tone ? 1.4 : 3.2} />
          <circle cx="24" cy="43.6" r="3.3" fill={f('#f3c54a')} />
          <path d="M22.2 44 L25.8 44" stroke={INK} strokeWidth="1" />
        </g>
      )
    case 'star':
      return <path d={starPath(37.4, 9.4, 5.4)} fill={f('#ffd45c')} {...line} strokeWidth="1.2" />
    default:
      return null
  }
}

/** `mono` draws the head in the tile's own pale ink (night screens), `asleep`
 *  closes the eyes. `size` is the rendered width in CSS pixels. */
export function MouseHead({ coat = 0, accessory = 'scarf', size = 40, mono = false, asleep = false, className = '', title }) {
  const c = mono
    ? { fur: 'var(--ct-mono-fill)', shade: 'var(--ct-mono-shade)', light: 'var(--ct-mono-light)' }
    : COATS[coat % COATS.length]
  const pink = mono ? 'var(--ct-mono-shade)' : EAR_PINK
  const tone = mono ? 'var(--ct-mono-shade)' : null
  return (
    <svg className={`ct-head ${className}`.trim()} viewBox="0 0 48 48" width={size} height={size}
         role={title ? 'img' : undefined} aria-label={title} aria-hidden={title ? undefined : true}>
      <circle cx="11.5" cy="15" r="9.4" fill={c.fur} {...line} />
      <circle cx="11.5" cy="15" r="5.5" fill={pink} />
      <circle cx="36.5" cy="15" r="9.4" fill={c.fur} {...line} />
      <circle cx="36.5" cy="15" r="5.5" fill={pink} />
      <path d="M24 12.4 C34.4 12.4 40.4 19 40.4 27 C40.4 35.4 31.4 42.4 24 42.4 C16.6 42.4 7.6 35.4 7.6 27 C7.6 19 13.6 12.4 24 12.4 Z" fill={c.fur} {...line} />
      <path d="M9.6 32 C13 38.4 19 42.4 24 42.4 C29 42.4 35 38.4 38.4 32 C33.4 37.4 14.6 37.4 9.6 32 Z" fill={c.shade} opacity=".6" />
      <ellipse cx="24" cy="33" rx="8.2" ry="6" fill={c.light} />
      {!mono && <><ellipse cx="13.6" cy="31.4" rx="2.8" ry="1.8" fill="#f3a3a3" opacity=".55" /><ellipse cx="34.4" cy="31.4" rx="2.8" ry="1.8" fill="#f3a3a3" opacity=".55" /></>}
      {asleep
        ? <path d="M14.6 26 q2.6 2.4 5.2 0 M28.2 26 q2.6 2.4 5.2 0" fill="none" stroke={INK} strokeWidth="1.5" strokeLinecap="round" />
        : <><circle cx="17.2" cy="26" r="2.2" fill={INK} /><circle cx="30.8" cy="26" r="2.2" fill={INK} /><circle cx="17.9" cy="25.3" r=".75" fill="#fff" /><circle cx="31.5" cy="25.3" r=".75" fill="#fff" /></>}
      <path d="M10.4 32.6 L3.4 31 M10.6 34.6 L4.4 37 M37.6 32.6 L44.6 31 M37.4 34.6 L43.6 37" fill="none" stroke={INK} strokeWidth=".9" strokeLinecap="round" opacity=".5" />
      <ellipse cx="24" cy="31" rx="2.5" ry="1.9" fill={mono ? 'var(--ct-mono-shade)' : NOSE} stroke={INK} strokeWidth="1" />
      <path d="M24 33 q-2.4 3 -5 1.4 M24 33 q2.4 3 5 1.4" fill="none" stroke={INK} strokeWidth="1.1" strokeLinecap="round" />
      <HeadAccessory kind={accessory} tone={tone} />
    </svg>
  )
}

/** A sheep to count. Same box, same ink and the same pale fill as a mono
 *  mouse head, so a tile of sheep and a tile of mice weigh the same. */
export function SheepHead({ size = 40, className = '' }) {
  return (
    <svg className={`ct-head ${className}`.trim()} viewBox="0 0 48 48" width={size} height={size} aria-hidden="true">
      <ellipse cx="8.6" cy="25.4" rx="6" ry="3.6" fill="var(--ct-mono-shade)" {...line} transform="rotate(-24 8.6 25.4)" />
      <ellipse cx="39.4" cy="25.4" rx="6" ry="3.6" fill="var(--ct-mono-shade)" {...line} transform="rotate(24 39.4 25.4)" />
      <path d="M24 17.4 C32.4 17.4 37 23.4 37 30 C37 37 30.6 42.4 24 42.4 C17.4 42.4 11 37 11 30 C11 23.4 15.6 17.4 24 17.4 Z" fill="var(--ct-mono-fill)" {...line} />
      <path d="M12.6 34 C15.4 39.4 20 42.4 24 42.4 C28 42.4 32.6 39.4 35.4 34 C30.4 38.4 17.6 38.4 12.6 34 Z" fill="var(--ct-mono-shade)" opacity=".6" />
      <path d="M12.4 22 C8 20.6 7.4 14.6 12 13.4 C11.6 8.6 17.6 6 20.6 9.4 C23 5 29.6 5.6 30.6 10.4 C35.4 8.6 39.6 13.4 36.6 17.4 C40.4 19 39 24 35.4 23.6 C33 20 28.6 18 24 18 C19.4 18 15 19.6 12.4 22 Z" fill="var(--ct-mono-light)" {...line} />
      <path d="M17 13.6 q2 -2.4 4.4 -.6 M26.4 12.4 q2.4 -2 4.6 .2" fill="none" stroke={INK} strokeWidth=".9" strokeLinecap="round" opacity=".45" />
      <path d="M16 28 q2.4 2.2 4.8 0 M27.2 28 q2.4 2.2 4.8 0" fill="none" stroke={INK} strokeWidth="1.5" strokeLinecap="round" />
      <path d="M22 34.4 L24 36.2 L26 34.4 M24 36.2 L24 38.4" fill="none" stroke={INK} strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

const PIPS = {
  1: [[14, 14]],
  2: [[8.4, 8.4], [19.6, 19.6]],
  3: [[8.4, 8.4], [14, 14], [19.6, 19.6]],
  4: [[8.4, 8.4], [19.6, 8.4], [8.4, 19.6], [19.6, 19.6]],
  5: [[8.4, 8.4], [19.6, 8.4], [14, 14], [8.4, 19.6], [19.6, 19.6]],
  6: [[8.4, 8], [19.6, 8], [8.4, 14], [19.6, 14], [8.4, 20], [19.6, 20]],
}

export function Die({ value, size = 28, className = '', label }) {
  return (
    <svg className={`ct-die ${className}`.trim()} viewBox="0 0 28 28" width={size} height={size}
         role="img" aria-label={label || String(value)}>
      <rect x="1.4" y="2.4" width="25.2" height="25.2" rx="6.4" fill="#cbb98f" />
      <rect x="1.4" y="1" width="25.2" height="25.2" rx="6.4" fill="#fffaf0" stroke={INK} strokeWidth="1.4" />
      {(PIPS[value] || []).map(([cx, cy], i) => (
        <circle key={i} cx={cx} cy={cy - 0.4} r="2.15" fill={value === 1 ? '#d9534a' : INK} />
      ))}
    </svg>
  )
}

/** A wedge of cheese, as a small mark. */
export function CheeseMark({ size = 18, gone = false, className = '' }) {
  return (
    <svg className={`ct-mark ${className}`.trim()} viewBox="0 0 24 24" width={size} height={size} aria-hidden="true">
      {gone ? (
        <>
          <ellipse cx="12" cy="17.4" rx="9.6" ry="3.4" fill="var(--ct-mono-light, #f4efe6)" stroke={INK} strokeWidth="1.3" />
          <circle cx="8.4" cy="16.8" r="1" fill="#e9b93f" /><circle cx="13.6" cy="18" r=".9" fill="#e9b93f" /><circle cx="16" cy="16.4" r=".7" fill="#e9b93f" />
        </>
      ) : (
        <>
          <path d="M2.6 16.4 L20.8 7 C22.2 8.6 22.6 12 22.2 16.4 Z" fill="#ffd45c" stroke={INK} strokeWidth="1.3" strokeLinejoin="round" />
          <path d="M2.6 16.4 L22.2 16.4 L22.2 20.4 L2.6 20.4 Z" fill="#f0b53a" stroke={INK} strokeWidth="1.3" strokeLinejoin="round" />
          <circle cx="15.6" cy="12.8" r="1.5" fill="#f0b53a" /><circle cx="9" cy="18.4" r="1.2" fill="#d99a26" /><circle cx="17.6" cy="18.2" r="1" fill="#d99a26" />
        </>
      )}
    </svg>
  )
}
