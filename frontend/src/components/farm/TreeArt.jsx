import React, { memo } from 'react'

/** How a ripe crop close to withering droops; FieldCrop's pictures droop the same way. */
export const WILT = { transform: 'skewX(-9deg) scaleY(.92)', transformBox: 'fill-box', transformOrigin: '50% 100%', filter: 'saturate(.5) brightness(.95)' }

// The two fruit trees as they stand on the lawn beside the field. One drawing per
// tree in a 100 x 115 box, the trunk entering the ground at (50, 110): a bark
// trunk with branches, a crown built from scalloped leaf masses in three tones
// with single leaves laid over them, and fruit hanging on stalks. The shop icon
// keeps the small CropArt drawing; this one is only for a tree in its place.
const TONES = {
  mango: { deep: '#2c6537', mid: '#44893f', light: '#6bb04f', shine: '#a6d870', line: '#1c4428', under: '#8fb85a' },
  durian: { deep: '#21503a', mid: '#327048', light: '#4b9157', shine: '#86c173', line: '#153626', under: '#b59c58' },
}
const BARK = { base: '#7d5a3a', dark: '#573b25', light: '#a67f56', line: '#3f2a19' }

// Small seeded generator: the same tree is the same drawing on every render.
const seeded = seed => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
const f = n => n.toFixed(1)

/** A leaf mass: an ellipse whose edge is a row of rounded lobes. */
function lobes(cx, cy, rx, ry, rand, bump = .2) {
  const n = Math.max(7, Math.round((rx + ry) * .62))
  const at = (a, k) => `${f(cx + rx * k * Math.cos(a))} ${f(cy + ry * k * Math.sin(a))}`
  const ks = Array.from({ length: n }, () => 1 + (rand() - .5) * .12)
  let d = `M${at(-Math.PI / 2, ks[0])}`
  for (let i = 0; i < n; i++) {
    const a = -Math.PI / 2 + i * 2 * Math.PI / n, step = 2 * Math.PI / n
    d += `Q${at(a + step / 2, 1 + bump + (rand() - .5) * .1)} ${at(a + step, ks[(i + 1) % n])}`
  }
  return d + 'Z'
}

const leaf = (x, y, len, wide, deg, fill, line, key) => <path key={key} transform={`translate(${f(x)} ${f(y)}) rotate(${f(deg)})`}
  d={`M0 0Q${f(len * .45)} ${f(-wide)} ${f(len)} 0Q${f(len * .45)} ${f(wide)} 0 0Z`} fill={fill} stroke={line} strokeWidth=".3" strokeLinejoin="round" />

/** One mass with its lit cap and the leaves that break its surface and its edge. */
function Mass({ spec: [cx, cy, rx, ry, tone], kind, seed }) {
  const c = TONES[kind], rand = seeded(seed)
  const fill = [c.deep, c.mid, c.light][tone], cap = [c.mid, c.light, c.shine][tone]
  const count = Math.round(rx * ry / (kind === 'mango' ? 13 : 11))
  const leaves = Array.from({ length: count }, (_, i) => {
    const a = rand() * Math.PI * 2, r = .3 + rand() * .68
    const x = cx + rx * r * Math.cos(a), y = cy + ry * r * Math.sin(a), side = (x - cx) / rx
    // Mango leaves are long and hang; durian leaves are short, held flat, some showing the bronze underside.
    const deg = kind === 'mango' ? 90 - side * 62 + (rand() - .5) * 34 : (side < 0 ? 180 : 0) + side * -8 + (rand() - .5) * 64
    const pick = rand()
    const colour = kind === 'durian' && pick > .8 ? c.under : pick > .55 ? cap : pick > .2 ? fill : [c.deep, c.deep, c.mid][tone]
    return kind === 'mango' ? leaf(x, y, 6.4 + rand() * 2.6, 1.5, deg, colour, c.line, i) : leaf(x, y, 4.4 + rand() * 1.8, 1.7, deg, colour, c.line, i)
  })
  return <g>
    <path d={lobes(cx, cy, rx, ry, rand)} fill={fill} stroke={c.line} strokeWidth=".8" strokeLinejoin="round" />
    <path d={lobes(cx - rx * .16, cy - ry * .24, rx * .66, ry * .56, rand, .16)} fill={cap} opacity=".6" />
    <path d={`M${f(cx - rx * .1)} ${f(cy + ry * .82)}Q${f(cx + rx * .62)} ${f(cy + ry * .78)} ${f(cx + rx * .86)} ${f(cy + ry * .1)}`} fill="none" stroke="#0f2f1d" strokeWidth={f(ry * .2)} strokeLinecap="round" opacity=".16" />
    {leaves}
    <path d={`M${f(cx - rx * .62)} ${f(cy - ry * .2)}Q${f(cx - rx * .4)} ${f(cy - ry * .78)} ${f(cx + rx * .1)} ${f(cy - ry * .8)}`} fill="none" stroke="#e6f7b4" strokeWidth=".9" strokeLinecap="round" opacity=".55" />
  </g>
}

const bark = (d, key) => <path key={key} d={d} fill="none" stroke={BARK.line} strokeWidth=".45" strokeLinecap="round" opacity=".55" />

// Mango: a short trunk that forks low, and a broad round crown.
const MANGO_TRUNK = 'M43.6 110C45.6 101 45.8 92 44.8 83C40 77 33.6 71 28.6 62.6L31.8 60.6C36.6 66.6 42 70.6 46.8 72.6C47.8 66.6 48.6 62 48.8 56L52.2 56C52.2 62 53 67.6 54.2 72.6C59.4 70.4 65 66 70 60L73.2 62.2C68.2 70.6 61.4 77.6 56.4 83.6C55.4 92 55.6 101 57.6 110Z'
const MANGO_CROWN = [
  [50, 41, 39, 29, 0], [22, 53, 15, 13, 0], [78, 55, 15, 13, 0], [50, 59, 21, 11, 0],
  [33, 37, 19, 16, 1], [67, 39, 19, 16, 1], [50, 52, 17, 10, 1], [16, 46, 9, 8, 1], [85, 47, 8, 8, 1],
  [42, 23, 18, 12, 2], [63, 22, 14, 10, 2], [25, 37, 11, 9, 2], [52, 36, 12, 8, 2],
]
const MANGO_FRUIT = [[25, 70, -8, 1], [32.6, 73.6, 6, .92], [50.6, 75, 0, 1.06], [69, 73, -6, 1], [77, 68.6, 10, .9], [41, 62, 8, .84], [61.6, 63, -10, .86]]
const mango = (x, y, rot, k, ripe, key) => <g key={key} transform={`translate(${x} ${y}) rotate(${rot}) scale(${k})`}>
  <path d="M.4 -11.6L.2 -5.6" fill="none" stroke="#5f7a3a" strokeWidth=".9" strokeLinecap="round" />
  <path d="M.2 -6C4.6 -6.6 6.6 -1.2 5.2 3.2C4 7 .6 8.2 -1.6 6.6C-5.2 4 -5.6 -3.2 .2 -6Z" fill={ripe ? 'url(#ft-mango)' : '#8fb552'} stroke={ripe ? '#a04e1c' : '#4d7a36'} strokeWidth=".6" strokeLinejoin="round" />
  {ripe && <path d="M3.4 -3.4C5.4 -.6 5 3.4 2.6 6C4.8 3.4 4.4 -.4 3.4 -3.4Z M1 6.4C3 6.2 4.4 4.6 5 2.6C4.6 5.6 2.6 7.6 .2 7.2Z" fill="#d9482f" opacity=".5" />}
  <path d="M-2.6 -2.6Q-1.6 -4.6 .6 -4.8" fill="none" stroke="#fff6cf" strokeWidth=".9" strokeLinecap="round" opacity=".85" />
</g>

// Durian: a tall straight trunk with branches in tiers; the fruit hangs under them on thick stalks.
const DURIAN_TRUNK = 'M44.6 110C46.6 92 47.8 52 48.8 17L51.2 17C52.2 52 53.4 92 55.4 110Z'
const DURIAN_BRANCH = ['M49 81Q37 79 25 77', 'M51 82Q63 80 75 78', 'M49 61Q39 59 29 58', 'M51 62Q61 60 71 59', 'M49.4 44Q42 42 35 41.4', 'M50.6 45Q58 43 65 42.4']
const DURIAN_CROWN = [
  [27, 75, 16, 8.4, 0], [73, 76, 16, 8.4, 0], [50, 71, 15, 8, 1],
  [30, 56, 14, 8, 0], [70, 57, 14, 8, 0], [50, 52, 14, 8, 1],
  [36, 39, 12, 7.4, 1], [64, 40, 12, 7.4, 0], [50, 34, 12, 7.4, 2],
  [50, 21, 11.4, 9, 1], [44, 16, 8, 6.4, 2], [57, 26, 7.4, 5.6, 2], [20, 70, 8, 5.4, 2], [78, 53, 7, 5, 2], [27, 52, 7, 5, 2],
]
const DURIAN_FRUIT = [[37, 90.4, 1.08, 6], [62.6, 92, 1.16, 6.6], [26.6, 66.6, .9, 5], [73.4, 68, .94, 5.4], [56.6, 47.6, .8, 4]]
const SPIKES = Array.from({ length: 22 }, (_, i) => { const a = -Math.PI / 2 + i * Math.PI / 11, k = i % 2 ? 1 : 1.26; return `${f(6 * k * Math.cos(a))} ${f(7.2 * k * Math.sin(a))}` }).join('L')
const THORNS = [[-2.6, -3.4], [1.4, -3.8], [-.6, -1], [3, -.8], [-3.6, .6], [.6, 1.8], [-2, 3.4], [2.6, 3.6], [0, -5.6], [0, 5.2]]
const durian = (x, y, k, stalk, ripe, key) => <g key={key} transform={`translate(${x} ${y}) scale(${k})`}>
  <path d={`M0 ${-stalk - 8}L.2 -7`} fill="none" stroke={BARK.dark} strokeWidth="1.5" strokeLinecap="round" />
  <path d={`M${SPIKES}Z`} fill={ripe ? 'url(#ft-durian)' : '#7fa04a'} stroke={ripe ? '#55591f' : '#3f6030'} strokeWidth=".7" strokeLinejoin="round" />
  <path d="M1 6.2C4.4 4.6 5.4 .6 4.6 -3.4C6.6 1 5.4 6 1 6.2Z" fill="#4d4f16" opacity=".4" />
  {THORNS.map(([a, b]) => <path key={a + ' ' + b} d={`M${a - 1} ${b + .8}L${a} ${b - .9}L${a + 1} ${b + .8}`} fill="none" stroke={ripe ? '#6a6c24' : '#456b33'} strokeWidth=".55" strokeLinejoin="round" strokeLinecap="round" />)}
  <path d="M-3.4 -3Q-2.4 -5 -.4 -5.6" fill="none" stroke="#f6f3b8" strokeWidth=".8" strokeLinecap="round" opacity=".8" />
</g>

const Defs = () => <defs>
  <linearGradient id="ft-bark" x1="0" x2="1" y1="0" y2="0"><stop offset="0" stopColor={BARK.light} /><stop offset=".42" stopColor={BARK.base} /><stop offset="1" stopColor={BARK.dark} /></linearGradient>
  <linearGradient id="ft-mango" x1=".2" x2=".8" y1="0" y2="1"><stop offset="0" stopColor="#ffd75a" /><stop offset=".55" stopColor="#f7a52e" /><stop offset="1" stopColor="#e8662f" /></linearGradient>
  <radialGradient id="ft-durian" cx=".36" cy=".3" r=".8"><stop offset="0" stopColor="#dedb78" /><stop offset=".6" stopColor="#b3b350" /><stop offset="1" stopColor="#868a34" /></radialGradient>
</defs>

const sparkle = (x, y, r, key) => <path key={key} className="farm-tree-glint" d={`M${x} ${y - r}Q${x + r * .2} ${y - r * .2} ${x + r} ${y}Q${x + r * .2} ${y + r * .2} ${x} ${y + r}Q${x - r * .2} ${y + r * .2} ${x - r} ${y}Q${x - r * .2} ${y - r * .2} ${x} ${y - r}Z`} fill="#fffbe0" stroke="#f3d27a" strokeWidth=".3" />

function Trunk({ kind }) {
  if (kind === 'mango') return <g>
    <path d={MANGO_TRUNK} fill="url(#ft-bark)" stroke={BARK.line} strokeWidth=".8" strokeLinejoin="round" />
    {['M47.4 106Q48.6 96 47.6 86', 'M51 108Q52 99 51 90', 'M54 104Q53.4 96 54.4 89', 'M35 66Q39.6 71 44.6 74.6', 'M66 65.6Q61 71 56 75', 'M50.4 60L50.6 70'].map(bark)}
    <ellipse cx="49.4" cy="96" rx="1.4" ry="2" fill={BARK.dark} opacity=".6" />
    <path d="M43.6 110Q40 108.6 35.6 110.4M57.6 110Q61 108.4 65.6 110.6M50 110Q50.6 111.6 49 113" fill="none" stroke={BARK.base} strokeWidth="2" strokeLinecap="round" />
  </g>
  return <g>
    {DURIAN_BRANCH.map((d, i) => <path key={i} d={d} fill="none" stroke={BARK.dark} strokeWidth={2.4 - Math.floor(i / 2) * .5} strokeLinecap="round" />)}
    <path d={DURIAN_TRUNK} fill="url(#ft-bark)" stroke={BARK.line} strokeWidth=".8" strokeLinejoin="round" />
    {['M48.4 106Q49.4 90 49.2 74', 'M51.6 108Q52 94 51.4 80', 'M49.8 70Q50.4 56 50 42', 'M47.6 98L49 96M52.6 88L51.2 86M48.8 62L50 60'].map(bark)}
    <path d="M44.6 110Q41 108.6 37 110.4M55.4 110Q59 108.4 63 110.6" fill="none" stroke={BARK.base} strokeWidth="1.9" strokeLinecap="round" />
  </g>
}

/** A sapling: a thin stem tied to a stake, a few leaves. `tall` is the older one. */
function Sapling({ kind, tall }) {
  const c = TONES[kind], top = tall ? 80 : 97
  const sets = tall ? [[92, 5.6, 34], [86, 6.4, 28], [81, 6, 22]] : [[100, 4, 30]]
  return <g>
    {tall && <><path d="M55.6 110L55.2 78" stroke={BARK.light} strokeWidth="1.5" strokeLinecap="round" /><path d="M50.2 92L55.4 91" stroke="#e9dcb6" strokeWidth=".9" strokeLinecap="round" /></>}
    <path d={`M50 110Q49.2 ${(110 + top) / 2} 50 ${top}`} fill="none" stroke={tall ? BARK.base : c.mid} strokeWidth={tall ? 1.7 : 1.3} strokeLinecap="round" />
    {sets.map(([y, len, tilt], i) => <g key={i}>{leaf(50, y, len, 2, 180 + tilt, c.mid, c.line, 'l')}{leaf(50, y, len, 2, -tilt, c.light, c.line, 'r')}</g>)}
    {leaf(50, top + .4, tall ? 5.6 : 3.6, 1.8, -96, c.shine, c.line, 't')}
  </g>
}

/** stage: sown | sprout | growing | ripe. `mature` keeps a tree full-size (and shows green fruit) between fruit cycles. */
export default memo(function TreeArt({ crop, stage, mature = false, wilt = false }) {
  const kind = crop === 'durian' ? 'durian' : 'mango'
  const ripe = stage === 'ripe', full = ripe || mature, grown = stage === 'growing' || ripe
  const crown = kind === 'mango' ? MANGO_CROWN : DURIAN_CROWN
  const k = full ? 1 : .7
  return <svg className="farm-tree" data-crop={kind} data-stage={stage} viewBox="0 0 100 115" aria-hidden="true" focusable="false">
    <Defs />
    <g className="farm-crop-plant" style={wilt ? WILT : undefined}>
      {!grown ? <Sapling kind={kind} tall={stage === 'sprout'} /> : <g transform={k === 1 ? undefined : `translate(${50 * (1 - k)} ${110 * (1 - k)}) scale(${k})`}>
        {kind === 'durian' && <Trunk kind={kind} />}
        {kind === 'mango' && <Trunk kind={kind} />}
        {crown.map((spec, i) => <Mass key={i} spec={spec} kind={kind} seed={(kind === 'mango' ? 101 : 577) + i * 37} />)}
        {full && <g className="farm-crop-fruit">{kind === 'mango'
          ? MANGO_FRUIT.map(([x, y, rot, s], i) => mango(x, y, rot, ripe ? s : s * .62, ripe, i))
          : DURIAN_FRUIT.map(([x, y, s, stalk], i) => durian(x, y, ripe ? s : s * .6, stalk, ripe, i))}</g>}
        {ripe && [[20, 30, 2.6], [80, 34, 2.2], [56, 12, 2], [30, 80, 1.8]].map(([x, y, r], i) => sparkle(x, y, r, i))}
      </g>}
    </g>
  </svg>
})

/** The spot of lawn a tree stands on: its shadow, a ring of turned earth and the grass around it.
 *  `empty` is the bed waiting for a sapling (a stake with a tag), `level` the sign of a pit not open yet. */
export const TreeGround = memo(function TreeGround({ shade = 0, empty = false, level = null }) {
  const bed = empty || level != null
  return <svg className="farm-tree-ground" viewBox="0 0 100 115" aria-hidden="true" focusable="false">
    {shade > 0 && <ellipse cx={50 + 9 * shade} cy="111.4" rx={34 * shade} ry={8.4 * shade} fill="#143522" opacity=".3" />}
    <ellipse cx="50" cy="110.6" rx={bed ? 17 : 12} ry={bed ? 5.6 : 4} fill="#5b3f27" />
    <ellipse cx="50" cy="110" rx={bed ? 15.6 : 10.8} ry={bed ? 4.6 : 3.2} fill="#7a5636" />
    <path d={bed ? 'M36.6 109.4Q50 105.4 63.4 109.4' : 'M41 109.6Q50 106.8 59 109.6'} fill="none" stroke="#a37a51" strokeWidth=".9" strokeLinecap="round" />
    {bed && <ellipse cx="50" cy="110.6" rx="7.6" ry="2.2" fill="#3f2a19" opacity=".75" />}
    {(bed ? [[40, 111.6, 1.5], [60.4, 111.2, 1.3], [45, 113, 1], [56, 113.2, 1.1], [63, 109.4, .9]] : [[43.4, 111.4, 1.1], [57, 111.6, 1]]).map(([x, y, r]) => <ellipse key={x} cx={x} cy={y} rx={r * 1.3} ry={r * .8} fill="#93704a" />)}
    <ellipse cx={bed ? 34.6 : 40} cy="112.6" rx="1.5" ry=".9" fill="#b9b7a8" />
    {/* Grass closing over the edge of the earth. */}
    <g fill="none" strokeLinecap="round" strokeWidth="1.1">{(bed ? [[31, 111], [35.6, 114], [44, 115.4], [57, 115.6], [65, 113.6], [69, 110.6], [33.6, 107.6], [66.6, 107.4]] : [[37, 111.4], [41.6, 113.8], [58.4, 114], [63, 111.2]]).map(([x, y], i) => <g key={i} stroke={i % 2 ? '#3f8a3c' : '#6fb552'}>
      <path d={`M${x} ${y}q-1.6 -2.6 -3 -3.4`} /><path d={`M${x} ${y}v-4.4`} /><path d={`M${x} ${y}q1.6 -2.4 3 -3`} /></g>)}</g>
    {empty && <g>
      <path d="M50 110L50 93" stroke="#6b4a2c" strokeWidth="2" strokeLinecap="round" /><path d="M49.4 108L49.4 94" stroke="#a37a51" strokeWidth=".6" strokeLinecap="round" />
      <path d="M51 95.6L62 92.6L63.6 98.2L52 100.6Z" fill="#f1e2ba" stroke="#6b4a2c" strokeWidth=".7" strokeLinejoin="round" />
      {leaf(54.6, 97.4, 6, 1.7, -14, '#5aa348', '#2c6537', 'tag')}
    </g>}
    {level != null && <g>
      {[[38, 109], [61, 109.6]].map(([x, y]) => <g key={x} fill="none" stroke="#4f7a3f" strokeWidth="1.3" strokeLinecap="round"><path d={`M${x} ${y}q-3 -6 -6 -8`} /><path d={`M${x} ${y}v-10`} /><path d={`M${x} ${y}q3 -6 6 -7`} /></g>)}
      <rect x="48.4" y="88" width="3.2" height="22" rx=".8" fill="#7b5a38" />
      <rect x="33" y="71" width="34" height="19.6" rx="2.6" fill="#93693d" /><rect x="34.2" y="72" width="31.6" height="17.4" rx="2" fill="#d2a66f" />
      <path d="M38.6 84.6v-5.4a3.6 3.6 0 0 1 7.2 0v5.4" fill="none" stroke="#5a4026" strokeWidth="1.8" /><rect x="36.8" y="79.6" width="10.8" height="7.6" rx="1.5" fill="#5a4026" />
      <text x="56.6" y="85.6" textAnchor="middle" fontSize="12" fontWeight="700" fill="#5a4026" fontFamily="inherit">{level}</text>
    </g>}
  </svg>
})
