import React from 'react'

// One parametric SVG for every crop and growth stage. Ground line is y=100 in a
// 120x120 box; plants grow upward from (60,100). Shared parts below, one small
// drawing function per crop. A crop with more stages adds cases to its function.
const SOIL = '#826347', SOIL_LIGHT = '#ae8b63', WOOD = '#7a5a3a', DRY = '#a08a63'
export const CROP_COLOURS = {
  carrot: ['#4f8a45', '#f08a3c'], wheat: ['#7c9a4a', '#d9b24c'], soybean: ['#4f8553', '#b9b467'],
  corn: ['#5a8f43', '#f2c94c'], rapeseed: ['#5f8f52', '#f0d23c'], sunflower: ['#4f7f42', '#f2b632'],
  cotton: ['#5f8250', '#f7f3ea'], strawberry: ['#4a8a54', '#d9454f'], watermelon: ['#4d8a52', '#2f7d46'],
  grape: ['#56895c', '#7d55a6'], mango: ['#5c9450', '#f0a23c'], durian: ['#3f6f45', '#b8b45f'],
}
const SPROUT = { wheat: 'grass', corn: 'grass', carrot: 'feather', watermelon: 'vine', strawberry: 'vine', grape: 'vine', mango: 'tree', durian: 'tree' }

const E = (cx, cy, rx, ry, rot, fill, key) => <ellipse key={key} cx={cx} cy={cy} rx={rx} ry={ry} fill={fill} transform={rot ? `rotate(${rot} ${cx} ${cy})` : undefined} />
const L = (d, stroke, width, key, extra) => <path key={key} d={d} stroke={stroke} strokeWidth={width} fill="none" strokeLinecap="round" strokeLinejoin="round" {...extra} />
const dark = '#2f5a35'

function Sprout({ kind, leaf }) {
  if (kind === 'grass') return <>{L('M60 100 Q56 88 50 80', leaf, 3.5, 'a')}{L('M60 100 L60 75', leaf, 3.5, 'b')}{L('M60 100 Q64 88 70 81', leaf, 3.5, 'c')}</>
  if (kind === 'feather') return <>{[-22, 0, 22].map(a => <g key={a} transform={`rotate(${a} 60 100)`}>{L('M60 100 L60 78', leaf, 7, 'f', { strokeDasharray: '2 2.4', strokeLinecap: 'butt' })}{L('M60 100 L60 78', leaf, 1.6, 'm')}</g>)}</>
  if (kind === 'tree') return <>{L('M60 100 L60 82', WOOD, 3.5, 's')}{E(52, 80, 9, 4.5, -30, leaf, 'a')}{E(68, 80, 9, 4.5, 30, leaf, 'b')}{E(60, 74, 4.5, 8, 0, leaf, 'c')}</>
  if (kind === 'vine') return <>{L('M60 100 Q59 94 60 90', leaf, 3, 's')}{E(53, 88, 8, 6.5, -15, leaf, 'a')}{E(67, 88, 8, 6.5, 15, leaf, 'b')}{L('M66 84 q7 -5 4 -10 q-3 -3 -5 1', leaf, 1.6, 't')}</>
  return <>{L('M60 100 Q59 92 60 85', leaf, 3, 's')}{E(52, 83, 9, 5, -25, leaf, 'a')}{E(68, 83, 9, 5, 25, leaf, 'b')}</>
}

const trifoliate = (x, y, r, fill, key) => <g key={key}>{E(x - r * .8, y + r * .3, r, r * .78, -25, fill)}{E(x + r * .8, y + r * .3, r, r * .78, 25, fill)}{E(x, y - r * .6, r * .85, r, 0, fill)}</g>
const berry = (x, y, s, fill, key) => <g key={key} transform={`translate(${x} ${y}) scale(${s})`}><path d="M-8 -4 Q0 -10 8 -4 Q8 7 0 13 Q-8 7 -8 -4Z" fill={fill} /><path d="M-6 -5 L0 -2 6 -5 3 -9 -3 -9Z" fill={dark} />{[[-3, 1], [3, 1], [0, 6]].map(([a, b]) => <circle key={a + '' + b} cx={a} cy={b} r="1" fill="#f6dc8a" />)}</g>
const bunch = (x, y, fill, key) => <g key={key} fill={fill}>{[[0, 0], [-5, 0], [5, 0], [-2.5, 5], [2.5, 5], [0, 10]].map(([a, b]) => <circle key={a + '' + b} cx={x + a} cy={y + b} r="3.6" />)}</g>
const boll = (x, y, fill, key) => <g key={key}><path d={`M${x - 6} ${y + 4} L${x} ${y + 9} L${x + 6} ${y + 4}Z`} fill={WOOD} />{[[-3.5, 0], [3.5, 0], [0, -4], [0, 2]].map(([a, b]) => <circle key={a + '' + b} cx={x + a} cy={y + b} r="4.6" fill={fill} />)}</g>
const spiky = (x, y, s, fill, key) => <g key={key} transform={`translate(${x} ${y}) scale(${s})`}><path d="M0 -13 L5 -8 12 -8 10 -1 15 5 8 9 7 16 0 13 -7 16 -8 9 -15 5 -10 -1 -12 -8 -5 -8Z" fill={fill} stroke="#6f7036" strokeWidth="1.5" /></g>
// The shaded underside of a leaf mass (cx, cy, rx, ry) and the light along its top. Only a tree standing on a plot gets these (`rich`): at icon size they are noise.
const P = ([cx, cy, rx, ry], deg, k = 1) => `${(cx + rx * k * Math.cos(deg * Math.PI / 180)).toFixed(1)} ${(cy + ry * k * Math.sin(deg * Math.PI / 180)).toFixed(1)}`
const volume = (masses, key) => <g key={key}>{masses.map((m, i) => <React.Fragment key={i}>
  <path d={`M${P(m, -25)} A${m[2]} ${m[3]} 0 0 1 ${P(m, 150)} Q${P(m, 62, .42)} ${P(m, -25)}Z`} fill="#1f4a35" opacity=".3" />
  <path d={`M${P(m, 188, .8)} A${m[2] * .8} ${m[3] * .8} 0 0 1 ${P(m, 262, .8)}`} fill="none" stroke="#e9f7b8" strokeWidth="2.6" strokeLinecap="round" opacity=".5" /></React.Fragment>)}</g>
const Fruit = ({ children }) => <g className="farm-crop-fruit">{children}</g>

const DRAW = {
  carrot(ripe, leaf, fruit) {
    const top = ripe ? 80 : 98
    return <>
      {[-38, -19, 0, 19, 38].map(a => <g key={a} transform={`rotate(${a} 60 ${top})`}>{L(`M60 ${top} L60 ${top - 38}`, leaf, 9, 'f', { strokeDasharray: '2.2 2.6', strokeLinecap: 'butt' })}{L(`M60 ${top} L60 ${top - 38}`, leaf, 1.8, 'm')}</g>)}
      {ripe ? <Fruit><path d="M49 82 Q60 73 71 82 Q69 99 60 109 Q51 99 49 82Z" fill={fruit} />{L('M54 88 h6 M60 95 h5 M56 101 h4', '#c96a22', 1.4, 'r')}</Fruit> : E(60, 99, 7, 3.5, 0, fruit, 'shoulder')}
    </>
  },
  wheat(ripe, leaf, fruit) {
    const stalk = ripe ? '#c9a44a' : leaf
    return <>{[-18, -9, 0, 9, 18].map((dx, i) => {
      const x = 60 + dx, tip = 60 + dx * 1.5, y = 50 + Math.abs(dx) * .35
      return <g key={dx}>{L(`M${x} 100 Q${x} 78 ${tip} ${y}`, stalk, 2.4, 's')}
        {(ripe || i % 2 === 0) && <g className={ripe ? 'farm-crop-fruit' : undefined}>{L(`M${tip} ${y + 2} L${tip + dx * .12} ${y - 15}`, ripe ? fruit : '#93ad55', ripe ? 7.5 : 5, 'e', { strokeDasharray: '3.6 1.4', strokeLinecap: 'butt' })}{ripe && L(`M${tip + dx * .12} ${y - 15} l${dx * .05 - 2} -7 M${tip + dx * .12} ${y - 15} l${dx * .05 + 2} -7`, fruit, 1, 'awn')}</g>}
        {!ripe && L(`M${x} 88 q${dx < 0 ? -9 : 9} -8 ${dx < 0 ? -12 : 12} -2`, leaf, 2.2, 'l')}</g>
    })}</>
  },
  soybean(ripe, leaf, fruit) {
    const pod = (x, y, r, key) => <g key={key} transform={`rotate(${r} ${x} ${y})`}><path d={`M${x - 3.2} ${y} q-1.5 8 0 15 q3.2 3 6.4 0 q1.5 -7 0 -15Z`} fill={ripe ? fruit : '#7fae62'} /><path d={`M${x} ${y + 3} v9`} stroke="#8b8a45" strokeWidth=".9" /></g>
    return <>{L('M60 100 Q58 82 60 60 M60 86 Q48 80 42 70 M60 82 Q72 76 78 66', leaf, 3, 's')}
      {trifoliate(40, 66, 8, leaf, 'a')}{trifoliate(80, 62, 8, leaf, 'b')}{trifoliate(60, 52, 9, leaf, 'c')}{trifoliate(49, 86, 6.5, '#5f9461', 'd')}{trifoliate(72, 86, 6.5, '#5f9461', 'e')}
      <Fruit>{pod(52, 70, 12, 'p1')}{pod(67, 68, -12, 'p2')}{ripe && pod(60, 74, 0, 'p3')}</Fruit></>
  },
  corn(ripe, leaf, fruit) {
    const top = ripe ? 30 : 42
    return <>{L(`M60 100 L60 ${top}`, '#6c9a48', 5, 's')}
      {L('M60 88 Q42 74 28 86', leaf, 6, 'a')}{L('M60 76 Q78 60 94 72', leaf, 6, 'b')}{L('M60 64 Q44 48 30 58', leaf, 5.5, 'c')}{L(`M60 ${top + 12} Q76 ${top - 2} 88 ${top + 8}`, leaf, 5, 'd')}
      {ripe ? <><g>{L('M60 30 l-6 -9 M60 30 l0 -11 M60 30 l6 -9', '#d8b55a', 2, 't')}</g>
        <Fruit>{E(70, 68, 7, 14, 14, fruit, 'c1')}<path d="M64 80 Q62 66 68 58 Q66 72 72 82Z" fill="#7fae52" />{L('M67 60 l5 20 M71 58 l5 20', '#d9a932', .9, 'k')}{E(50, 82, 6, 11, -14, fruit, 'c2')}<path d="M55 92 Q57 80 52 73 Q54 84 48 92Z" fill="#7fae52" /></Fruit></>
        : L('M60 42 Q58 34 62 30', leaf, 4, 'tip')}</>
  },
  rapeseed(ripe, leaf, fruit) {
    const tops = [[40, 50], [60, 38], [80, 50]]
    return <>{L('M60 100 Q52 78 40 54 M60 100 L60 42 M60 100 Q68 78 80 54', leaf, 2.6, 's')}
      {E(46, 90, 13, 6, 25, leaf, 'a')}{E(74, 90, 13, 6, -25, leaf, 'b')}{E(60, 82, 6, 11, 0, '#6d9c5c', 'c')}
      <Fruit>{tops.map(([x, y]) => <g key={x} fill={ripe ? fruit : '#8fb468'}>{(ripe ? [[0, 0], [-6, 3], [6, 3], [-3, -6], [3, -6], [0, 8], [-8, -3], [8, -3]] : [[0, 0], [-4, 3], [4, 3], [0, -5]]).map(([a, b]) => <circle key={a + '' + b} cx={x + a} cy={y + b} r={ripe ? 4 : 3} />)}{ripe && <circle cx={x} cy={y} r="1.6" fill="#c98a1e" />}</g>)}</Fruit></>
  },
  sunflower(ripe, leaf, fruit) {
    return <>{L('M60 100 Q57 72 60 46', '#5f8f48', 5, 's')}{E(45, 78, 14, 8, 25, leaf, 'a')}{E(75, 68, 14, 8, -25, leaf, 'b')}
      {ripe ? <Fruit><g fill={fruit}>{Array.from({ length: 14 }, (_, i) => <ellipse key={i} cx="60" cy="24" rx="4.6" ry="10" transform={`rotate(${i * 360 / 14} 60 40)`} />)}</g><circle cx="60" cy="40" r="11.5" fill="#6b4a2b" /><circle cx="60" cy="40" r="6" fill="#8a6238" /></Fruit>
        : <g><circle cx="60" cy="42" r="9" fill="#6e9a4e" />{[-28, 0, 28].map(a => <path key={a} d="M54 40 L60 26 L66 40Z" fill={leaf} transform={`rotate(${a} 60 42)`} />)}</g>}</>
  },
  cotton(ripe, leaf, fruit) {
    const spots = [[40, 56], [60, 44], [80, 56], [52, 74]]
    return <>{L('M60 100 Q58 80 60 50 M60 84 Q48 74 40 62 M60 80 Q72 72 80 62', WOOD, 3, 's')}
      {E(46, 84, 11, 7, 20, leaf, 'a')}{E(74, 82, 11, 7, -20, leaf, 'b')}{E(70, 60, 9, 6, -30, leaf, 'c')}{E(50, 62, 9, 6, 30, leaf, 'd')}
      <Fruit>{spots.map(([x, y], i) => ripe ? boll(x, y, fruit, i) : <g key={i}><circle cx={x} cy={y} r="5.5" fill="#88ab66" /><path d={`M${x - 5} ${y + 1} L${x} ${y - 8} L${x + 5} ${y + 1}Z`} fill="#6f9654" /></g>)}</Fruit></>
  },
  strawberry(ripe, leaf, fruit) {
    const flower = (x, y, key) => <g key={key}>{[0, 72, 144, 216, 288].map(a => <circle key={a} cx={x} cy={y - 4} r="3" fill="#fbf7ef" transform={`rotate(${a} ${x} ${y})`} />)}<circle cx={x} cy={y} r="2.2" fill="#eec643" /></g>
    return <>{trifoliate(38, 84, 9, leaf, 'a')}{trifoliate(82, 84, 9, leaf, 'b')}{trifoliate(60, 70, 10.5, leaf, 'c')}{trifoliate(48, 74, 8, '#5b9a62', 'd')}{trifoliate(72, 74, 8, '#5b9a62', 'e')}
      {ripe ? <Fruit>{berry(46, 92, 1, fruit, 1)}{berry(74, 92, 1, fruit, 2)}{berry(60, 86, 1.12, fruit, 3)}</Fruit> : <>{flower(50, 88, 1)}{flower(70, 86, 2)}</>}</>
  },
  watermelon(ripe, leaf, fruit) {
    return <>{L('M18 97 Q36 82 56 94 T102 92', leaf, 3, 'v')}{L('M96 90 q8 -6 3 -11 q-4 -2 -5 2', leaf, 1.6, 't')}
      {E(30, 86, 11, 8, -20, leaf, 'a')}{E(92, 82, 10, 7.5, 20, leaf, 'b')}{!ripe && E(50, 84, 10, 7.5, 10, '#5b9a62', 'c')}
      {ripe ? <Fruit><ellipse cx="60" cy="84" rx="26" ry="19" fill={fruit} /><g fill="none" stroke="#1f5a32" strokeWidth="3.4" strokeLinecap="round"><path d="M44 70 Q38 84 44 98" /><path d="M56 66 Q52 84 56 102" /><path d="M68 66 Q72 84 68 102" /><path d="M79 71 Q84 84 78 97" /></g><ellipse cx="50" cy="75" rx="7" ry="3.5" fill="#7fc08a" opacity=".55" /></Fruit>
        : <Fruit><ellipse cx="72" cy="93" rx="9" ry="7" fill="#58a865" /><path d="M68 88 Q66 93 68 98 M76 88 Q78 93 76 98" stroke="#2f7d46" strokeWidth="1.6" fill="none" /></Fruit>}</>
  },
  grape(ripe, leaf, fruit) {
    return <>{L('M28 100 L28 40 M92 100 L92 40', WOOD, 4, 'posts')}{L('M24 46 L96 46 M24 66 L96 66', '#9b7f5c', 1.8, 'wire')}
      {L('M60 100 Q54 82 60 66 Q64 54 48 46 M60 66 Q70 56 82 46', '#6f8f55', 3, 'vine')}
      {[[42, 46], [60, 42], [78, 46], [50, 64], [72, 64]].map(([x, y], i) => E(x, y, 9.5, 8, i % 2 ? 20 : -20, i > 2 ? '#64986a' : leaf, i))}
      {ripe && <Fruit>{bunch(44, 56, fruit, 1)}{bunch(64, 54, fruit, 2)}{bunch(82, 58, fruit, 3)}</Fruit>}</>
  },
  mango(ripe, leaf, fruit, mature, rich) {
    return <>{L('M60 100 Q57 84 60 68 M60 78 Q50 72 46 64', WOOD, 6, 't')}
      <g fill={leaf}><circle cx="60" cy="46" r="23" /><circle cx="40" cy="58" r="17" /><circle cx="80" cy="58" r="17" /></g>
      <g fill="#6fa862" opacity=".8"><ellipse cx="52" cy="38" rx="10" ry="4" transform="rotate(-25 52 38)" /><ellipse cx="74" cy="48" rx="10" ry="4" transform="rotate(25 74 48)" /><ellipse cx="38" cy="56" rx="9" ry="3.6" transform="rotate(-10 38 56)" /></g>
      {rich && volume([[40, 58, 17, 17], [80, 58, 17, 17], [60, 46, 23, 23]], 'v')}
      {ripe && <Fruit>{[[44, 64, 15], [60, 56, -10], [76, 66, 15], [62, 72, 0]].map(([x, y, r], i) => <g key={i} transform={`rotate(${r} ${x} ${y})`}><ellipse cx={x} cy={y} rx="5.6" ry="7.6" fill={fruit} /><ellipse cx={x + 1.6} cy={y - 2} rx="2.6" ry="3.6" fill="#e2683c" opacity=".75" /></g>)}</Fruit>}</>
  },
  durian(ripe, leaf, fruit, mature, rich) {
    const k = ripe || mature ? 1 : .8
    return <g transform={k === 1 ? undefined : `translate(${60 * (1 - k)} ${100 * (1 - k)}) scale(${k})`}>{L('M60 100 L60 50', WOOD, 7, 't')}
      <g fill={leaf}><ellipse cx="60" cy="70" rx="31" ry="14" /><ellipse cx="60" cy="52" rx="25" ry="13" /><ellipse cx="60" cy="35" rx="17" ry="12" /></g>
      <g fill="#558a5b" opacity=".7"><ellipse cx="50" cy="66" rx="12" ry="4" /><ellipse cx="68" cy="49" rx="10" ry="3.6" /><ellipse cx="57" cy="32" rx="7" ry="3" /></g>
      {rich && volume([[60, 70, 31, 14], [60, 52, 25, 13], [60, 35, 17, 12]], 'v')}
      {ripe && <Fruit>{spiky(42, 78, .62, fruit, 1)}{spiky(62, 84, .7, fruit, 2)}{spiky(80, 76, .62, fruit, 3)}</Fruit>}</g>
  },
}

export const WILT = { transform: 'skewX(-9deg) scaleY(.92)', transformBox: 'fill-box', transformOrigin: '50% 100%', filter: 'saturate(.5) brightness(.95)' }

/** One plant rooted at (60,100), in the colours given; `rich` adds the detail a large tree needs: the shop icon and the plants standing on a plot (FieldCrop) share this drawing. */
export function drawPlant(crop, stage, leaf, fruit, mature = false, dry = DRY, rich = false) {
  if (stage === 'withered') return <g>{L('M56 100 Q52 86 44 84 M60 100 Q62 84 72 80 M64 100 Q70 92 78 94', dry, 2.6, 'dry')}{E(44, 84, 6, 2.6, 20, dry, 'a')}{E(73, 80, 6, 2.6, -30, dry, 'b')}</g>
  if (stage === 'sprout') return <Sprout kind={SPROUT[crop]} leaf={leaf} />
  if (stage === 'growing' || stage === 'ripe') return (DRAW[crop] || DRAW.carrot)(stage === 'ripe', leaf, fruit, mature, rich)
  return null
}

/** stage: seed | sprout | growing | ripe | withered. `ground={false}` leaves the
 *  soil to the plot tile. `wilt` droops a ripe crop that is close to withering.
 *  `mature` keeps a tree full-size between fruit cycles. */
export default function CropArt({ crop, stage = 'ripe', size = 96, ground = true, wilt = false, mature = false }) {
  const [leaf, fruit] = CROP_COLOURS[crop] || CROP_COLOURS.carrot
  const plant = drawPlant(crop, stage, leaf, fruit, mature)
  return <svg className="farm-crop" data-crop={crop || undefined} data-stage={stage} width={size} height={size} viewBox="0 0 120 120" aria-hidden="true" focusable="false">
    {ground && <><ellipse cx="60" cy="101" rx="46" ry="11" fill={SOIL} /><path d="M24 101 Q60 89 96 101" fill="none" stroke={SOIL_LIGHT} strokeWidth="2" /></>}
    {stage === 'seed' && ground && <ellipse cx="60" cy="95" rx="5" ry="3" fill="#d9b881" />}
    {plant && <g className="farm-crop-plant" style={wilt ? WILT : undefined}>{plant}</g>}
  </svg>
}
