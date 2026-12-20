import React, { useId } from 'react'

// Palette + fruit primitive, shared across all five growth stages.
const PALETTES = {
  carrot: ['#568248', '#ef944d', 'root'], wheat: ['#868349', '#dbb95e', 'grain'],
  soybean: ['#548257', '#b6bd70', 'pod'], corn: ['#5c8544', '#f1cb61', 'pod'],
  rapeseed: ['#638253', '#e6c84a', 'flower'], sunflower: ['#527844', '#e6b342', 'flower'],
  cotton: ['#6c8554', '#f5eee2', 'flower'], strawberry: ['#558859', '#d76869', 'heart'],
  watermelon: ['#568858', '#77a25e', 'round'], grape: ['#578460', '#9f80b5', 'bunch'],
  mango: ['#548557', '#e9ad55', 'pod'], durian: ['#54734b', '#b8b45f', 'spike'],
}
function Fruit({ shape, color }) {
  if (shape === 'root' || shape === 'heart') return <path d="M-10 0 Q-14 -12 0 -7 Q14 -12 10 0 L0 22Z" fill={color} />
  if (shape === 'spike') return <path d="M0 -13 L5 -8 12 -8 10 -1 15 5 8 9 7 16 0 13 -7 16 -8 9 -15 5 -10 -1 -12 -8 -5 -8Z" fill={color} />
  if (shape === 'flower') return <g fill={color}>{[0,60,120,180,240,300].map(a => <ellipse key={a} rx="5" ry="11" cy="-9" transform={`rotate(${a})`} />)}<circle r="6" fill="#82603d" /></g>
  if (shape === 'grain' || shape === 'bunch') return <g fill={color}>{[-1,0,1].map(i => <g key={i}><ellipse cx={i * 6} cy={i * 5} rx="5" ry="7" /><ellipse cx={i * 5} cy={12 + i * 3} rx="4" ry="6" /></g>)}</g>
  return <ellipse rx={shape === 'round' ? 17 : 9} ry="15" fill={color} stroke="#48633e" strokeWidth="1.5" />
}
export default function CropArt({ crop, stage = 'ripe', size = 96 }) {
  const glow = useId().replace(/:/g, '')
  const [leaf, fruit, shape] = PALETTES[crop] || PALETTES.carrot
  const height = { seed: 0, sprout: 16, growing: 32, ripe: 42, withered: 22 }[stage] ?? 32
  const tree = crop === 'durian' && height > 16
  return <svg width={size} height={size} viewBox="0 0 120 120" aria-hidden="true" focusable="false">
    {tree && stage === 'ripe' && <defs><filter id={glow} x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="3" result="blur" /><feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge></filter></defs>}
    <ellipse cx="60" cy="101" rx="46" ry="11" fill="#826347" /><path d="M24 101 Q60 89 96 101" fill="none" stroke="#ae8b63" strokeWidth="2" />
    {!height ? <ellipse cx="60" cy="95" rx="5" ry="3" fill="#d9b881" /> : <g className="farm-crop-stem" style={stage === 'withered' ? { filter: 'grayscale(1)' } : undefined}>
      <path d={stage === 'withered' ? 'M60 97 Q64 58 80 78' : `M60 97 Q56 76 60 ${94-height}`} stroke={tree ? '#795b3b' : leaf} strokeWidth={tree ? 7 : 4} fill="none" strokeLinecap="round" />
      {tree ? <g fill={leaf}><circle cx="60" cy="43" r="25" /><circle cx="39" cy="58" r="22" /><circle cx="81" cy="58" r="22" /></g> : <g fill={leaf}><ellipse cx="46" cy={88-height/2} rx="17" ry="7" transform={`rotate(30 46 ${88-height/2})`} /><ellipse cx="73" cy={82-height/2} rx="16" ry="7" transform={`rotate(-30 73 ${82-height/2})`} /></g>}
      {stage === 'ripe' && <g filter={tree ? `url(#${glow})` : undefined}>{(tree ? [38,62,83] : [60]).map((x,i) => <g key={x} transform={`translate(${x} ${tree ? 72 + i % 2 * 8 : 57}) scale(${tree ? .65 : 1})`}><Fruit shape={shape} color={fruit} /></g>)}</g>}
    </g>}
  </svg>
}
