import React from 'react'
import Drift from './Drift'
import './autumn.css'

function Leaf({ kind }) {
  if (kind === 1) return <>
    <path fill="#ffc65e" d="M0 0Q-14-15 2-30Q14-11 0 0"/>
    <path fill="#e69822" d="M0 0Q3-11 2-30Q14-11 0 0"/>
    <path stroke="#af6520" d="M-.6 4Q1-10 2-26"/>
  </>
  return <>
    <path fill={kind ? '#f16f45' : '#f78e47'} d="M0 6Q-4 3-13 6L-11 2L-18-5L-12-6L-13-11L-5-8L-6-15L-3-14L0-22L4-14L7-16L6-8L13-12L12-6L18-5L11 2L13 6Q5 4 0 6Z"/>
    <path fill={kind ? '#bb422f' : '#d5542d'} d="M0 6L0-22L4-14L7-16L6-8L13-12L12-6L18-5L11 2L13 6Q5 4 0 6Z"/>
    <path stroke="#ffe899" strokeWidth="1.12" d="M0 5L0-15M0 1L-10-5M0 1L10-5"/>
    <path stroke="#983e2a" strokeWidth="1.7" d="M0 5Q-1 10 3 14"/>
  </>
}

export default function Autumn({ menu, children }) {
  const leaves = menu ? [[42,.25,1.12],[87,.56,1.3],[118,.87,1.01]]
    : [[39,.25,1],[79,.61,1.06],[123,.48,.9],[68,.89,.72]]
  return <>
    {children}
    {!menu && <path className="arch-breeze" stroke="#e4ab68" strokeWidth="1.15"
      d="M7 66C39 82 97 78 86 56C79 42 61 57 76 70S115 89 152 68"/>}
    <g transform="translate(39 114) rotate(-86) scale(.67)"><Leaf kind={2}/></g>
    <g transform="translate(116 115) rotate(100) scale(.77)"><Leaf kind={1}/></g>
    {leaves.map(([x,phase,size], i) => <Drift key={x} {...{x, phase, size}}><Leaf kind={i % 3}/></Drift>)}
  </>
}
