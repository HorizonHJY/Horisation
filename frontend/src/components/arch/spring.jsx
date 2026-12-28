import React from 'react'
import './spring.css'

export default function Spring({ menu, id, children }) {
  const flowers = menu
    ? [[43,54,1.2], [65,27,1.03], [111,39,1.08]]
    : [[43,54,1.04], [65,27,.86], [111,39,.85], [87,21,.52], [126,61,.52]]
  return <>
    <defs>
      <linearGradient id={id} x2=".65" y2="1">
        <stop stopColor="#ffdad3"/><stop offset=".46" stopColor="#ffa6a0"/><stop offset="1" stopColor="#e95b71"/>
      </linearGradient>
      <g id={id + 'petal'}>
        <path fill={`url(#${id})`} d="M0 2C-4-1-11-10-7.8-15Q-5-19-.8-16Q2-20 6-16Q12-10 0 2"/>
        <path fill="#ef7884" d="M0 1Q3-7 5-15Q10-10 0 1"/>
        <path fill="#ffddd2" d="M-1-4Q-7-10-6-13Q-9-9-1-4"/>
      </g>
      <g id={id + 'flower'}>
        {[0,72,144,216,288].map(r => <use key={r} href={'#' + id + 'petal'} transform={`rotate(${r})`}/>)}
        <circle r="5" fill="#ffd569" stroke="#fff1c0" strokeWidth="2" strokeDasharray="2 2.5"/>
      </g>
    </defs>
    {children}
    {[[42,53,-50,1],[51,41,-12,.81],[66,29,-60,.65],[108,39,40,1.05],[115,47,84,.83]].map(([x,y,r,k]) =>
      <g key={x} transform={`translate(${x} ${y}) rotate(${r}) scale(${k})`}>
        <path fill="#abd274" d="M0 0Q-14-15 2-30Q14-11 0 0"/>
        <path fill="#4b9e70" d="M0 0Q3-11 2-30Q14-11 0 0"/>
      </g>)}
    {flowers.map(([x,y,k], i) => <g key={x} transform={`translate(${x} ${y}) rotate(${20*i}) scale(${k})`}>
      <use href={'#' + id + 'flower'} className="arch-bloom" style={{ animationDelay: -7.8 + i * .37 + 's' }}/>
    </g>)}
    {!menu && [0,1].map(i => <g key={i} transform={`translate(${62+i*44} 34) scale(.7)`}>
      <use href={'#' + id + 'petal'} className="arch-petal" style={{ animationDelay: i ? '-4s' : '0s' }}/>
    </g>)}
  </>
}
