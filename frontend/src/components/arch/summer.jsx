import React from 'react'
import './summer.css'

export default function Summer({ menu, id, children }) {
  const lights = menu ? [[54,77,1.45],[83,56,1.34],[106,81,1.41]]
    : [[49,74,1.04],[80,51,.99],[110,73,1.02],[79,87,.82]]
  return <>
    <defs>
      <radialGradient id={id + 'sky'}>
        <stop stopColor="#162a47"/><stop offset=".44" stopColor="#213959"/>
        <stop offset=".68" stopColor="#354c70" stopOpacity=".78"/>
        <stop offset=".88" stopColor="#92b4ca" stopOpacity=".33"/>
        <stop offset="1" stopColor="#a3c4dc" stopOpacity="0"/>
      </radialGradient>
      <radialGradient id={id}>
        <stop stopColor="#fffedf"/><stop offset=".19" stopColor="#fff9ae"/>
        <stop offset=".39" stopColor="#eafa61" stopOpacity=".58"/>
        <stop offset=".65" stopColor="#d8ed77" stopOpacity=".24"/>
        <stop offset="1" stopColor="#d9eb6b" stopOpacity="0"/>
      </radialGradient>
    </defs>
    <ellipse className="arch-night" cx="80" cy="67" rx="79" ry="63" fill={`url(#${id}sky)`}/>
    {children}
    {lights.map(([x,y,k],i) => <g key={x} transform={`translate(${x} ${y}) scale(${k})`}>
      <g className="arch-fly" style={{ animationDelay: -i * 1.86 + 's' }}>
        <circle r="20" fill={`url(#${id})`}/>
        <ellipse cy="-4" rx="2.4" ry="3.7" fill="#273332"/>
        <path d="M0-3Q-13-6-7-11Q-3-13 0-3" fill="#daedec"/>
        <path d="M-1-4Q3-16 7-10Q10-6-1-4" fill="#a4c9ce"/>
        <ellipse rx="3" ry="3.6" fill="#fffdec" stroke="#e4f960" strokeWidth="1.7"/>
      </g>
    </g>)}
  </>
}
