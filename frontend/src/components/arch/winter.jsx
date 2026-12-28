import React from 'react'
import Drift from './Drift'
import './winter.css'

export default function Winter({ menu, id, children }) {
  const flakes = menu ? [[39,.57,1.15],[83,.76,1.07],[123,.25,1.14]]
    : [[33,.52,.83],[84,.71,.79],[123,.32,.9],[72,.41,.5],[131,.81,.46],[25,.16,.43]]
  return <>
    <defs>
      <linearGradient id={id} x2=".65" y2="1">
        <stop stopColor="#fcffff"/><stop offset=".31" stopColor="#f5fcff"/>
        <stop offset=".7" stopColor="#c7e5ee"/><stop offset="1" stopColor="#95bfdc"/>
      </linearGradient>
      <g id={id + 'flake'} strokeWidth={menu ? 3.6 : 2.5} strokeLinecap="round">
        {[0,60,120,180,240,300].map(r =>
          <path key={r} stroke="currentColor" opacity={r % 120 ? .76 : 1}
                transform={`rotate(${r})`} d="M0 0V-14M-4-11L0-7L4-11"/>)}
        <circle r="2" fill="#f5feff"/>
      </g>
    </defs>
    {children}
    <path fill={`url(#${id})`} stroke="#95bdcf" strokeWidth="1.3"
      d="M30 59Q42 31 57 24Q61 19 68 18Q74 12 82 13Q96 15 105 25Q119 31 130 59Q125 54 122 52Q114 53 113 46Q109 37 104 38Q99 41 95 32Q87 27 81 30Q72 28 66 34Q61 39 56 38Q52 39 50 45Q48 50 42 49Q38 50 30 59Z"/>
    <path fill="#96c6d9" d="M42 49Q49 47 50 42Q53 36 58 36Q63 36 66 31Q76 25 83 27Q92 25 98 33Q102 38 107 36L111 41Q104 36 102 40Q98 40 95 34Q87 29 81 31Q72 29 66 35Q61 41 56 39Q51 40 50 46Q48 51 42 49"/>
    <g className="arch-flakes">
      {flakes.map(([x,phase,size]) => <Drift key={x} {...{x, phase, size}}>
        <use href={'#' + id + 'flake'}/>
      </Drift>)}
    </g>
  </>
}
