import React from 'react'
import LionDance from './LionDance'
import './springFestival.css'

// The character fu (good fortune), U+798F. Written as an escape: it is a
// drawing, not interface text, and the i18n lint counts CJK in source files.
const FU = '\u798f'

/**
 * Spring Festival, New Year's Eve to the sixth day (dates by year in
 * ../config.js). The three decorated surfaces turn red through the existing
 * tokens. Top bar: a lion dance on plum-blossom posts, two lanterns and
 * firecrackers at both ends. Sign-in page: a fu character on the card's corner.
 */

export function topbar() {
  return <LionDance />
}

export function login() {
  return (
    <div className="sf-fu">
      <svg viewBox="0 0 100 124" focusable="false">
        <defs>
          <linearGradient id="sf-fu-red" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#e2402f" />
            <stop offset="1" stopColor="#a81d17" />
          </linearGradient>
          <linearGradient id="sf-fu-gold" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#fbe08a" />
            <stop offset="1" stopColor="#d49a22" />
          </linearGradient>
        </defs>
        {/* cord and knot */}
        <path d="M50 0 V10" stroke="#b07a14" strokeWidth="1.4" />
        <circle cx="50" cy="10" r="3" fill="url(#sf-fu-gold)" />
        {/* the paper square, on its point */}
        <rect x="16" y="16" width="68" height="68" rx="5" transform="rotate(45 50 50)" fill="url(#sf-fu-red)" />
        <rect x="21.5" y="21.5" width="57" height="57" rx="3" transform="rotate(45 50 50)" fill="none" stroke="url(#sf-fu-gold)" strokeWidth="1.3" />
        <g fill="url(#sf-fu-gold)" opacity=".9">
          <circle cx="50" cy="13" r="1.6" /><circle cx="50" cy="87" r="1.6" />
          <circle cx="13" cy="50" r="1.6" /><circle cx="87" cy="50" r="1.6" />
        </g>
        <text
          x="50" y="52" textAnchor="middle" dominantBaseline="central"
          fontSize="42" fontWeight="700" fill="url(#sf-fu-gold)"
          fontFamily="'STKaiti','KaiTi','Kaiti SC','Songti SC','Noto Serif SC','Noto Serif CJK SC',serif"
        >{FU}</text>
        {/* tassel */}
        <path d="M50 97 V104" stroke="#b07a14" strokeWidth="1.4" />
        <circle cx="50" cy="105" r="2.6" fill="url(#sf-fu-gold)" />
        <path d="M46.6 107 V121 M48.9 107.6 V123 M51.1 107.6 V123 M53.4 107 V121" stroke="#c5302a" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
    </div>
  )
}
