import React from 'react'
import Sleigh from './Sleigh'
import './christmas.css'

/**
 * Christmas, 21–27 December (see ../config.js).
 * Top bar: a thin string of lights and Santa's sleigh. Sidebar: a little snow
 * at the bottom. Sign-in page: a small tree. Original drawings; their colours
 * are their own, everything around them keeps the site's tokens.
 */

export function topbar() {
  return (
    <>
      <div className="xm-lights">
        <span className="xm-lights__set xm-lights__set--a" />
        <span className="xm-lights__set xm-lights__set--b" />
      </div>
      <Sleigh />
    </>
  )
}

export function sidebar() {
  return (
    <svg className="xm-snow" viewBox="0 0 240 30" preserveAspectRatio="none" focusable="false">
      <defs>
        <linearGradient id="xm-snow-fill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#ffffff" />
          <stop offset="1" stopColor="#dbe7f2" />
        </linearGradient>
      </defs>
      {/* a far bank piled into the right corner, a near one along the floor */}
      <path
        className="xm-snow__back"
        d="M96 30 C120 22 142 20 164 15 C186 10 206 3 240 2 V30 Z"
      />
      <path
        className="xm-snow__front"
        d="M0 19 C10 14 24 15 36 20 C52 26 76 27 100 25 C128 23 150 24 172 21 C196 17 214 11 240 12 V30 H0 Z"
        fill="url(#xm-snow-fill)"
      />
      <path
        className="xm-snow__rim"
        d="M0 19 C10 14 24 15 36 20 C52 26 76 27 100 25 C128 23 150 24 172 21 C196 17 214 11 240 12"
      />
      <path className="xm-snow__rim" d="M150 19 C170 13 204 4 240 2" opacity=".6" />
      <g className="xm-snow__flake">
        <circle cx="188" cy="5" r="1.1" /><circle cx="214" cy="-3" r=".9" /><circle cx="160" cy="9" r=".8" />
        <circle cx="16" cy="9" r=".9" /><circle cx="230" cy="-9" r="1" />
      </g>
    </svg>
  )
}

export function login() {
  return (
    <div className="xm-tree">
      <svg viewBox="0 0 150 190" focusable="false">
        <defs>
          <linearGradient id="xm-pine" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#4f9668" />
            <stop offset="1" stopColor="#245a3d" />
          </linearGradient>
          <linearGradient id="xm-pine-dark" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#2d6a48" />
            <stop offset="1" stopColor="#1c4a32" />
          </linearGradient>
          <radialGradient id="xm-star-glow" cx=".5" cy=".5" r=".5">
            <stop offset="0" stopColor="#ffe9a3" stopOpacity=".9" />
            <stop offset="1" stopColor="#ffe9a3" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="xm-tree-gold" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#f9df8c" />
            <stop offset="1" stopColor="#c8962a" />
          </linearGradient>
          <linearGradient id="xm-ground" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#ffffff" />
            <stop offset="1" stopColor="#dde8f1" />
          </linearGradient>
        </defs>

        {/* snow it stands in */}
        <path d="M4 178 C26 164 54 162 78 166 C104 160 130 164 146 176 C146 184 140 188 128 188 H22 C10 188 4 184 4 178 Z" fill="url(#xm-ground)" />
        <path d="M4 178 C26 164 54 162 78 166 C104 160 130 164 146 176" stroke="#c3d3e1" strokeWidth="1" fill="none" opacity=".8" />

        {/* trunk */}
        <path d="M68 150 H82 L84 172 H66 Z" fill="#7a5230" />
        <path d="M68 150 H82 L82.6 156 C77 158 72 158 67.4 156 Z" fill="#5c3c22" />

        {/* three tiers, bottom first */}
        <path d="M75 86 C92 110 110 132 126 150 C112 156 96 152 88 156 C80 152 70 152 62 156 C54 152 38 156 24 150 C40 132 58 110 75 86 Z" fill="url(#xm-pine-dark)" />
        <path d="M75 52 C89 74 102 94 114 110 C104 116 94 112 87 116 C80 112 70 112 63 116 C56 112 46 116 36 110 C48 94 61 74 75 52 Z" fill="url(#xm-pine)" />
        <path d="M75 22 C85 40 94 56 102 70 C94 75 88 72 82 75 C78 72 72 72 68 75 C62 72 56 75 48 70 C56 56 65 40 75 22 Z" fill="url(#xm-pine)" />
        {/* light on the left edge of each tier */}
        <path d="M75 22 C65 40 56 56 48 70 M75 52 C61 74 48 94 36 110 M75 86 C58 110 40 132 24 150" stroke="#8fcaa1" strokeWidth="1.2" strokeLinecap="round" fill="none" opacity=".45" />

        {/* snow on the boughs */}
        <g fill="#ffffff">
          <path d="M75 22 C79 29 82.6 35.6 86 41.6 C82 44.6 79 40.6 75.6 43 C72 40.6 68.6 44.6 64 41.6 C67.4 35.6 71 29 75 22 Z" />
          <path d="M100 66.6 C101 68 101.6 69 102 70 C97 73.6 92 71.6 88 73.6 C91 69.6 96 69.6 100 66.6 Z" />
          <path d="M40 104.6 C38.6 106.6 37.4 108.4 36 110 C42 113.6 48 111.6 53 113.6 C50 108.6 44 108.6 40 104.6 Z" />
          <path d="M119 142.4 C121.4 145 123.8 147.6 126 150 C118 153.6 110 151.6 104 153.6 C108 147.6 114 146.6 119 142.4 Z" />
        </g>

        {/* garlands */}
        <g fill="none" stroke="url(#xm-tree-gold)" strokeWidth="1.4" strokeLinecap="round" strokeDasharray=".1 3.6">
          <path d="M59 58 C68 64 82 64 93 55" />
          <path d="M47 96 C62 105 88 105 106 93" />
          <path d="M36 134 C56 146 96 146 117 131" />
        </g>

        {/* baubles */}
        <g className="xm-tree__baubles">
          <circle cx="66" cy="66" r="3.4" fill="#d8382c" />
          <circle cx="87" cy="62" r="3" fill="url(#xm-tree-gold)" />
          <circle cx="56" cy="102" r="3.8" fill="url(#xm-tree-gold)" />
          <circle cx="78" cy="106" r="3.4" fill="#d8382c" />
          <circle cx="98" cy="100" r="3.2" fill="#5fa8d8" />
          <circle cx="46" cy="140" r="3.8" fill="#d8382c" />
          <circle cx="70" cy="146" r="3.4" fill="#5fa8d8" />
          <circle cx="94" cy="144" r="3.8" fill="url(#xm-tree-gold)" />
          <circle cx="112" cy="138" r="3.2" fill="#d8382c" />
          <g fill="#ffffff" opacity=".7">
            <circle cx="65" cy="65" r=".9" /><circle cx="55" cy="100.8" r="1" />
            <circle cx="77" cy="105" r=".9" /><circle cx="45" cy="138.8" r="1" />
            <circle cx="93" cy="142.8" r="1" /><circle cx="97" cy="99" r=".9" />
          </g>
        </g>

        {/* star */}
        <circle className="xm-tree__glow" cx="75" cy="18" r="17" fill="url(#xm-star-glow)" />
        <path
          className="xm-tree__star"
          d="M75 4 L78.6 13.2 L88.4 13.8 L80.8 20 L83.2 29.6 L75 24.2 L66.8 29.6 L69.2 20 L61.6 13.8 L71.4 13.2 Z"
          fill="url(#xm-tree-gold)" stroke="#b78a2b" strokeWidth=".7" strokeLinejoin="round"
        />

        {/* presents */}
        <rect x="26" y="158" width="24" height="20" rx="2" fill="#b3261e" />
        <path d="M38 158 V178 M26 166 H50" stroke="url(#xm-tree-gold)" strokeWidth="2.4" />
        <path d="M38 158 C32 150 26 154 38 158 C50 154 44 150 38 158 Z" fill="url(#xm-tree-gold)" />
        <rect x="98" y="162" width="20" height="16" rx="2" fill="#2f6f9c" />
        <path d="M108 162 V178" stroke="#f3efe6" strokeWidth="2.2" />
        <path d="M108 162 C103 155 98 159 108 162 C118 159 113 155 108 162 Z" fill="#f3efe6" />
        <path d="M22 180 C30 175 46 175 54 180 M94 180 C102 176 114 176 122 180" stroke="#ffffff" strokeWidth="3" strokeLinecap="round" fill="none" />
      </svg>
    </div>
  )
}
