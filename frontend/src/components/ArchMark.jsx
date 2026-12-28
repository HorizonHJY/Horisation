import React from 'react'

/**
 * The site's arch. `small` is the cut for about 30 px and under (the phone's
 * bottom bar): heavier legs, a clear gap between them and the hill, no ground
 * shadow.
 */
export default function ArchMark({ small = false, className, style }) {
  return (
    <svg viewBox={small ? '6 8 148 118' : '0 0 160 130'} fill="none" xmlns="http://www.w3.org/2000/svg" className={className} style={style} aria-hidden="true">
      {small ? (
        <>
          <path d="M10 122 C10 122 10 30 80 12 C150 30 150 122 150 122 L126 122 C126 122 126 52 80 35 C34 52 34 122 34 122 Z" fill="currentColor"/>
          <path d="M53 122 C53 92 107 92 107 122 Z" fill="currentColor"/>
        </>
      ) : (
        <>
          <path d="M14 118 C14 118 14 34 80 16 C146 34 146 118 146 118 L128 118 C128 118 128 50 80 34 C32 50 32 118 32 118 Z" fill="currentColor"/>
          <path d="M48 118 C48 92 112 92 112 118 Z" fill="currentColor"/>
          <ellipse cx="80" cy="120" rx="66" ry="6" fill="currentColor" opacity="0.15"/>
        </>
      )}
    </svg>
  )
}
