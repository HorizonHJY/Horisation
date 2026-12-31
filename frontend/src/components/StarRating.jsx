import React, { useId, useRef, useState } from 'react'
import { useI18n } from '../i18n'
import { STARS, starAt } from '../lib/rating'
import './StarRating.css'

// One rounded five-point star in a 24 × 24 cell, so half a cell is half a star.
const STAR = 'M12 2.6c.5 0 .9.3 1.1.7l2.4 4.9 5.4.8c1 .1 1.4 1.4.7 2.1l-3.9 3.8.9 5.4c.2 1-.9 1.8-1.8 1.3L12 19.1l-4.8 2.5c-.9.5-2-.3-1.8-1.3l.9-5.4-3.9-3.8c-.7-.7-.3-2 .7-2.1l5.4-.8 2.4-4.9c.2-.4.6-.7 1.1-.7Z'
const CELLS = Array.from({ length: STARS }, (_, n) => n * 24)

function StarRow({ value }) {
  const id = useId().replace(/:/g, '')
  const row = CELLS.map(x => <path key={x} d={STAR} transform={`translate(${x} 0)`} />)
  return <svg className="stars__svg" viewBox={`0 0 ${STARS * 24} 24`} aria-hidden="true" focusable="false">
    <defs>
      <linearGradient id={`${id}g`} x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" className="stars__hi" /><stop offset="1" className="stars__lo" />
      </linearGradient>
      <clipPath id={`${id}c`}><rect width={(value || 0) * 24} height="24" /></clipPath>
    </defs>
    <g className="stars__empty">{row}</g>
    <g className="stars__full" fill={`url(#${id}g)`} clipPath={`url(#${id}c)`}>{row}</g>
  </svg>
}

/** Read-only stars with the number beside them. `value` may be any fraction;
 *  it reads as one decimal. `label` names what was rated for a screen reader. */
export default function StarRating({ value, label, className = '' }) {
  const { t, fmt } = useI18n()
  const n = fmt.decimal(value)
  return <span className={`stars ${className}`}>
    {/* Real text, not an aria-label: a live region only announces text. */}
    <span className="visually-hidden">{t('rating.aria', { label, n })}</span>
    <StarRow value={value} />
    <span className="stars__n" aria-hidden="true">{n}</span>
  </span>
}

/**
 * Half-star picker. A native range input carries the keyboard and screen
 * reader behaviour (arrows, Home / End); a click or tap anywhere on the stars
 * picks that half. Empty is null, not 0: the clear button or Delete goes back
 * to it, and clicking a lone half star again gives 0. `required` has no button.
 */
export function StarInput({ id, label, hint, value, required = false, onChange }) {
  const { t, fmt } = useI18n()
  const [hover, setHover] = useState(null)
  const inputRef = useRef(null)
  const at = e => {
    const box = e.currentTarget.getBoundingClientRect()
    return starAt(e.clientX - box.left, box.width)
  }
  const pick = e => {
    if (e.target === inputRef.current) return
    const next = at(e)
    onChange(next === 0.5 && value === 0.5 ? 0 : next)
    setHover(null)
    inputRef.current.focus({ preventScroll: true })
  }
  const onKeyDown = e => {
    if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); onChange(null) }
    // The input already sits at 0 while empty, so going down fires no change.
    else if (value == null && ['Home', 'ArrowLeft', 'ArrowDown'].includes(e.key)) { e.preventDefault(); onChange(0) }
  }
  const clear = () => { onChange(null); inputRef.current.focus({ preventScroll: true }) }
  const text = value == null ? t('rating.none') : t('rating.value', { n: fmt.decimal(value) })
  return <div className="star-input">
    <div className="star-input__label">
      <label htmlFor={id}>{label}</label>
      {hint && <small id={`${id}-hint`}>{hint}</small>}
    </div>
    <div className="star-input__row">
      <div className="star-input__stars" onClick={pick}
        onPointerMove={e => { if (e.pointerType === 'mouse') setHover(at(e)) }} onPointerLeave={() => setHover(null)}>
        <input ref={inputRef} id={id} type="range" min="0" max={STARS} step="0.5" value={value ?? 0}
          aria-valuetext={text} aria-describedby={hint ? `${id}-hint` : undefined}
          onChange={e => onChange(Number(e.target.value))}
          onKeyDown={onKeyDown} />
        <StarRow value={hover ?? value} />
      </div>
      <span className={`star-input__n${value == null ? ' is-empty' : ''}`} aria-hidden="true">
        {value == null ? t('rating.none') : fmt.decimal(value)}
      </span>
      {!required && value != null && <button type="button" className="star-input__clear" onClick={clear}
        aria-label={t('rating.clearAria', { label })}>{t('rating.clear')}</button>}
    </div>
  </div>
}
