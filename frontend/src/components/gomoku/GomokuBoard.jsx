import React, { memo, useEffect, useMemo, useRef, useState } from 'react'
import { useI18n } from '../../i18n'
import { BOARD, CELL, MARGIN, SIZE, STARS, at, cellName, colorOfMove, nearestCell, step } from '../../lib/gomoku'
import { paintBamboo } from '../../lib/gomokuArt'
import { Stone } from './Stone'

const LAST = MARGIN + CELL * (SIZE - 1)

const Lines = memo(function Lines() {
  const lines = Array.from({ length: SIZE }, (_, i) => MARGIN + i * CELL)
  return (
    <g aria-hidden="true">
      {/* Cut into the lacquer: a light lower lip under every dark line. */}
      <path d={lines.map(p => `M${MARGIN} ${p + 1.1}H${LAST}M${p + 1.1} ${MARGIN}V${LAST}`).join('')} stroke="#fff0c4" strokeOpacity=".42" strokeWidth="1" />
      <path d={lines.map(p => `M${MARGIN} ${p}H${LAST}M${p} ${MARGIN}V${LAST}`).join('')} stroke="#3b1f07" strokeOpacity=".82" strokeWidth="1.25" />
      <rect x={MARGIN} y={MARGIN} width={LAST - MARGIN} height={LAST - MARGIN} fill="none" stroke="#3b1f07" strokeWidth="2.4" />
      {STARS.map(([r, c]) => <circle key={`${r}-${c}`} cx={MARGIN + c * CELL} cy={MARGIN + r * CELL} r="4.4" fill="#3b1f07" />)}
      <g className="gk-coords">
        {lines.map((p, i) => (
          <React.Fragment key={i}>
            <text x={p} y={BOARD - 5}>{String.fromCharCode(65 + i)}</text>
            <text x="8.5" y={p + 3.6}>{SIZE - i}</text>
          </React.Fragment>
        ))}
      </g>
    </g>
  )
})

const Placed = memo(function Placed({ index, color, fresh, lifting }) {
  const [x, y] = at(index)
  return (
    <g transform={`translate(${x} ${y})`} className={`gk-piece${fresh ? ' is-fresh' : ''}${lifting ? ' is-lifting' : ''}`} data-cell={index} data-color={color}>
      <ellipse className="gk-piece__shadow" cx="2.4" cy="4.2" rx="20.5" ry="19.5" fill="url(#gk-shadow)" />
      <g className="gk-piece__stone"><Stone color={color} turn={(index * 47) % 180} /></g>
      {fresh && <circle className="gk-piece__ring" r="18" />}
    </g>
  )
})

/**
 * The board. It never plays a move: a tap (or the arrow keys) only picks a
 * crossing through `onSelect`; the page's Confirm button sends it.
 */
export default function GomokuBoard({ moves, selected, onSelect, onConfirm, myColor, active, winCells = [], dim }) {
  const { t } = useI18n()
  const canvasRef = useRef(null)
  const taken = useMemo(() => new Set(moves.map(m => m[0])), [moves])

  useEffect(() => { if (canvasRef.current) paintBamboo(canvasRef.current, 1280) }, [])

  // Stones that just left the board (an undo) are shown lifting off.
  const before = useRef(moves)
  const [lifting, setLifting] = useState([])
  const [freshFrom, setFreshFrom] = useState(moves.length)
  useEffect(() => {
    const old = before.current
    before.current = moves
    setFreshFrom(moves.length > old.length ? old.length : moves.length)
    if (moves.length >= old.length || moves.length === 0) return undefined
    setLifting(old.slice(moves.length).map(([index], i) => ({ index, color: colorOfMove(moves.length + i) })))
    const timer = setTimeout(() => setLifting([]), 420)
    return () => clearTimeout(timer)
  }, [moves])

  const pick = (e) => {
    if (!active) return
    const box = e.currentTarget.getBoundingClientRect()
    const scale = BOARD / box.width
    const index = nearestCell((e.clientX - box.left) * scale, (e.clientY - box.top) * scale, taken)
    if (index !== null) onSelect(index)
  }
  const onKeyDown = (e) => {
    if (!active) return
    if (e.key.startsWith('Arrow')) { e.preventDefault(); onSelect(step(selected, e.key)) }
    else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onConfirm() }
    else if (e.key === 'Escape' && selected !== null) { e.preventDefault(); onSelect(null) }
  }

  const last = moves.length ? moves[moves.length - 1][0] : null
  const free = selected !== null && !taken.has(selected)
  const point = selected !== null ? at(selected) : null
  const wins = winCells.length ? [at(winCells[0]), at(winCells[winCells.length - 1])] : null
  const describe = (index) => {
    const n = moves.findIndex(m => m[0] === index)
    return n < 0 ? t('games.gomoku.online.cellFree', { cell: cellName(index) })
      : t('games.gomoku.online.cellTaken', { cell: cellName(index), color: t(`games.gomoku.${colorOfMove(n)}`) })
  }

  return (
    <div className={`gk-board${active ? ' is-active' : ''}${dim ? ' is-dim' : ''}`}>
      <div className="gk-board__face">
        <canvas ref={canvasRef} className="gk-board__wood" aria-hidden="true" />
        <svg
          className="gk-board__svg" viewBox={`0 0 ${BOARD} ${BOARD}`}
          role="application" tabIndex={active ? 0 : -1} aria-label={t('games.gomoku.online.boardLabel')}
          onClick={pick} onKeyDown={onKeyDown}
        >
          <Lines />
          {moves.map(([index], n) => (
            <Placed key={index} index={index} color={colorOfMove(n)} fresh={n >= freshFrom} />
          ))}
          {lifting.filter(s => !taken.has(s.index)).map(s => <Placed key={`up-${s.index}`} {...s} lifting />)}
          {last !== null && !wins && (
            <circle className="gk-last" cx={at(last)[0]} cy={at(last)[1]} r="5.2" data-last={last} />
          )}
          {wins && (
            <g className="gk-win" aria-hidden="true">
              <line x1={wins[0][0]} y1={wins[0][1]} x2={wins[1][0]} y2={wins[1][1]} />
              {winCells.map((index, i) => (
                <circle key={index} cx={at(index)[0]} cy={at(index)[1]} r="19.4" style={{ animationDelay: `${i * .09}s` }} data-win={index} />
              ))}
            </g>
          )}
          {active && point && (
            <g className="gk-aim" pointerEvents="none" data-selected={selected}>
              <path className="gk-aim__cross" d={`M${MARGIN} ${point[1]}H${LAST}M${point[0]} ${MARGIN}V${LAST}`} />
              <g transform={`translate(${point[0]} ${point[1]})`}>
                {free && <g opacity=".72"><Stone color={myColor} turn={(selected * 47) % 180} /></g>}
                <path className="gk-aim__corners" d="M-22 -13V-22H-13M13 -22H22V-13M22 13V22H13M-13 22H-22V13" />
              </g>
            </g>
          )}
        </svg>
      </div>
      <span className="visually-hidden" aria-live="polite">
        {active && selected !== null ? describe(selected) : last !== null
          ? t('games.gomoku.online.lastStone', { cell: cellName(last), color: t(`games.gomoku.${colorOfMove(moves.length - 1)}`) }) : ''}
      </span>
    </div>
  )
}
