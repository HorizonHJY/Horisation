import React, { useEffect, useRef } from 'react'
import { useTheme } from '../../App'
import { useI18n } from '../../i18n'
import { paintBoard } from '../../lib/catArt'
import { between, isLost, isSolved, xy } from '../../lib/catPuzzle'
import { stickerSrc } from '../../lib/stickers'

const DOUBLE_TAP_MS = 320, SWIPE_FROM = .35      // of a cell: less than this is an unsteady tap

export const CatHead = ({ mood = 'smile', className = '' }) => (
  <img className={`cp-cat ${className}`.trim()} src={stickerSrc(mood)} alt="" draggable="false" />
)

/** Two strokes of a brush, a little different from cell to cell. */
export const Cross = ({ cell = 0, miss }) => (
  <svg className={`cp-cross${miss ? ' is-miss' : ''}`} viewBox="0 0 40 40" aria-hidden="true" style={{ rotate: `${cell * 37 % 17 - 8}deg` }}>
    <path d="M9.6 8.2c1.9-1.2 3.6 1 5 2.6 5 5.8 10.4 11.2 16.6 16.3 1.9 1.6.6 4.6-1.7 3.500C21.8 26.8 14.8 19.8 9.3 11.500c-.8-1.2-.8-2.6.3-3.300z" />
    <path d="M30.5 8.800c1.5.9 1.1 2.5.1 3.7-5 6-10.3 11.7-16.6 17.7-1.5 1.4-4.4.5-3.3-1.700C15.2 21 21.4 14.6 28 9.200c.8-.7 1.7-.9 2.5-.4z" />
  </svg>
)

function Mark({ mark, cell, mood }) {
  if (mark === 'cat') return <CatHead mood={mood} />
  return mark && <Cross cell={cell} miss={mark === 'miss'} />
}

/** The painted paper under the marks. */
function Paper({ puzzle: { n, regions }, size }) {
  const { isDark } = useTheme(), canvas = useRef(null)
  useEffect(() => { paintBoard(canvas.current, { n, regions }, size, isDark) }, [n, regions, size, isDark])
  return <canvas ref={canvas} className="cp-paper" aria-hidden="true" />
}

/** A board nobody plays: a rule as a picture. */
export function Picture({ puzzle, marks, label }) {
  return (
    <div className="cp-board cp-board--picture" role="img" aria-label={label} style={{ '--n': puzzle.n }}>
      <Paper puzzle={puzzle} size={200} />
      {marks.map((mark, i) => <span key={i} className="cp-cell"><Mark mark={mark} cell={i} /></span>)}
    </div>
  )
}

/** One tap is a cross (again: none), two quick taps are a cat, a finger drawn
 *  over cells crosses them all, or from a cross on, clears them. Keys: arrows, Space, Enter. */
export default function CatBoard({ game, act, children }) {
  const { t } = useI18n()
  const { n, marks } = game
  const grid = useRef(null), stroke = useRef(null), tap = useRef({})
  const solved = isSolved(game)

  const at = (e) => {
    const box = grid.current.getBoundingClientRect(), along = (v, from, size) => Math.min(n - .01, Math.max(0, (v - from) / size * n))
    const x = along(e.clientX, box.left, box.width), y = along(e.clientY, box.top, box.height)
    return { x, y, cell: Math.floor(y) * n + Math.floor(x) }
  }
  const down = (e) => {
    if (!e.isPrimary || e.button) return
    e.currentTarget.setPointerCapture(e.pointerId)
    const from = at(e)
    stroke.current = { ...from, clear: marks[from.cell] === 'cross' }
  }
  const move = (e) => {
    const from = stroke.current
    if (!from || !e.isPrimary) return
    const now = at(e)
    if (!from.swiping && Math.hypot(now.x - from.x, now.y - from.y) < SWIPE_FROM) return
    act({ type: 'wipe', cells: [from.cell, ...between(n, from.cell, now.cell)], clear: from.clear })
    stroke.current = { ...from, ...now, swiping: true }
  }
  const up = (e) => {
    const from = stroke.current
    if (!from || !e.isPrimary) return
    stroke.current = null
    if (from.swiping) return
    const twice = tap.current.cell === from.cell && e.timeStamp - tap.current.time < DOUBLE_TAP_MS
    act({ type: twice ? 'cat' : 'toggle', cell: from.cell })
    tap.current = twice ? {} : { cell: from.cell, time: e.timeStamp }
  }
  const key = (e) => {
    const cells = [...grid.current.querySelectorAll('button')], cell = cells.indexOf(e.target), [r, c] = xy(n, cell)
    const type = { ' ': 'toggle', Enter: 'cat' }[e.key]
    const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key]
    if (!type && !step) return
    e.preventDefault()
    if (type) { if (!e.repeat) act({ type, cell }); return }
    const row = r + step[0], col = c + step[1]
    if (Math.min(row, col) >= 0 && Math.max(row, col) < n) cells[row * n + col].focus()
  }

  return (
    <div className={`cp-board${solved ? ' is-solved' : ''}${isLost(game) ? ' is-lost' : ''}`} style={{ '--n': n }}
         ref={grid} role="group" aria-label={t('games.catPuzzle.board')}
         onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={() => { stroke.current = null }} onKeyDown={key}>
      <Paper puzzle={game} size={880} />
      {marks.map((mark, i) => {
        const [r, c] = xy(n, i)
        return (
          <button key={i} type="button" tabIndex={i ? -1 : 0} className="cp-cell" data-mark={mark} style={{ '--i': r }}
                  aria-label={t(`games.catPuzzle.cell.${mark || 'empty'}`, { row: r + 1, col: c + 1, colour: game.regions[i] })}>
            <Mark mark={mark} cell={i} mood={solved ? 'laugh' : 'smile'} />
          </button>
        )
      })}
      {children}
    </div>
  )
}
