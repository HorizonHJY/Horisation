import React, { useEffect, useReducer, useRef, useState } from 'react'
import { RotateCcw } from 'lucide-react'
import { useI18n } from '../../i18n'
import { HEARTS, catsOn, changes, isLost, isSolved, keep, play, resume, solutions, start, wait } from '../../lib/catPuzzle'
import Clock from '../gomoku/Clock'
import SoundButton from '../SoundButton'
import CatBoard, { CatHead, Cross, Picture } from './CatBoard'

/* The three rules, drawn: one cat to a colour, nothing else in its row and
   column, nothing next to it. */
const marks = picture => [...picture].map(c => ({ C: 'cat', x: 'cross' }[c] || ''))
const RULES = [
  ['colour', 'AABAABABB', 'C.......C'],
  ['line', 'IIIIIIIII', 'x..x..Cxx'],
  ['touch', 'GGGGGGGGG', 'xxxxCxxxx'],
].map(([rule, regions, picture]) => ({ rule, puzzle: { n: 3, regions }, marks: marks(picture) }))

const Heart = ({ full }) => (
  <svg className={`cp-heart${full ? '' : ' is-gone'}`} viewBox="0 0 32 30" aria-hidden="true">
    <path d="M16.2 26.800C9.5 22 3.4 17.1 3.1 10.8 2.9 6.3 6 3.3 9.5 3.200c3-.1 5.3 1.6 6.6 4.5 1.4-3 3.9-4.7 6.9-4.4 3.7.3 6.3 3.5 5.9 7.9-.6 6-6.3 10.9-12.7 15.600z" />
  </svg>
)

const Hand = () => (
  <svg viewBox="0 0 40 46">
    <path d="M14.3 24.600V8.100c0-2.4 1.5-3.8 3.2-3.800s3.1 1.4 3.1 3.700v11.300c.7-1.5 5-1.6 5.7.8.9-1.3 4.7-1.1 5.3 1.3 1.4-.8 4.6-.3 4.6 3.200v6.100c0 7.1-4.3 11.3-10.6 11.3-5.9 0-8.7-2.2-11.3-6.600l-6.5-9.900c-1.9-3 1.4-5.7 4-3.300z" />
    <path className="cp-demo__line" d="M20.6 19.600v5.600M26.3 20.600v4.800M31.5 22.200v3.6" />
  </svg>
)

/** A hand that shows the two gestures on the real board, until the first touch. */
function Demo({ n, answer }) {
  const reach = c => Math.max(c, n - 1 - c)                     // the row with the longest way to draw over
  const row = answer.reduce((best, c, r) => reach(c) > reach(answer[best]) ? r : best, 0)
  const col = answer[row], dir = col < n / 2 ? 1 : -1, far = reach(col)
  const place = (c, more) => ({ left: `${c / n * 100}%`, top: `${row / n * 100}%`, ...more })
  return (
    <div className="cp-demo" aria-hidden="true" style={{ '--to': dir * far }}>
      <span className="cp-cell cp-demo__cat" style={place(col)}><CatHead /></span>
      {Array.from({ length: far }, (_, i) => (
        <span key={i} className="cp-cell cp-demo__cross" style={place(col + dir * (i + 1), { '--i': i + 1 })}><Cross cell={i} /></span>
      ))}
      <span className="cp-cell cp-demo__hand" style={place(col)}><Hand /></span>
    </div>
  )
}

/** One puzzle from the first mark to the last cat. Give it a `key`: another
 *  puzzle is another game. `onSolved(cats)` gets the column of the cat in each
 *  row. `next` takes the place of Restart once it is solved. `sound` is the page's player.
 *  With `kept`, a storage key, trying out answers does not pay: after a wrong cat Restart
 *  turns the board and soon makes you wait, and leaving the page brings back the same game. */
export default function Puzzle({ puzzle, head, onSolved, next, demo, sound, kept }) {
  const { t } = useI18n()
  const [game, send] = useReducer(play, puzzle, () => kept ? resume(puzzle, kept) : start(puzzle))
  const act = move => send({ ...move, time: Date.now() })
  useEffect(() => { if (kept) keep(game, kept) }, [game, kept])
  const [touched, setTouched] = useState(() => game.marks.some(Boolean))
  const solved = isSolved(game), lost = isLost(game), count = catsOn(game)
  const done = useRef(); done.current = onSolved
  useEffect(() => { if (solved) done.current(solutions(puzzle, 1)[0]) }, [solved]) // eslint-disable-line react-hooks/exhaustive-deps
  const heard = useRef(game)
  useEffect(() => {
    changes(heard.current, game).forEach((cue, i) => sound.play(cue, i * .03))
    heard.current = game
  }, [game, sound])
  const unlock = () => sound.unlock()                           // a finger counts when it lifts, a mouse when it presses

  return (
    <div className="cp-play" data-state={solved ? 'solved' : lost ? 'lost' : 'playing'}
         onPointerDownCapture={unlock} onPointerUpCapture={unlock} onKeyDownCapture={unlock}>
      <div className="cp-top">
        <div className="cp-head">
          {head}
          <span className="cp-hearts" role="img" aria-label={t('games.catPuzzle.hearts', { n: game.hearts })}>
            {Array.from({ length: HEARTS }, (_, i) => <Heart key={i} full={i < game.hearts} />)}
          </span>
        </div>
        <div className="cp-progress">
          <CatHead mood={solved ? 'stars' : lost ? 'cry' : 'smile'} />
          <div className="cp-progress__bar"><span style={{ transform: `scaleX(${count / game.n})` }} /></div>
          <strong className="tnum" aria-live="polite">{count}/{game.n}</strong>
        </div>
        <div className="cp-rules">
          {RULES.map(r => <Picture key={r.rule} puzzle={r.puzzle} marks={r.marks} label={t(`games.catPuzzle.rule.${r.rule}`)} />)}
        </div>
      </div>
      <div className="cp-stage" onPointerDownCapture={() => setTouched(true)}>
        <CatBoard game={game} act={act}>
          {demo && !touched && <Demo {...game} />}
        </CatBoard>
      </div>
      <div className="cp-foot">
        {solved && next ? next : (
          <Clock ms={kept ? wait(game) : 0} at={game.missed} running={game.missed > 0} down now={Date.now}>{left => (
            <button type="button" className={`btn ${lost ? 'btn-primary' : 'btn-outline-secondary'}`} disabled={left > 0} onClick={() => act({ type: 'restart', turn: !!kept })}>
              <RotateCcw size={18} aria-hidden="true" />{t('games.catPuzzle.restart')}{left > 0 && <span className="tnum">{Math.ceil(left / 1000)}</span>}
            </button>
          )}</Clock>
        )}
        <SoundButton sound={sound} cue="cat" className="btn btn-outline-secondary" />
      </div>
    </div>
  )
}
