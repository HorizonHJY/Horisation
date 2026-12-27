import React from 'react'

function Breeze() {
  return (
    <svg className="tod-weather tod-breeze" viewBox="0 0 660 166" preserveAspectRatio="none">
      <g className="tod-wind" stroke="currentColor" strokeWidth="2" fill="none">
        <path d="M-5 101C45 93 83 102 93 71C102 44 61 45 67 71C76 112 186 96 178 63C172 37 145 58 161 81Q192 133 271 97" />
        <path d="M453 112Q526 132 562 95C586 69 548 58 545 82Q540 114 655 82" />
      </g>
      {[34, 120, 221, 419, 526, 610].map((x, i) => (
        <g transform={`translate(${x} 0)`} key={x} className="tod-drift" style={{ animationDelay: -i + 's' }}>
          <g transform={`translate(0 ${i % 2 ? 36 : 130}) rotate(${i % 2 ? -30 : 15})`}>
            <g className="tod-leaf" style={{ animationDelay: -i * .6 + 's' }}>
              <path d="M-16 4Q-10 -10 16 -6Q10 9 -16 4" />
              <path d="M-16 4Q-10 -10 16 -6Q6 -3 -16 4" fill="currentColor" />
            </g>
          </g>
        </g>
      ))}
    </svg>
  )
}

function Summer() {
  return (
    <svg className="tod-weather tod-summer" viewBox="0 0 660 166" preserveAspectRatio="none">
      <g transform="translate(35 10)">
        <g className="tod-rays">
          {Array.from({ length: 12 }, (_, i) => (
            <g key={i} transform={`rotate(${i * 30})`}>
              <path d="M-19 -73Q-13 -97 16 -114Q8 -92 24 -76Q7 -66 -19 -73" />
              <path d="M-16 -75Q-12 -96 16 -114Q-1 -91 3 -73Z" fill="currentColor" />
            </g>
          ))}
        </g>
      </g>
      <path className="tod-glints" d="M163 49q1 10 8 11q-7 1 -8 11q-1 -10 -8 -11q7 -1 8 -11M192 27l4 7 -4 7 -4 -7Z" />
    </svg>
  )
}

function Volcano() {
  return (
    <span className="tod-weather tod-volcano">
      <span className="tod-fire" />
      {[0,1,2,3,4,5].map(i => (
        <i key={i} style={{ animationDelay: -i * .32 + 's', '--dx': (i % 2 ? 1 : -1) * (12 + i * 4) + 'px' }} />
      ))}
    </span>
  )
}

export function Weather({ level }) {
  const mix = level === 'random'
  return (
    <span aria-hidden="true" className="tod-weather">
      {(mix || level === 'ice') && <Breeze />}
      {(mix || level === 'normal') && <Summer />}
      {(mix || level === 'adult') && <Volcano />}
    </span>
  )
}

function Heart() {
  return (
    <svg viewBox="-48 -45 96 90" className="tod-heart">
      <path d="M-1-14C-11-32-34-35-41-17C-50 3-25 22-4 39Q-2 41 1 38C14 25 44 6 43-17C42-38 19-43 4-23Q1-19-1-14Z" />
      <path fill="none" d="M-43-10Q-46-30-23-32M12-31Q24-41 35-34M-5 40L-18 29" />
    </svg>
  )
}

function CardArt({ dare }) {
  if (dare) return (
    <span className="tod-storm" aria-hidden="true">
      <i className="tod-rain" />
      <i className="tod-bolt"><i /></i>
      <i className="tod-bolt tod-bolt-alt"><i /></i>
      <i className="tod-flash" />
    </span>
  )
  return (
    <span className="tod-hearts" aria-hidden="true">
      <span className="tod-pulse"><Heart /></span>
      {[12, 27, 43, 61, 76, 87].map((left, i) => (
        <i className="tod-drop" key={left} style={{ left: left + '%', animationDelay: i * .048 + 's' }}>
          <Heart />
        </i>
      ))}
    </span>
  )
}

export function Stage({ kind, prompt, flipped, left, reaction, t }) {
  const dare = kind === 'dare'
  return (
    <>
      {!flipped && <CardArt dare={dare} />}
      <span className="tod-card__label">{t('games.truthOrDare.' + kind)}</span>
      <span className="tod-card__front" aria-live="polite">
        {flipped && <span className="tod-card__text">{prompt.text}</span>}
      </span>
      {reaction && <i aria-hidden="true" key={reaction.id} className={reaction.name} />}
      {dare && left !== null && (
        <span className={'tod-timer' + (left === 0 ? ' is-done' : '')}>
          <i aria-hidden="true" style={{ transform: 'scaleX(' + left / prompt.timer + ')' }} />
          <strong role={left === 0 ? 'status' : 'timer'}>
            {left === 0 ? t('games.truthOrDare.timeUp') : t('games.truthOrDare.seconds', { n: left })}
          </strong>
        </span>
      )}
    </>
  )
}
