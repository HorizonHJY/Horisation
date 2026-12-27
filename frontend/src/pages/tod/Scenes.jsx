import React, { useEffect, useRef, useState } from 'react'
import Sprout from './Sprout'

const positions = { ice: 12, normal: 37, random: 62, adult: 87 }

export function Weather({ level }) {
  return (
    <span className={'tod-view tod-' + level} aria-hidden="true">
      <Sprout hot={level === 'adult'} />
      <i className="tod-weather" />
    </span>
  )
}

export function Trail({ level, target, entering, paused }) {
  const walker = useRef(null)
  useEffect(() => {
    const el = walker.current
    const moving = e => {
      if (e.target === el) el.classList.toggle('walking', e.type === 'transitionrun')
    }
    const events = ['transitionrun', 'transitionend', 'transitioncancel']
    events.forEach(type => el.addEventListener(type, moving))
    return () => events.forEach(type => el.removeEventListener(type, moving))
  }, [])
  const [roam, setRoam] = useState(false)
  // Let the map tell its own story while nobody is pointing at a destination.
  useEffect(() => {
    if (level || target || paused) return
    const id = setInterval(() => {
      if (!document.hidden) setRoam(v => !v)
    }, 5400)
    return () => clearInterval(id)
  }, [level, target, paused])
  const x = positions[target] ?? (roam ? 87 : 12)
  return (
    <div aria-hidden="true" className={'tod-trail ' + (level ? 'tod-stop tod-' + level : 'tod-route')}>
      <div className={'tod-walker' + (target ? ' guided' : '') + (entering ? ' quick' : '')}
           style={{ transform: 'translateX(' + (level ? 50 : x) + '%)' }}
           ref={walker}>
        <Sprout hot={level === 'adult'} />
      </div>
    </div>
  )
}

export function Stage({ kind, prompt, flipped, left, reaction, t }) {
  const dare = kind === 'dare'
  return (
    <>
      <span className="tod-card__label">{t('games.truthOrDare.' + kind)}</span>
      <span className="tod-bubble" aria-live="polite">
        <span className="tod-card__front">
          {flipped ? <span className="tod-card__text">{prompt.text}</span> : !dare && <span aria-hidden="true">•••</span>}
        </span>
      </span>
      <span className="tod-set" aria-hidden="true">
        <span className="tod-player">
          <span key={reaction?.id} className={reaction?.name || (dare && left === 0 ? 'tod-cheer' : undefined)}><Sprout mic={!dare} /></span>
        </span>
      </span>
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
