import React, { createContext, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useScrollLock } from './Modal'
import './LoadingOverlay.css'
import { useI18n } from '../i18n'

const LoadingContext = createContext(null)

// Three dots breathing in turn: symmetric, so the card reads as centred at
// any instant. Reduced motion swaps it for the static dots below.
function PulseDots() {
  return (
    <span className="loading-overlay__pulse">
      <span /><span /><span />
    </span>
  )
}

// The box the user can actually see. A fixed `inset: 0` element covers the
// layout viewport, which on iOS keeps the on-screen keyboard and the browser
// chrome inside it and shifts while pinch-zoomed, so a card centred there is
// not centred on screen. visualViewport is the visible box; its offset is
// measured from the layout viewport, which is what `fixed` positions against.
function useVisibleViewport() {
  const [box, setBox] = useState(null)
  useLayoutEffect(() => {
    const vv = window.visualViewport
    if (!vv) return undefined
    const apply = () => setBox({ top: vv.offsetTop, left: vv.offsetLeft, width: vv.width, height: vv.height })
    apply()
    vv.addEventListener('resize', apply)
    vv.addEventListener('scroll', apply)
    return () => {
      vv.removeEventListener('resize', apply)
      vv.removeEventListener('scroll', apply)
    }
  }, [])
  return box
}

export default function LoadingOverlay({ visible = true, label, animation = <PulseDots /> }) {
  const { t } = useI18n()
  useScrollLock(visible)
  const card = useRef(null)
  const box = useVisibleViewport()
  const [reducedMotion, setReducedMotion] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches)

  useEffect(() => {
    const media = window.matchMedia('(prefers-reduced-motion: reduce)')
    const update = () => setReducedMotion(media.matches)
    media.addEventListener('change', update)
    return () => media.removeEventListener('change', update)
  }, [])

  useLayoutEffect(() => {
    const previous = document.body.getAttribute('aria-busy')
    document.body.setAttribute('aria-busy', 'true')
    return () => {
      if (previous === null) document.body.removeAttribute('aria-busy')
      else document.body.setAttribute('aria-busy', previous)
    }
  }, [])

  useLayoutEffect(() => {
    if (visible) card.current?.focus({ preventScroll: true })
  }, [visible])

  if (!visible) return null
  return createPortal(
    <div className="loading-overlay" style={box || undefined}>
      <div ref={card} tabIndex={-1} className="loading-overlay__card" role="status" aria-live="polite" aria-atomic="true">
        <div className="loading-overlay__animation" aria-hidden="true">
          {reducedMotion ? <span className="loading-overlay__dots">•••</span> : animation}
        </div>
        <span className={label ? 'loading-overlay__label' : 'visually-hidden'}>{label || t('common.loading')}</span>
      </div>
    </div>,
    document.body,
  )
}

export function LoadingProvider({ children, delayMs = 150, minMs = 500, animation }) {
  const shell = useRef(null)
  const pending = useRef(new Map())
  const timing = useRef({ showTimer: null, hideTimer: null, visible: false, until: 0 })
  const previousFocus = useRef(null)
  const [view, setView] = useState({ active: false, visible: false, label: '' })

  const finish = useCallback(() => {
    timing.current.visible = false
    timing.current.until = 0
    if (shell.current) shell.current.inert = false
    setView({ active: false, visible: false, label: '' })
    if (previousFocus.current?.isConnected) previousFocus.current.focus({ preventScroll: true })
    previousFocus.current = null
  }, [])

  const scheduleReveal = useCallback(() => {
    const state = timing.current
    clearTimeout(state.showTimer)
    const due = Math.min(...Array.from(pending.current.values(), item => item.due))
    state.showTimer = setTimeout(() => {
      state.visible = true
      state.until = performance.now() + Math.max(...Array.from(pending.current.values(), item => item.minMs))
      setView(current => ({ ...current, visible: true }))
    }, Math.max(0, due - performance.now()))
  }, [])

  const show = useCallback((label, options = {}) => {
    const token = Symbol('loading')
    const now = performance.now()
    const state = timing.current
    const entry = { label, minMs: options.minMs ?? minMs, due: now + (options.delayMs ?? delayMs) }
    if (!pending.current.size && !state.visible) previousFocus.current = document.activeElement
    pending.current.set(token, entry)
    // Synchronous inert also protects the delay before the mask is painted.
    if (shell.current) shell.current.inert = true
    clearTimeout(state.hideTimer)
    clearTimeout(state.showTimer)
    if (state.visible) state.until = Math.max(state.until, now + entry.minMs)
    else scheduleReveal()
    setView({ active: true, visible: state.visible, label })
    return token
  }, [delayMs, minMs, scheduleReveal])

  const hide = useCallback((token) => {
    const entries = pending.current
    const key = token ?? Array.from(entries.keys()).at(-1)
    if (!entries.delete(key)) return
    if (entries.size) {
      if (!timing.current.visible) scheduleReveal()
      setView(current => ({ ...current, label: Array.from(entries.values()).at(-1).label }))
      return
    }
    const state = timing.current
    clearTimeout(state.showTimer)
    const remaining = state.visible ? state.until - performance.now() : 0
    if (remaining > 0) state.hideTimer = setTimeout(finish, remaining)
    else finish()
  }, [finish, scheduleReveal])

  const withLoading = useCallback(async (promise, options = {}) => {
    const token = show(options.label, options)
    try { return await promise }
    finally { hide(token) }
  }, [show, hide])

  useEffect(() => () => {
    clearTimeout(timing.current.showTimer)
    clearTimeout(timing.current.hideTimer)
    pending.current.clear()
    finish()
  }, [finish])

  const value = useMemo(() => ({ show, hide, withLoading }), [show, hide, withLoading])
  return (
    <LoadingContext.Provider value={value}>
      <div ref={shell} className="loading-provider">{children}</div>
      {view.active && <LoadingOverlay visible={view.visible} label={view.label} animation={animation} />}
    </LoadingContext.Provider>
  )
}

export function useLoading() {
  const value = useContext(LoadingContext)
  if (!value) throw new Error('useLoading must be used inside LoadingProvider')
  return value
}
