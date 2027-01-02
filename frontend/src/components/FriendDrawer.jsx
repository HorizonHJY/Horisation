import React, { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { House, Users, X } from 'lucide-react'
import { useI18n } from '../i18n'
import HandLoader from './HandLoader'
import Modal from './Modal'
import './FriendDrawer.css'

const SLIDE = 220   // ms, the closing animation in FriendDrawer.css

/**
 * The way to a friend's place: a button on the right edge of the scene it is put
 * in (any positioned box) and the drawer it opens. The page gives the friends it
 * may visit, in order, and one `status` per friend; the rest is in here.
 * `friends` is null while they load; `error` replaces them, with a retry.
 * `empty` says what an empty list means here, when it is not "no friends yet".
 */
export default function FriendDrawer({ friends, status, error, current, disabled, empty, onOpen, onVisit, onHome }) {
  const { t } = useI18n()
  const [phase, setPhase] = useState(null)   // null | 'open' | 'closing'
  const panel = useRef(null), drag = useRef(null)
  const at = useRef(null)   // where they were when it opened: the list must not change under the closing slide
  const close = () => setPhase('closing')
  const open = () => { at.current = current; setPhase('open'); onOpen() }
  const go = action => { close(); action() }

  useEffect(() => {
    if (phase !== 'closing') return
    const timer = setTimeout(() => setPhase(null), SLIDE)
    return () => clearTimeout(timer)
  }, [phase])
  // The browser's back button changes the scene behind an open drawer.
  useEffect(() => { setPhase(prev => prev && 'closing') }, [current])

  // Swipe right to close. Up and down stays the list's own scroll (touch-action).
  const start = e => { drag.current = e.pointerType === 'mouse' ? null : { x: e.clientX, by: 0 } }
  const move = e => {
    if (!drag.current) return
    drag.current.by = Math.max(0, e.clientX - drag.current.x)
    panel.current.style.transform = drag.current.by > 8 ? `translateX(${drag.current.by}px)` : ''
  }
  const end = e => {
    const by = e.type === 'pointerup' ? drag.current?.by : 0
    drag.current = null
    if (by > 64) close()
    else panel.current.style.transform = ''
  }

  const list = () => {
    if (error) return <div className="friend-drawer__note"><p role="alert">{error}</p><button type="button" className="btn btn-outline-secondary" onClick={onOpen}>{t('common.retry')}</button></div>
    if (!friends) return <div className="friend-drawer__note"><HandLoader /></div>
    if (!friends.length) return <p className="friend-drawer__note">{empty || t('friendDrawer.empty')}</p>
    return <ul>{friends.map(friend => {
      const note = status(friend)
      return <li key={friend.username}><button type="button" className="friend-drawer__row" aria-current={friend.username === at.current || undefined}
        onClick={() => go(() => friend.username !== current && onVisit(friend.username))}>
        <img src={friend.avatar_url || '/avatars/fox.svg'} alt="" />
        <span className="friend-drawer__name">{friend.name || t('common.member')}</span>
        {note && <span className="friend-drawer__status">{note}</span>}
      </button></li>
    })}</ul>
  }

  return <>
    <button type="button" className="friend-drawer-tab" disabled={disabled} aria-haspopup="dialog" onClick={open}>
      <Users size={20} aria-hidden="true" />{t('friendDrawer.title')}
    </button>
    {phase && createPortal(<Modal title={t('friendDrawer.title')} onClose={close} scrollable={false}
      className="friend-drawer" backdropClassName={`friend-drawer-backdrop${phase === 'closing' ? ' is-closing' : ''}`}>
      {({ titleId }) => <div className="friend-drawer__panel" ref={panel} onPointerDown={start} onPointerMove={move} onPointerUp={end} onPointerCancel={end}>
        <header><h2 id={titleId}>{t('friendDrawer.title')}</h2><button type="button" className="friend-drawer__close" aria-label={t('common.close')} onClick={close}><X size={20} aria-hidden="true" /></button></header>
        {at.current && <button type="button" className="friend-drawer__row friend-drawer__home" onClick={() => go(onHome)}><span className="friend-drawer__icon"><House size={20} aria-hidden="true" /></span><span className="friend-drawer__name">{t('friendDrawer.home')}</span></button>}
        {list()}
      </div>}
    </Modal>, document.body)}
  </>
}
