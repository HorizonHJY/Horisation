import React, { useEffect, useRef, useState } from 'react'
import { ConfirmDialog } from '../components/Modal'
import { PageHead } from '../components/PageShell'
import { api } from '../api'
import { Weather } from './tod/Scenes'
import Table from './tod/Table'
import './tod/game.css'
import { useI18n } from '../i18n'
import { newGame } from '../lib/todDeal'

/* Truth or Dare: pick a level, then pass the phone around the table
   (tod/Table.jsx). Turning a card over records the draw server-side; only a
   drawn prompt can be rated, and the first rating pays +2 XP (capped 5/day
   by xp_db). Prompt text comes from the server; every other string is a
   games.truthOrDare.* key. What has already been used, and when a pile is
   shuffled again, is decided in lib/todDeal.js. */

const LEVELS = ['ice', 'normal', 'adult', 'random']

/* These two deal 18+ cards. The first tap on either asks, once per device;
   without storage it asks every time. */
const HAS_ADULT = ['adult', 'random']
const ADULT_KEY = 'archbay.tod.adult_ok'
const adultOk = () => { try { return localStorage.getItem(ADULT_KEY) === '1' } catch { return false } }
const saveAdultOk = () => { try { localStorage.setItem(ADULT_KEY, '1') } catch { /* asks again next time */ } }

/* The tiles' weather never ends, so it stops while nobody can see it. */
function Levels({ loading, onPick }) {
  const { t } = useI18n()
  const [asking, setAsking]       = useState(null)   // level waiting for the 18+ yes
  const [hidden, setHidden]       = useState(document.hidden)
  const [offscreen, setOffscreen] = useState(false)
  const [reduced, setReduced]     = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const page = useRef(null)

  useEffect(() => {
    const visibility = () => setHidden(document.hidden)
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)')
    const change = () => setReduced(motion.matches)
    motion.addEventListener('change', change)
    document.addEventListener('visibilitychange', visibility)
    const observer = new IntersectionObserver(([item]) => {
      setOffscreen(!item.isIntersecting)
    })
    observer.observe(page.current)
    return () => {
      document.removeEventListener('visibilitychange', visibility)
      motion.removeEventListener('change', change)
      observer.disconnect()
    }
  }, [])

  return (
    <>
      <div ref={page} className="tod-page page-shell page-shell--narrow" data-paused={hidden || offscreen || reduced}>
        <PageHead title={t('games.truthOrDare.title')} />
        <div className="tod-levels" aria-busy={loading}>
          {LEVELS.map(key => (
            <button key={key} className={'tod-level tod-' + key}
                    disabled={loading}
                    onClick={() => (HAS_ADULT.includes(key) && !adultOk() ? setAsking(key) : onPick(key))}>
              <Weather level={key} />
              <span className="tod-level__name">{t(`games.truthOrDare.level.${key}`)}</span>
            </button>
          ))}
        </div>
      </div>
      {/* Outside .tod-page, whose button reset would strip the dialog's own buttons. */}
      {asking && (
        <ConfirmDialog
          title={t('games.truthOrDare.adultTitle')}
          message={t('games.truthOrDare.adultMsg')}
          confirmLabel={t('games.truthOrDare.adultYes')}
          destructive={false}
          onClose={() => setAsking(null)}
          onConfirm={() => { saveAdultOk(); setAsking(null); onPick(asking) }}
        />
      )}
    </>
  )
}

export default function TruthOrDare() {
  const { t } = useI18n()
  const [level, setLevel]     = useState(null)
  const [pool, setPool]       = useState([])
  const [loading, setLoading] = useState(false)
  const [toast, setToast]     = useState(null)
  const game  = useRef(newGame())
  const rated = useRef(new Set())

  useEffect(() => {
    if (!toast) return
    const id = setTimeout(() => setToast(null), 2600)
    return () => clearTimeout(id)
  }, [toast])

  const chooseLevel = async (key) => {
    if (loading) return
    setLoading(true)
    const d = await api.get(`/api/tod/prompts?level=${key}`)
    setLoading(false)
    if (!d.ok || !d.prompts?.length) {
      setToast(t('games.truthOrDare.loadFailed'))
      return
    }
    for (const id of Object.keys(d.my_ratings || {})) rated.current.add(id)
    setPool(d.prompts)
    setLevel(key)
    window.scrollTo(0, 0)
  }

  return (
    <>
      {level
        ? <Table pool={pool} limited={level === 'adult'} game={game} rated={rated} say={setToast} onBack={() => setLevel(null)} />
        : <Levels loading={loading} onPick={chooseLevel} />}
      {toast && <div className="tod-toast" role="status">{toast}</div>}
    </>
  )
}
