import React, { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api } from '../../api'
import { useAuth } from '../../App'
import { errText, useI18n } from '../../i18n'
import { clock } from '../../lib/gomoku'
import { createCatSound } from '../../lib/catSound'
import PageShell from '../../components/PageShell'
import { Chips, TabBar, Toast, useToast } from '../../components/ModuleShell'
import LoadState, { useLoad } from '../../components/LoadState'
import RankList from '../../components/RankList'
import { CatHead } from '../../components/catpuzzle/CatBoard'
import Puzzle from '../../components/catpuzzle/Puzzle'
import Clock from '../../components/gomoku/Clock'
import './CatPuzzle.css'

const API = '/api/cat-puzzle', TABS = ['levels', 'daily', 'ranks']
const board = regions => ({ n: Math.sqrt(regions.length), regions })

/** Sends a solved board. Until the server has it, `retry` is a button for it. */
function useSave(show) {
  const { t } = useI18n()
  const [again, setAgain] = useState(null)
  const save = async (path, body, then) => {
    setAgain(null)
    const d = await api.post(API + path, body)
    if (d.ok) { then(d); return }
    show(errText(d, t), 'danger')
    setAgain(() => () => save(path, body, then))
  }
  return [save, again && <button type="button" className="btn btn-primary" onClick={again}>{t('common.retry')}</button>]
}

/** Sound belongs to a board: the other screens have no button to turn it off. */
const useBoardSound = (sound, board) => useEffect(() => board ? () => sound.close() : undefined, [sound, board])

/** The server says which level it is; clearing it brings the next one. */
function Levels({ show, sound }) {
  const { user } = useAuth()
  const { t, fmt } = useI18n()
  const mine = useLoad(d => d)
  const { load, data, setData } = mine
  const [save, retry] = useSave(show)
  const [then, setThen] = useState(null)
  useBoardSound(sound, !!data?.level)
  useEffect(() => { load(`${API}/level`) }, [load])
  useEffect(() => {
    if (!data?.opens_at) return undefined
    const wait = setInterval(() => Date.now() > data.opens_at && load(`${API}/level`), 15_000)
    return () => clearInterval(wait)
  }, [data, load])

  if (!data) return <LoadState of={mine} />
  const { level, regions, number, of, limit, opens_at } = data
  if (!level) return (
    <div className="cp-cover">
      <CatHead mood={limit ? 'sleep' : 'stars'} />
      <h2 className="cp-title">{limit ? t('games.catPuzzle.pause', { n: limit, time: fmt.time(opens_at) }) : t('games.catPuzzle.all')}</h2>
    </div>
  )
  return (
    <Puzzle key={level} puzzle={board(regions)} sound={sound} demo={level === 1} kept={`cat-puzzle.game.v1:${user.username}`}
            head={<h2 className="cp-title">{t(of ? 'games.catPuzzle.start' : 'games.catPuzzle.level', { n: number, of })}</h2>}
            onSolved={cats => save(`/level/${level}`, { cats }, setThen)}
            next={retry || <button type="button" className="btn btn-primary" disabled={!then} onClick={() => { setData(then); setThen(null) }}>{t('games.catPuzzle.next')}</button>} />
  )
}

/** The clock starts with the first opening, so opening is a button of its own. */
function Daily({ onRanks, show, sound }) {
  const { t, fmt } = useI18n()
  const today = useLoad(d => ({ ...d, at: Date.now() }), show)
  const { load, data, setData } = today
  const [save, retry] = useSave(show)
  useBoardSound(sound, !!data?.day)
  useEffect(() => { load(`${API}/daily`) }, [load])

  if (!data) return <LoadState of={today} />
  if (!data.day) return (
    <div className="cp-cover">
      <CatHead mood="peek" />
      <button type="button" className="btn btn-primary" onClick={() => load(`${API}/daily`, () => api.post(`${API}/daily`))}>{t('games.catPuzzle.begin')}</button>
    </div>
  )
  const { day, regions, ms, elapsed, at } = data
  return (
    <Puzzle key={day} puzzle={board(regions)} sound={sound}
            head={<div className="cp-day">
              <h2 className="cp-title">{fmt.monthDay(day)}</h2>
              <Clock ms={ms ?? elapsed} at={at} running={ms === null} now={Date.now}>{now => <span className="cp-clock tnum" role="timer">{clock(now)}</span>}</Clock>
            </div>}
            onSolved={cats => ms === null && save('/daily/clear', { day, cats }, d => setData(old => ({ ...old, ms: d.ms })))}
            next={retry || <button type="button" className="btn btn-primary" disabled={ms === null} onClick={onRanks}>{t('games.catPuzzle.tab.ranks')}</button>} />
  )
}

function Ranks({ show }) {
  const { user } = useAuth()
  const { t } = useI18n()
  const [by, setBy] = useState('daily')
  const ranks = useLoad(d => d, show)
  const { load, data } = ranks
  useEffect(() => { load(`${API}/leaderboard/${by}`) }, [by, load])
  const rows = data && (data.me && !data.rows.some(p => p.username === user.username) ? [...data.rows, data.me] : data.rows)
  return (
    <div className="cp-ranks">
      <Chips label={t('games.catPuzzle.tab.ranks')} value={by} onChange={setBy}
             options={['daily', 'levels'].map(key => ({ key, label: t(`games.catPuzzle.by.${key}`) }))} />
      {!data ? <LoadState of={ranks} />
        : rows.length ? <RankList rows={rows} me={user.username} score={p => by === 'daily' ? clock(p.ms) : t('games.catPuzzle.cleared', { count: p.cleared })} />
        : <div className="cp-cover"><CatHead mood="sleep" /><p>{t('games.catPuzzle.nobody')}</p></div>}
    </div>
  )
}

/** /fun/cat-puzzle: the levels, `?tab=daily` and `?tab=ranks`. */
export default function CatPuzzle() {
  const { t } = useI18n()
  const [params, setParams] = useSearchParams()
  const tab = TABS.includes(params.get('tab')) ? params.get('tab') : TABS[0]
  const go = key => setParams(key === TABS[0] ? {} : { tab: key }, { replace: true })
  const [toast, show] = useToast()
  const [sound] = useState(createCatSound)

  return (
    <PageShell title={t('nav.catPuzzle')} className="cp-page">
      <TabBar name="cat-puzzle" label={t('nav.catPuzzle')} value={tab} onChange={go} tabs={TABS.map(key => ({ key, label: t(`games.catPuzzle.tab.${key}`) }))} />
      <Toast toast={toast} />
      {tab === 'ranks' ? <Ranks show={show} />
        : tab === 'levels' ? <Levels show={show} sound={sound} />
        : <Daily onRanks={() => go('ranks')} show={show} sound={sound} />}
    </PageShell>
  )
}
