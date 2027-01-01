import React, { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { ChevronDown } from 'lucide-react'
import { api } from '../../api'
import { useAuth } from '../../App'
import { errText, useI18n } from '../../i18n'
import { clock } from '../../lib/gomoku'
import PageShell from '../../components/PageShell'
import { Chips, TabBar, Toast, useToast } from '../../components/ModuleShell'
import LoadState, { useLoad } from '../../components/LoadState'
import Modal from '../../components/Modal'
import RankList from '../../components/RankList'
import { CatHead } from '../../components/catpuzzle/CatBoard'
import Puzzle from '../../components/catpuzzle/Puzzle'
import Clock from '../../components/gomoku/Clock'
import './CatPuzzle.css'

const API = '/api/cat-puzzle', TABS = ['levels', 'daily', 'ranks']
const GROUPS = ['start', 'easy', 'middle', 'hard', 'master']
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

function LevelGrid({ levels, cleared, level, onPick }) {
  const { t } = useI18n()
  const per = levels.length / GROUPS.length
  return GROUPS.map((group, g) => {
    const mine = Array.from({ length: per }, (_, i) => g * per + i + 1), n = board(levels[g * per]).n
    return (
      <section className="cp-group" key={group}>
        <h3>{t(`games.catPuzzle.group.${group}`)} <span className="tnum">{n}×{n}</span><strong className="tnum">{mine.filter(l => cleared.includes(l)).length}/{per}</strong></h3>
        <div className="cp-group__levels">
          {mine.map(l => (
            <button key={l} type="button" className="cp-level tnum" aria-current={l === level || undefined}
                    aria-label={t(cleared.includes(l) ? 'games.catPuzzle.levelDone' : 'games.catPuzzle.level', { n: l })} onClick={() => onPick(l)}>
              {cleared.includes(l) ? <CatHead /> : l}
            </button>
          ))}
        </div>
      </section>
    )
  })
}

function Levels({ of: { data: { levels, cleared }, setData }, level, setLevel, show }) {
  const { t } = useI18n()
  const [choosing, setChoosing] = useState(false)
  const [save, retry] = useSave(show)
  const title = t('games.catPuzzle.level', { n: level })
  useEffect(() => { if (choosing) document.querySelector('.modal-body .cp-level[aria-current]').scrollIntoView({ block: 'center' }) }, [choosing])
  const grid = <LevelGrid levels={levels} cleared={cleared} level={level} onPick={(l) => { setLevel(l); setChoosing(false) }} />
  return (
    <>
      <Puzzle key={level} puzzle={board(levels[level - 1])} demo={!cleared.length && level === 1}
              head={<>
                <button type="button" className="cp-title d-lg-none" aria-haspopup="dialog" onClick={() => setChoosing(true)}>{title}<ChevronDown size={20} aria-hidden="true" /></button>
                <h2 className="cp-title d-none d-lg-block">{title}</h2>
              </>}
              onSolved={cats => save(`/levels/${level}`, { cats }, d => setData(all => ({ ...all, cleared: d.cleared })))}
              next={retry || (level < levels.length && <button type="button" className="btn btn-primary" disabled={!cleared.includes(level)} onClick={() => setLevel(level + 1)}>{t('games.catPuzzle.next')}</button>)}>
        <aside className="cp-levels d-none d-lg-grid">{grid}</aside>
      </Puzzle>
      {choosing && <Modal title={t('games.catPuzzle.choose')} onClose={() => setChoosing(false)}>{({ titleId }) => <>
        <div className="modal-header">
          <h5 className="modal-title" id={titleId}>{t('games.catPuzzle.choose')}</h5>
          <button type="button" className="btn-close" aria-label={t('common.close')} onClick={() => setChoosing(false)} />
        </div>
        <div className="modal-body cp-levels">{grid}</div>
      </>}</Modal>}
    </>
  )
}

/** The clock starts with the first opening, so opening is a button of its own. */
function Daily({ onRanks, show }) {
  const { t, fmt } = useI18n()
  const today = useLoad(d => ({ ...d, at: Date.now() }), show)
  const { load, data, setData } = today
  const [save, retry] = useSave(show)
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
    <Puzzle key={day} puzzle={board(regions)}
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
  const [level, setLevel] = useState(null)
  const all = useLoad((d) => {
    setLevel(l => l ?? (d.levels.findIndex((_, i) => !d.cleared.includes(i + 1)) + 1 || d.levels.length))   // the first one not cleared
    return d
  }, show)
  const { load, data, setData } = all
  useEffect(() => { load(`${API}/levels`) }, [load])

  return (
    <PageShell title={t('nav.catPuzzle')} className="cp-page">
      <TabBar name="cat-puzzle" label={t('nav.catPuzzle')} value={tab} onChange={go} tabs={TABS.map(key => ({ key, label: t(`games.catPuzzle.tab.${key}`) }))} />
      <Toast toast={toast} />
      {tab === 'ranks' ? <Ranks show={show} />
        : !data ? <LoadState of={all} />
        : tab === 'levels' ? <Levels of={all} level={level} setLevel={setLevel} show={show} />
        : <Daily onRanks={() => go('ranks')} show={show} />}
    </PageShell>
  )
}
