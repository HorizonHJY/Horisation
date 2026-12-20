import React, { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Sprout } from 'lucide-react'
import { api } from '../api'
import { errText, useI18n, usePageTitle } from '../i18n'
import { useSocketEvent } from '../components/SocketProvider'
import HandLoader from '../components/HandLoader'
import PlotGrid from '../components/farm/PlotGrid'
import FarmScene from '../components/farm/FarmScene'
import FarmEffects, { WalletCoins } from '../components/farm/FarmEffects'
import TutorialOverlay, { loadTutorial, saveTutorial } from '../components/farm/TutorialOverlay'
import PlantSheet from '../components/farm/PlantSheet'
import ShopPanel from '../components/farm/ShopPanel'
import WarehousePanel from '../components/farm/WarehousePanel'
import FriendFarmList from '../components/farm/FriendFarmList'
import FriendFarm from '../components/farm/FriendFarm'
import FarmLog from '../components/farm/FarmLog'
import { fmtDuration, secondsLeft, tutorialStep } from '../lib/farm'
import './Farm.css'

const TABS = ['my', 'friends', 'warehouse', 'shop', 'log']
export default function Farm() {
  usePageTitle('nav.farm')
  const { t } = useI18n()
  const navigate = useNavigate()
  const [tab, setTab] = useState('my')
  const [data, setData] = useState({})
  const [failures, setFailures] = useState({})
  const [visiting, setVisiting] = useState(null)
  const [plantSlot, setPlantSlot] = useState(null)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const [effect, setEffect] = useState(null)
  const [tutorial, setTutorial] = useState(loadTutorial)
  const effectId = useRef(0)
  const [now, setNow] = useState(Date.now())
  const guard = useRef(false)
  const versions = useRef({})
  const alive = useRef(true)
  const crossed = useRef(new Set())

  // A late read cannot overwrite a newer action response or a different friend.
  const read = useCallback(async (key, path = key) => {
    const version = versions.current[key] = (versions.current[key] || 0) + 1
    const result = await api.get(`/api/farm/${path}`)
    if (!alive.current || versions.current[key] !== version) return
    setFailures(prev => ({ ...prev, [key]: result.ok ? '' : errText(result, t) }))
    if (result.ok) setData(prev => ({ ...prev, [key]: result }))
    else {
      setNotice(errText(result, t))
      if (key === 'visitor') setData(prev => ({ ...prev, visitor: null }))
    }
    return result
  }, [t])

  useEffect(() => {
    alive.current = true
    read('me'); read('shop'); read('warehouse')
    return () => { alive.current = false }
  }, [read])
  useEffect(() => {
    if (['friends', 'warehouse', 'log'].includes(tab)) read(tab)
  }, [tab, read])
  useEffect(() => {
    if (visiting) read('visitor', `u/${encodeURIComponent(visiting)}`)
    return () => { versions.current.visitor = (versions.current.visitor || 0) + 1 }
  }, [visiting, read])
  useEffect(() => {
    const tick = setInterval(() => setNow(Date.now()), 1000)
    // Background tabs and client clock skew must eventually reconcile too.
    const refresh = setInterval(() => {
      if (guard.current || document.hidden) return
      read('me'); read('shop')
      if (visiting) read('visitor', `u/${encodeURIComponent(visiting)}`)
      if (['friends', 'warehouse', 'log'].includes(tab)) read(tab)
    }, 30000)
    return () => { clearInterval(tick); clearInterval(refresh) }
  }, [read, visiting, tab])
  useEffect(() => {
    if (busy) return
    for (const [key, snapshot] of [['me', data.me], ['visitor', visiting && data.visitor]]) {
      const due = (snapshot?.plots || []).some(plot => {
        const deadlines = plot.state === 'growing' ? [plot.durian?.next_fruit_at || plot.ready_at] : [plot.wither_at, ...(key === 'visitor' ? [plot.protected_until] : [])]
        return deadlines.some(deadline => {
          const id = `${key}:${visiting || ''}:${plot.slot}:${plot.crop_seq}:${deadline}`
          if (!plot.crop || !deadline || secondsLeft(deadline, now) > 0 || crossed.current.has(id)) return false
          crossed.current.add(id)
          return true
        })
      })
      if (due) read(key, key === 'visitor' ? `u/${encodeURIComponent(visiting)}` : 'me')
    }
  }, [now, data.me, data.visitor, visiting, read, busy])

  const refreshEvent = (kind, event) => {
    setNotice(kind === 'ripe' ? t('farm.ripeToast', { n: event.count }) : t('farm.stolenToast', { name: event.thief_display?.trim() || t('common.member'), n: event.count }))
    read('me')
  }
  useSocketEvent('farm_ripe', event => refreshEvent('ripe', event))
  useSocketEvent('farm_stolen', event => refreshEvent('stolen', event))

  const act = async (action, body) => {
    if (guard.current) return false
    guard.current = true; setBusy(true); setNotice('')
    versions.current.me = (versions.current.me || 0) + 1
    try {
      const result = await api.post(`/api/farm/${action}`, body)
      if (!alive.current) return false
      let actionNotice, successEffect, reconciledMe
      if (result.ok) {
        if (Array.isArray(result.plots)) {
          versions.current.me = (versions.current.me || 0) + 1
          setData(prev => ({ ...prev, me: result }))
        }
        if (action === 'plant') setPlantSlot(null)
        const crop = result.crop || result.planted?.crop
        const fx = { id: ++effectId.current, action, slot: body.slot, visitor: action === 'steal', owner: body.owner, crop }
        if (action === 'plant' && result.planted) fx.text = t('farm.fx.plant', { crop: t(`farm.crop.${crop}`) })
        if (action === 'harvest' || action === 'steal') fx.text = t('farm.fx.collect', { n: result.gained, crop: t(`farm.crop.${crop}`) })
        if (action === 'sell') Object.assign(fx, { text: t('farm.sold', { n: result.coins_gained }), fromCoins: me.coins, toCoins: result.coins })
        if (result.farm_xp_awarded) fx.xp = t('farm.xp', { n: result.xp_delta })
        if (result.level > me.level) fx.xp = [fx.xp, t('farm.fx.level', { n: result.level })].filter(Boolean).join(' · ')
        if (fx.text || fx.xp) { successEffect = fx; setEffect(fx) }
        actionNotice = action === 'harvest' || action === 'steal' ? t('farm.gained', { n: result.gained, crop: t(`farm.crop.${result.crop}`) }) + (result.farm_xp_awarded ? ` · ${t('farm.xp', { n: result.xp_delta })}` : '') : action === 'sell' ? t('farm.sold', { n: result.coins_gained }) : t('farm.saved')
        if (action === 'sell' && tutorial === 'active' && step === 'sell' && body.items.some(item => item.crop === 'carrot' && item.quantity > 0)) {
          saveTutorial('done'); setTutorial('done')
          actionNotice += ` · ${t('farm.tutorial.complete')}`
        }
      } else actionNotice = errText(result, t)
      // Never retry a write: reconcile stale/raced/ambiguous responses by reading.
      const refreshes = [read('shop')]
      if (!result.ok || !Array.isArray(result.plots) || result.farm_xp_awarded) refreshes.push(read('me').then(snapshot => { reconciledMe = snapshot }))
      if (visiting) refreshes.push(read('visitor', `u/${encodeURIComponent(visiting)}`))
      if (['friends', 'warehouse', 'log'].includes(tab)) refreshes.push(read(tab))
      if (tab !== 'warehouse' && ['harvest', 'steal', 'sell'].includes(action)) refreshes.push(read('warehouse'))
      await Promise.all(refreshes)
      if (alive.current) {
        if (successEffect && reconciledMe?.level > me.level) setEffect({ ...successEffect, xp: [result.farm_xp_awarded ? t('farm.xp', { n: result.xp_delta }) : '', t('farm.fx.level', { n: reconciledMe.level })].filter(Boolean).join(' · ') })
        setNotice(actionNotice)
      }
      return result.ok
    } finally { guard.current = false; if (alive.current) setBusy(false) }
  }

  const me = data.me
  const step = tutorial === 'active' && me && !busy
    ? tutorialStep({ plots: me.plots, warehouse: data.warehouse?.total === me.warehouse_count ? data.warehouse : null }) : null
  const tutorialPlot = me?.plots?.find(plot => plot.crop === 'carrot') || me?.plots?.find(plot => plot.slot === 0)
  useEffect(() => {
    if (!tutorial && me?.plots?.length && me.plots.every(plot => plot.crop_seq === 0)) {
      saveTutorial('active'); setTutorial('active')
    }
    if (step === 'complete') {
      saveTutorial('done'); setTutorial('done'); setNotice(t('farm.tutorial.complete'))
    }
  }, [tutorial, me, step, t])
  useEffect(() => {
    if (!effect) return
    const timer = setTimeout(() => setEffect(null), 2600)
    return () => clearTimeout(timer)
  }, [effect])
  const skipTutorial = () => { saveTutorial('skipped'); setTutorial('skipped') }
  const nextTutorial = () => {
    if (step === 'sell') setTab('warehouse')
    else { setTab('my'); if (step === 'plant') setPlantSlot(0) }
  }
  const crops = (data.shop?.categories || []).flatMap(c => c.items).filter(c => c.seed != null)
  const unavailable = key => failures[key] ? <div className="farm-empty"><p role="alert">{failures[key]}</p><button disabled={busy} onClick={() => read(key, key === 'visitor' ? `u/${encodeURIComponent(visiting)}` : key)}>{t('farm.retry')}</button></div> : <HandLoader />
  const visit = username => { setData(prev => ({ ...prev, visitor: null })); setVisiting(username) }
  const back = () => { setVisiting(null); read('friends') }
  return <div className="farm-page farm-ui">
    <header className="farm-header"><div><p className="farm-eyebrow"><Sprout size={18} aria-hidden="true" />{t('farm.subtitle')}</p><h1>{t('nav.farm')}</h1></div>
      {me && <div className="farm-wallet"><WalletCoins coins={me.coins} effect={effect} label={n => t('farm.coins', { n })} /><span>{t('farm.level', { n: me.level })}</span><span>{t('farm.capacity', { n: me.warehouse_count, cap: me.warehouse_cap })}</span></div>}
    </header>
    <div className="farm-tabs" role="group" aria-label={t('nav.farm')}>{TABS.map(key => <button key={key} aria-pressed={key === tab} disabled={busy} onClick={() => { setTab(key); setNotice(''); if (key !== 'friends') setVisiting(null) }}>{t(`farm.tabs.${key}`)}</button>)}</div>
    <div className="farm-notice" role="status" aria-live="polite">{notice}</div>
    <FarmEffects effect={effect} />
    {step && step !== 'complete' && <TutorialOverlay step={step} tab={tab} countdown={fmtDuration(secondsLeft(tutorialPlot?.ready_at, now))} busy={busy} onNext={nextTutorial} onSkip={skipTutorial} />}
    {!me ? unavailable('me') : <div className="farm-panel" aria-busy={busy}>
      {tab === 'my' && <section><div className="farm-panel-heading"><h2>{t('farm.tabs.my')}</h2><button disabled={busy} onClick={() => { void api.post('/api/farm/event', { kind: 'market_click' }); navigate('/market') }}>{t('farm.market')}</button></div>
        <p className="farm-hint">{t('farm.fertilizerOwned', { n: me.items?.fertilizer })}</p>
        <FarmScene now={now}><PlotGrid effect={effect} highlightSlot={step === 'plant' || step === 'harvest' ? tutorialPlot?.slot : null} plots={me.plots || []} me={me} now={now} busy={busy || !data.shop} onPlant={slot => { setNotice(''); setPlantSlot(slot) }} onHarvest={slot => act('harvest', { slot })} onFertilize={slot => act('use_item', { item_type: 'fertilizer', slot })} /></FarmScene>
        {failures.shop && unavailable('shop')}
      </section>}
      {tab === 'shop' && (data.shop ? <ShopPanel shop={data.shop} me={me} busy={busy} onBuy={body => act('buy', body)} /> : unavailable('shop'))}
      {tab === 'warehouse' && (data.warehouse ? <WarehousePanel warehouse={data.warehouse} busy={busy} notice={notice} onPrepare={() => setNotice('')} onSell={items => act('sell', { items })} /> : unavailable('warehouse'))}
      {tab === 'log' && (data.log ? <FarmLog events={data.log.events || []} now={now} /> : unavailable('log'))}
      {tab === 'friends' && (visiting ? data.visitor ? <FriendFarm effect={effect} farm={data.visitor} me={me} busy={busy} now={now} onBack={back} onSteal={slot => act('steal', { owner: visiting, slot })} /> : <><button disabled={busy} onClick={back}>{t('farm.backFriends')}</button>{unavailable('visitor')}</> : data.friends ? <FriendFarmList friends={data.friends.friends || []} busy={busy} onVisit={visit} /> : unavailable('friends'))}
    </div>}
    {plantSlot != null && me && data.shop && <PlantSheet tutorial={step === 'plant'} slot={plantSlot} me={me} crops={crops} busy={busy} notice={notice} onClose={() => setPlantSlot(null)} onPlant={(slot, crop) => act('plant', { slot, crop })} />}
  </div>
}
