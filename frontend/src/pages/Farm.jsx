import React, { useCallback, useEffect, useRef, useState } from 'react'
import { TabBar } from '../components/ModuleShell'
import { Volume2, VolumeX } from 'lucide-react'
import { api } from '../api'
import { errText, useI18n, usePageTitle } from '../i18n'
import { useAuth } from '../App'
import { useSocketEvent } from '../components/SocketProvider'
import HandLoader from '../components/HandLoader'
import FriendDrawer from '../components/FriendDrawer'
import HarvestAll, { StealAll } from '../components/farm/HarvestAll'
import PlotGrid from '../components/farm/PlotGrid'
import FarmScene from '../components/farm/FarmScene'
import FarmEffects, { Celebration, HarvestFlight, WalletCoins } from '../components/farm/FarmEffects'
import TutorialOverlay, { loadTutorial, saveTutorial } from '../components/farm/TutorialOverlay'
import PlotMenu from '../components/farm/PlotMenu'
import ShopPanel from '../components/farm/ShopPanel'
import WarehousePanel from '../components/farm/WarehousePanel'
import { FriendHead, FriendPlots, stealState } from '../components/farm/FriendFarm'
import FarmLog from '../components/farm/FarmLog'
import PriceBoard from '../components/farm/PriceBoard'
import { fieldPlots, fmtDuration, MAX_PLOTS, secondsLeft, stolenBubbles, tutorialStep } from '../lib/farm'
import { ripePlots } from '../lib/farmHarvest'
import { purchaseDone, purchaseToken } from '../lib/farmPurchase'
import { createFarmSound } from '../lib/farmSound'
import { useFriendRemarks, useVisit } from '../lib/useVisit'
import './Farm.css'

const TABS = ['my', 'warehouse', 'shop', 'prices', 'log']
const READS = ['warehouse', 'prices', 'log'] // the tabs with a read of their own
const SOUNDS = { plant: 'plant', harvest: 'harvest', harvest_all: 'harvest', steal_all: 'harvest', uproot: 'uproot', sell: 'sell' }
const STOLEN_KEY = 'farm.stolenSeen.v1'
export default function Farm() {
  usePageTitle('nav.farm')
  const { t } = useI18n()
  const { user } = useAuth() || {}
  const [tab, setTab] = useState('my')
  const { visiting, visit, goHome } = useVisit(user?.username)
  const view = visiting ? 'friend' : tab
  const remarks = useFriendRemarks()
  const [data, setData] = useState({})
  const [failures, setFailures] = useState({})
  const [menuSlot, setMenuSlot] = useState(null)
  const [menuError, setMenuError] = useState(null)
  const [pendingSlot, setPendingSlot] = useState(null)
  const [lastCrops, setLastCrops] = useState({})
  const [celebration, setCelebration] = useState(null)
  const [bubbles, setBubbles] = useState({})
  const [shopFocus, setShopFocus] = useState(null)
  const [paused, setPaused] = useState(false)
  const sound = useRef(null)
  if (!sound.current) sound.current = createFarmSound()
  const [soundOn, setSoundOn] = useState(() => sound.current.on)
  const menuRef = useRef(null)
  menuRef.current = menuSlot
  const known = useRef(null)
  const autoOpened = useRef(false)
  const [busy, setBusy] = useState(false)
  const [buyResult, setBuyResult] = useState('')
  const [notice, setNotice] = useState('')
  const [batch, setBatch] = useState(null)
  const [effect, setEffect] = useState(null)
  const [tutorial, setTutorial] = useState(loadTutorial)
  const effectId = useRef(0)
  const [now, setNow] = useState(Date.now())
  const guard = useRef(false)
  const place = useRef(null)   // the farm on screen now, for an answer that comes after leaving
  place.current = visiting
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
    else if (key === 'visitor') setData(prev => ({ ...prev, visitor: null }))
    else if (key !== 'friends') setNotice(errText(result, t)) // these two say it where they stand
    return result
  }, [t])

  useEffect(() => {
    alive.current = true
    read('me'); read('shop'); read('warehouse')
    return () => { alive.current = false }
  }, [read])
  useEffect(() => {
    if (READS.includes(view)) read(view)
  }, [view, read])
  useEffect(() => {
    setBatch(null); setNotice(''); setFailures(prev => ({ ...prev, visitor: '' }))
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
      if (READS.includes(view)) read(view)
    }, 30000)
    return () => { clearInterval(tick); clearInterval(refresh) }
  }, [read, visiting, view])
  // The last friend's farm is never shown under the next one's name.
  const farm = data.visitor?.owner.username === visiting ? data.visitor : null
  useEffect(() => {
    if (busy) return
    for (const [key, snapshot] of [['me', data.me], ['visitor', farm]]) {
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
  }, [now, data.me, farm, visiting, read, busy])

  // Thefts since the last visit, read from the existing log; each is shown once.
  const stolenKey = `${STOLEN_KEY}:${user?.username || ''}`
  const checkStolen = useCallback(async () => {
    const result = await api.get('/api/farm/log?limit=50')
    if (!alive.current || !result.ok) return
    let seen = null
    try { seen = localStorage.getItem(stolenKey) } catch { /* no storage: nothing is remembered, so nothing is replayed */ return }
    const { maxId, bubbles: fresh } = stolenBubbles(result.events, seen == null ? Infinity : Number(seen) || 0)
    const latest = seen == null ? (result.events || []).reduce((max, e) => Math.max(max, e.id || 0), 0) : maxId
    try { localStorage.setItem(stolenKey, String(latest)) } catch { return }
    if (!fresh.length) return
    setBubbles(Object.fromEntries(fresh.map(b => [b.slot, t(b.count > 1 ? 'farm.stolenBubbleMany' : 'farm.stolenBubble', { name: b.name || t('common.member'), count: b.count, n: b.amount })])))
  }, [stolenKey, t])
  // Only while My Farm is on screen, so the bubble is seen and not spent in the background.
  useEffect(() => { if (view === 'my' && !paused) checkStolen() }, [checkStolen, view, paused])
  useEffect(() => {
    if (!Object.keys(bubbles).length) return
    const timer = setTimeout(() => setBubbles({}), 8000)
    return () => clearTimeout(timer)
  }, [bubbles])
  useEffect(() => {
    const sync = () => setPaused(document.hidden)
    document.addEventListener('visibilitychange', sync)
    return () => { document.removeEventListener('visibilitychange', sync); sound.current?.close() }
  }, [])

  useSocketEvent('farm_stolen', event => {
    setNotice(t('farm.stolenToast', { name: event.thief_display?.trim() || t('common.member'), n: event.count }))
    read('me')
    checkStolen()
  })

  const act = async (action, body) => {
    if (guard.current) return false
    guard.current = true; setBusy(true); setNotice(''); setMenuError(null); setBatch(null); setBuyResult('')
    const isBatch = action === 'harvest_all' || action === 'steal_all'
    // Created inside the click; the cue itself only plays once the server agrees.
    sound.current.unlock()
    if (Number.isInteger(body?.slot)) setPendingSlot(body.slot)
    versions.current.me = (versions.current.me || 0) + 1
    try {
      const buying = action === 'buy', token = buying ? purchaseToken(body) : null
      const result = await api.post(`/api/farm/${action}`, buying ? { ...body, token } : body)
      // Before the unmount check: the purchase is done even if the page is gone.
      if (buying && result.bought) purchaseDone(body, token)
      if (!alive.current) return false
      let actionNotice
      if (result.ok) {
        if (Array.isArray(result.plots)) {
          versions.current.me = (versions.current.me || 0) + 1
          setData(prev => ({ ...prev, me: result }))
        }
        if (action === 'plant') setMenuSlot(null)
        const crop = result.crop || result.planted?.crop || result.uprooted?.crop
        // After a harvest the menu stays on the (now empty) plot, last crop marked.
        if (action === 'harvest') setLastCrops(prev => ({ ...prev, [body.slot]: crop }))
        if (action === 'harvest_all') setLastCrops(prev => ({ ...prev, ...Object.fromEntries(result.harvested.map(plot => [plot.slot, plot.crop])) }))
        if (SOUNDS[action]) sound.current.play(SOUNDS[action])
        const fx = { id: ++effectId.current, action, slot: body.slot, crop }
        if (action === 'plant' && result.planted) fx.text = t('farm.fx.plant', { crop: t(`farm.crop.${crop}`) })
        if (action === 'harvest') fx.text = t('farm.fx.collect', { n: result.gained, crop: t(`farm.crop.${crop}`) })
        if (action === 'uproot') fx.text = t('farm.fx.uproot', { crop: t(`farm.crop.${crop}`) })
        if (action === 'sell') Object.assign(fx, { text: t('farm.sold', { n: result.coins_gained }), fromCoins: me.coins, toCoins: result.coins })
        // A batch says everything in its own summary; only the flight and the bump play.
        if (isBatch) Object.assign(fx, { action: 'harvest', from: result.harvested || result.stolen })
        else if (result.farm_xp_awarded) fx.xp = t('farm.xp', { n: result.xp_delta })
        if (place.current === visiting && (fx.text || fx.xp || fx.from)) setEffect(fx)
        actionNotice = action === 'harvest' ? t('farm.gained', { n: result.gained, crop: t(`farm.crop.${result.crop}`) }) + (result.farm_xp_awarded ? ` · ${t('farm.xp', { n: result.xp_delta })}` : '') : action === 'sell' ? t('farm.sold', { n: result.coins_gained }) : isBatch ? '' : result.upgraded ? t('farm.upgraded', { soil: t(`farm.soil.${result.upgraded.soil}`) }) : t(result.replayed ? 'farm.purchaseReplayed' : 'farm.saved')
        if (action === 'sell' && tutorial === 'active' && step === 'sell' && body.items.some(item => item.crop === 'carrot' && item.quantity > 0)) {
          saveTutorial('done'); setTutorial('done')
          actionNotice += ` · ${t('farm.tutorial.complete')}`
        }
      } else {
        // No code: the answer was lost, so the purchase may or may not have happened.
        actionNotice = isBatch ? '' : buying && !result.code ? t('farm.purchaseUnknown') : errText(result, t)
        // The plot is exactly as it was; the menu says why.
        if (menuRef.current != null && menuRef.current === body?.slot) setMenuError({ text: actionNotice, code: result.code, params: result.params })
      }
      if (isBatch && place.current === visiting) setBatch({ ...result, action })
      // Never retry a write: reconcile stale/raced/ambiguous responses by reading.
      const refreshes = [read('shop')]
      if (!result.ok || !Array.isArray(result.plots) || result.farm_xp_awarded) refreshes.push(read('me'))
      if (visiting) refreshes.push(read('visitor', `u/${encodeURIComponent(visiting)}`))
      if (action === 'steal_all') refreshes.push(read('friends'))
      if (READS.includes(view)) refreshes.push(read(view))
      if (view !== 'warehouse' && ['harvest', 'harvest_all', 'steal_all', 'sell'].includes(action)) refreshes.push(read('warehouse'))
      await Promise.all(refreshes)
      if (alive.current) { setNotice(actionNotice); if (buying) setBuyResult(actionNotice) }
      return result.ok
    } finally { guard.current = false; if (alive.current) { setBusy(false); setPendingSlot(null) } }
  }

  const me = data.me
  const step = tutorial === 'active' && me && !busy
    ? tutorialStep({ plots: me.plots, warehouse: data.warehouse?.total === me.warehouse_count ? data.warehouse : null }) : null
  const tutorialPlot = me?.plots?.find(plot => plot.crop === 'carrot') || me?.plots?.find(plot => plot.slot === 0)
  useEffect(() => {
    if (!tutorial && me?.plots?.length && me.plots.every(plot => plot.crop_seq === 0)) {
      saveTutorial('active'); setTutorial('active')
    }
    // Reached only without the guided sale (a reload after it, or the carrot was
    // dug up or withered): end the guide quietly, nothing was just achieved.
    if (step === 'complete') {
      saveTutorial('done'); setTutorial('done')
    }
  }, [tutorial, me, step, t])
  useEffect(() => {
    if (!effect) return
    const timer = setTimeout(() => setEffect(null), 2600)
    return () => clearTimeout(timer)
  }, [effect])
  // One short cheer when the server reports a higher level or a newly unlocked crop.
  useEffect(() => {
    if (!me) return
    const prev = known.current
    known.current = { level: me.level, unlocked: me.unlocked || [] }
    if (!prev) return
    const crops = known.current.unlocked.filter(slug => !prev.unlocked.includes(slug))
    const parts = [me.level > prev.level && t('farm.fx.level', { n: me.level }), crops.length && t('farm.fx.unlock', { crops: crops.map(slug => t(`farm.crop.${slug}`)).join(t('farm.fx.listJoin')) })].filter(Boolean)
    if (parts.length) setCelebration({ id: Date.now(), crops, text: parts.join(' · ') })
  }, [me, t])
  useEffect(() => {
    if (!celebration) return
    const timer = setTimeout(() => setCelebration(null), 3200)
    return () => clearTimeout(timer)
  }, [celebration])
  // The guide opens the first plot's menu once; closing it is the reader's call.
  useEffect(() => {
    // `step` is null while a write is out; that is not leaving the plant step.
    if (step !== 'plant') { if (!busy) autoOpened.current = false; return }
    if (view === 'my' && data.shop && menuSlot == null && !autoOpened.current && tutorialPlot) { autoOpened.current = true; setMenuSlot(tutorialPlot.slot) }
  }, [step, busy, view, data.shop, menuSlot, tutorialPlot])
  useEffect(() => {
    if (tab !== 'shop' || !shopFocus || !data.shop) return
    const card = document.querySelector(`[data-shop-item="${shopFocus}"]`)
    card?.scrollIntoView({ block: 'center' })
    card?.querySelector('button')?.focus({ preventScroll: true })
    setShopFocus(null)
  }, [tab, shopFocus, data.shop])
  const skipTutorial = () => { saveTutorial('skipped'); setTutorial('skipped') }
  const nextTutorial = () => {
    setBatch(null)
    if (step === 'sell') goTab('warehouse')
    else { goTab('my'); if (step === 'plant') setMenuSlot(tutorialPlot?.slot ?? 0) }
  }
  const crops = (data.shop?.categories || []).flatMap(c => c.items).filter(c => c.seed != null)
  const unavailable = key => failures[key] ? <div className="farm-empty"><p role="alert">{failures[key]}</p><button disabled={busy} onClick={() => read(key, key === 'visitor' ? `u/${encodeURIComponent(visiting)}` : key)}>{t('farm.retry')}</button></div> : <HandLoader />
  const goTab = key => { if (visiting) goHome(); setTab(key) }
  // The phone's back button can change farms before the answer is in.
  const batchOf = action => batch?.action === action ? batch : null
  const goWarehouse = () => { setMenuSlot(null); setMenuError(null); setNotice(''); setBatch(null); goTab('warehouse') }
  const goShop = item => { setNotice(''); setShopFocus(item); setTab('shop') }
  const toggleSound = () => { const on = !soundOn; sound.current.setOn(on); setSoundOn(on); if (on) { sound.current.unlock(); sound.current.play('plant') } }
  const openMenu = slot => { setNotice(''); setBatch(null); setMenuError(null); setMenuSlot(slot) }
  const menuPlot = view === 'my' && menuSlot != null ? me?.plots?.find(plot => plot.slot === menuSlot) : null
  // My farm and a friend's farm are laid out alike.
  const onField = view === 'my' || !!visiting
  const pits = me?.tree_pits || []
  const friends = data.friends?.friends.map(friend => ({ ...friend, name: remarks[friend.username] || friend.display_name?.trim() }))
  const thief = farm && stealState(farm, me)
  const celebrationText = celebration?.text || ''
  return <div className={`farm-page farm-ui${onField ? ' farm-page--field' : ''}`} data-paused={paused || undefined}>
    <header className="farm-header"><h1>{t('nav.farm')}</h1>
      {me && <div className="farm-wallet"><WalletCoins coins={me.coins} effect={effect} label={n => t('farm.coins', { n })} /><span>{t('farm.level', { n: me.level })}</span><span key={me.warehouse_count} className={effect?.action === 'harvest' ? 'farm-bump' : undefined}>{t('farm.capacity', { n: me.warehouse_count, cap: me.warehouse_cap })}</span>
        <button type="button" className="farm-sound" aria-pressed={soundOn} aria-label={t(soundOn ? 'farm.sound.on' : 'farm.sound.off')} title={t(soundOn ? 'farm.sound.on' : 'farm.sound.off')} onClick={toggleSound}>{soundOn ? <Volume2 size={18} aria-hidden="true" /> : <VolumeX size={18} aria-hidden="true" />}</button></div>}
    </header>
    <TabBar name="farm-tab" label={t('nav.farm')} disabled={busy} className={effect?.action === 'harvest' ? 'farm-tabs--catch' : ''}
      tabs={TABS.map(key => ({ key, label: t(`farm.tabs.${key}`) }))} value={view}
      onChange={key => { goTab(key); setNotice(''); setBatch(null) }} />
    <div className="farm-notice" role="status" aria-live="polite">{notice}</div>
    <FarmEffects effect={effect} />
    <HarvestFlight effect={effect} />
    <Celebration celebration={celebration} />
    <div className="visually-hidden" role="status" aria-live="polite">{celebrationText}</div>
    {step && step !== 'complete' && <TutorialOverlay step={step} tab={view} countdown={fmtDuration(secondsLeft(tutorialPlot?.ready_at, now))} busy={busy} onNext={nextTutorial} onSkip={skipTutorial} />}
    {!me ? unavailable('me') : <div className="farm-panel" aria-busy={busy}>
      {/* One scene for both: going to a friend changes what stands on the land, and the drawer's button stays where it is. */}
      {onField && <section>
        {visiting ? <FriendHead farm={farm} name={remarks[visiting]} block={thief?.block} onHome={() => goTab('my')} /> : <h2 className="visually-hidden">{t('farm.tabs.my')}</h2>}
        <FarmScene now={now} orchard={pits.length > 0}>
          {!visiting ? <PlotGrid effect={effect} highlightSlot={step === 'plant' || step === 'harvest' ? tutorialPlot?.slot : null} plots={me.plots || []} now={now} busy={busy || !data.shop}
            menuSlot={menuPlot ? menuSlot : null} pendingSlot={pendingSlot} bubbles={bubbles} onOpen={openMenu} locked={Math.max(0, MAX_PLOTS - fieldPlots(me.plots).length)} onLocked={() => goShop('plot')}
            pits={pits} onLockedPit={pit => setNotice(t('farm.pit.lockedNotice', { level: pit.level, crop: pit.crops.map(crop => t(`farm.crop.${crop}`)).join(' / ') }))} />
            : farm ? <FriendPlots key={visiting} farm={farm} pits={pits} now={now} busy={busy} />
            // Wild land of the same size, so nothing around the scene moves while the farm loads.
            : <div className="farm-visit-wait"><PlotGrid visitor plots={[]} now={now} pits={pits} locked={MAX_PLOTS} /><div>{unavailable('visitor')}</div></div>}
          <FriendDrawer friends={friends} error={failures.friends} current={visiting} disabled={busy} status={friend => friend.steal_count > 0 && t('farm.canSteal', { n: friend.steal_count })}
            onOpen={() => { setFailures(prev => ({ ...prev, friends: '' })); read('friends') }} onVisit={visit} onHome={() => goTab('my')} />
        </FarmScene>
        {visiting ? <div className="farm-bar farm-bar--visit">{farm && <StealAll {...thief} cap={farm.steal_cap} note="farm-steal-note" busy={busy} result={batchOf('steal_all')} onSteal={() => act('steal_all', { owner: visiting })} onSell={goWarehouse} />}</div>
          : <div className="farm-bar">
            <HarvestAll count={ripePlots(me.plots, now).length} busy={busy} result={batchOf('harvest_all')} free={me.warehouse_cap - me.warehouse_count} onHarvest={() => act('harvest_all', {})} onSell={goWarehouse} />
            <p className="farm-hint farm-scene-note">{t('farm.fertilizerOwned', { n: me.items?.fertilizer })}</p>
          </div>}
        {!visiting && failures.shop && unavailable('shop')}
      </section>}
      {view === 'shop' && (data.shop ? <ShopPanel shop={data.shop} me={me} busy={busy} result={buyResult} onBuy={body => act('buy', body)} /> : unavailable('shop'))}
      {view === 'warehouse' && (data.warehouse ? <WarehousePanel warehouse={data.warehouse} day={me.today} busy={busy} notice={notice} onPrepare={() => setNotice('')} onSell={items => act('sell', { items })} /> : unavailable('warehouse'))}
      {view === 'prices' && (data.prices ? <PriceBoard board={data.prices} /> : unavailable('prices'))}
      {view === 'log' && (data.log ? <FarmLog events={data.log.events || []} now={now} /> : unavailable('log'))}
    </div>}
    {menuPlot && data.shop && <PlotMenu plot={menuPlot} me={me} crops={crops} now={now} busy={busy} error={menuError} lastCrop={lastCrops[menuSlot]} notice={effect && effect.slot === menuSlot ? effect.text : null}
      guide={step === 'plant' ? 'plant' : step === 'harvest' && tutorialPlot?.slot === menuSlot ? 'harvest' : null}
      onPlant={crop => act('plant', { slot: menuSlot, crop })} onHarvest={() => act('harvest', { slot: menuSlot })}
      onUproot={crop_seq => act('uproot', { slot: menuSlot, crop_seq })} onFertilize={() => act('use_item', { item_type: 'fertilizer', slot: menuSlot })}
      onUpgrade={soil => act('upgrade_plot', { slot: menuSlot, soil })} onGoWarehouse={goWarehouse} onClose={() => { setMenuSlot(null); setMenuError(null) }} />}
  </div>
}
