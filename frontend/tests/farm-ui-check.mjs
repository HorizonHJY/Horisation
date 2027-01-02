// Full Chromium: 390/1440 x en/zh x light/dark; all API responses mocked.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { translate } from '../src/i18n/dict.js'
import { ensureServer, launchBrowser, loadPlaywright, mockApi, quietInit } from './smoke-lib.mjs'

if (!process.env.CHROME_PATH || /headless.shell/i.test(process.env.CHROME_PATH)) throw new Error('Set CHROME_PATH to full Chromium')
const out = process.env.SHOT_DIR || fileURLToPath(new URL('../../Doc/fix-shots/20261224-farm-scene-art/', import.meta.url))
await fs.mkdir(out, { recursive: true })
const server = await ensureServer({ port: 5204 })
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const reports = [], layoutReports = [], tutorialReports = [], menuReports = []
const FRIEND = 'hidden_friend_handle', NAMELESS = 'hidden_nameless_handle'
const iso = offset => new Date(Date.now() + offset).toISOString()
const plot = (slot, crop = null, state = 'empty', extra = {}) => ({ slot, crop, state, planted_at: iso(-3600000), ready_at: crop ? iso(state === 'ripe' ? -3600000 : 3600000) : null, wither_at: crop ? iso(170000000) : null, yield_total: 10, yield_left: 10, crop_seq: 1, fertilizer_used: 0, protected_until: iso(-1800000), ...extra })
const SOILS = [[0,0,100],[2500,1,100],[8000,2,90],[25000,3,80]].map(([price,bonus,hours_pct])=>({price,bonus,hours_pct}))
const cropRows = [ // farm_config.py
  ['carrot','veg',1,0,0,null], ['wheat','grain',2,1,50,null], ['soybean','oil',4,10,150,null], ['corn','grain',8,26,400,null],
  ['rapeseed','oil',12,28,800,null], ['sunflower','cash',16,36,1500,null], ['cotton','cash',24,62,3000,null],
  ['strawberry','fruit',3,5,null,2], ['watermelon','fruit',6,17,null,3], ['grape','fruit',10,30,null,4], ['mango','fruit',20,50,null,5], ['durian','fruit',48,500,null,6],
]
async function setup(context, lang, tutorial = false, role = 'horizon') {
  await mockApi(context, { user: { username: 'hidden_owner', display_name: 'Reader', role, lang } })
  const crops = cropRows.map(([slug,category,hours,seed,unlock_price,unlock_level], i) => ({ slug, category, hours, seed, unlock_price, unlock_level, yield: slug === 'carrot' ? 7 : 10, base_price: i+1, today_price: i+1, is_hot: slug === 'wheat', unlocked: slug !== 'rapeseed', planted_now: ['carrot','sunflower','durian'].includes(slug) ? 1 : 0, limit: null, tree: ['mango','durian'].includes(slug) }))
  const me = { plots: [plot(0), plot(1,'wheat','growing', { ready_at: iso(2300) }), plot(2,'carrot','ripe'), plot(3,'sunflower','ripe',{ protected_until: iso(1800000) }), plot(4,'durian','ripe',{ wither_at:null, durian:{ fruits_taken:2, next_fruit_at:iso(-3600000), cycle_ready:true } }), plot(5,'soybean','growing')], coins:5000, level:6, soils:SOILS, warehouse_count:23, warehouse_cap:200, unlocked:crops.filter(c=>c.unlocked).map(c=>c.slug), free_seeds:{durian:0}, items:{fertilizer:2}, steals_today:0, steal_cap:10, today:'2026-12-19' }
  let stock = [{crop:'carrot',quantity:10,today_price:1,is_hot:false},{crop:'wheat',quantity:8,today_price:2,is_hot:true},{crop:'grape',quantity:5,today_price:10,is_hot:false}]
  if (tutorial) {
    Object.assign(me, { plots: Array.from({length:6}, (_,slot)=>plot(slot,null,'empty',{crop_seq:0})), coins:0, level:1, warehouse_count:0, unlocked:['carrot'], items:{fertilizer:0} })
    stock = []
    crops.forEach(c=>{ c.planted_now=0; c.unlocked=c.slug==='carrot' })
  }
  const visitor = { owner:{username:FRIEND,display_name:'Friend Name'}, plots: [plot(0,'carrot','ripe',{stealable:true,stolen_by_me:false,yield_left:987654,yield_total:987654}),plot(1,'wheat','ripe',{stealable:false,stolen_by_me:false,protected_until:iso(1800000)}),plot(2,'corn','ripe',{stealable:false,stolen_by_me:true}),plot(3),plot(4,'durian','ripe',{stealable:true,wither_at:null,durian:{fruits_taken:1,next_fruit_at:iso(-3600000),cycle_ready:true}}),plot(5,'soybean','growing',{helpable:true})], steals_today:0,steal_cap:10 }
  const requests = [], expectedFailures = new Set()
  let logEvents = [{id:3,day:me.today,actor:FRIEND,actor_display:'Friend Name',kind:'steal',amount:5,crops:[{crop:'carrot',n:3},{crop:'wheat',n:2}],created_at:iso(-3600000)},{id:2,day:me.today,actor:NAMELESS,actor_display:null,kind:'help',amount:4,crops:[],created_at:iso(-7200000)},{id:1,day:'2026-12-18',actor:FRIEND,actor_display:'Friend Name',kind:'steal',amount:1,crops:[{crop:'corn',n:1}],created_at:iso(-90000000)}]
  if (tutorial) logEvents = []
  else logEvents.push({id:0,day:'2026-12-17',actor:'hidden_owner',kind:'market_click',amount:0,crops:[],created_at:iso(-180000000)})
  let failHarvest = false, ready = false, denied = false, failPlant = !tutorial, failSell = true, tutorialReady = false, failPrices = false
  await context.route('**/api/farm/**', async route => {
    const req = route.request(), endpoint = new URL(req.url()).pathname.slice('/api/farm/'.length), body = req.postData() ? req.postDataJSON() : null
    requests.push({ endpoint, method:req.method(), body })
    const reply = (data,status=200) => {
      if (status >= 400) expectedFailures.add(new URL(req.url()).pathname)
      return route.fulfill({status,contentType:'application/json',body:JSON.stringify({ok:true,...data})})
    }
    if (req.method() === 'GET') {
      if (endpoint === 'me') { if (tutorialReady && me.plots[0].crop) me.plots[0].state='ripe'; if (ready) me.plots[1] = {...me.plots[1],state:'ripe'}; return reply(me) }
      if (endpoint === 'shop') return reply({categories:['veg','grain','oil','cash','fruit','items'].map(key=>({key,items:key === 'items' ? [{slug:'fertilizer',category:'items',price:20,minutes:60},{slug:'plot',category:'items',next_slot:me.plots.length,price:100}] : crops.filter(c=>c.category===key)})),prices_day:me.today})
      if (endpoint === 'prices' && failPrices) { failPrices=false; return reply({ok:false,error:'Prices unavailable'},503) }
      if (endpoint === 'prices') return reply({day:me.today,items:crops.map((c,i)=>({slug:c.slug,category:c.category,price:i+1,prev_price:i===0?1:i===1?1:i+2,is_hot:c.is_hot}))})
      if (endpoint === 'warehouse') return reply({items:stock,total:me.warehouse_count,cap:me.warehouse_cap})
      if (endpoint === 'friends') return reply({friends:[{username:FRIEND,display_name:'Friend Name',steal_count:1},{username:NAMELESS,display_name:null,steal_count:0}]})
      if (endpoint.startsWith('u/') && denied) return reply({ok:false,code:'FARM_NOT_VISIBLE'},404)
      if (endpoint.startsWith('u/')) return reply({...visitor,owner:endpoint.endsWith(NAMELESS)?{username:NAMELESS,display_name:''}:visitor.owner})
      if (endpoint === 'log') return reply({today:me.today,events:logEvents.filter(e=>e.id>=Number(new URL(req.url()).searchParams.get('since')||0)+(new URL(req.url()).searchParams.has('since')?1:0))})
    }
    await new Promise(r=>setTimeout(r,160))
    if (endpoint === 'plant' && failPlant) { failPlant=false; return reply({ok:false,code:'PIT_WRONG_CROP'},400) }
    if (endpoint === 'plant') { const at=me.plots.findIndex(p=>p.slot===body.slot); me.plots[at]={...plot(body.slot,body.crop,'growing',tutorial?{planted_at:iso(0),ready_at:iso(60000),seconds_to_ready:60}:{}),...(me.plots[at].kind?{kind:me.plots[at].kind}:{})}; crops.find(c=>c.slug===body.crop).planted_now++; return reply({...me,planted:me.plots[at]}) }
    if (endpoint === 'plant_all') {
      const empty=me.plots.filter(p=>!p.crop&&!p.kind),sown=empty.slice(0,me.coins)   // wheat, one coin a plot
      if (!sown.length) return reply({ok:false,...(empty.length?{code:'INSUFFICIENT_COINS',params:{need:1,have:0}}:{code:'PLOT_NOT_EMPTY'})},empty.length?402:400)
      for (const p of sown) me.plots[me.plots.indexOf(p)]=plot(p.slot,'wheat','growing',{planted_at:iso(0),ready_at:iso(7200000),soil:p.soil})
      me.coins-=sown.length
      return reply({...me,crop:'wheat',planted:sown.map(p=>p.slot),cost:sown.length,skipped:empty.slice(sown.length).map(p=>({slot:p.slot,code:'INSUFFICIENT_COINS'}))})
    }
    if (endpoint === 'upgrade_plot') {
      const current=me.plots[body.slot],level=(current.soil||0)+1
      if (level!==body.soil+1) return reply({ok:false,code:'PLOT_CHANGED'},409)
      me.coins-=SOILS[level].price; me.plots[body.slot]={...current,soil:level}
      return reply({...me,upgraded:{slot:body.slot,soil:level},cost:SOILS[level].price})
    }
    if (endpoint === 'uproot') {
      const current=me.plots[body.slot]
      if (!current.crop) return reply({ok:false,code:'PLOT_EMPTY'},400)
      if (current.crop_seq!==body.crop_seq) return reply({ok:false,code:'PLOT_CHANGED'},409)
      const crop=current.crop; crops.find(c=>c.slug===crop).planted_now--; me.plots[body.slot]=plot(body.slot)
      return reply({...me,uprooted:{slot:body.slot,crop}})
    }
    if (endpoint === 'harvest') {
      if (failHarvest) return reply({ok:false,code:'WAREHOUSE_FULL',params:{space:0}},409)
      const crop=me.plots[body.slot].crop; if(tutorial)me.level=2; if(tutorial)stock=[{crop,quantity:10,today_price:1,is_hot:false}]; me.plots[body.slot]=plot(body.slot); me.warehouse_count+=10
      return reply({...me,gained:10,crop,farm_xp_awarded:true,xp_delta:5})
    }
    if (endpoint === 'steal_all' && denied) return reply({ok:false,code:'FARM_NOT_VISIBLE'},404)
    if (endpoint === 'steal_all') {
      const stolen=visitor.plots.filter(p=>p.stealable).map(p=>({slot:p.slot,crop:p.crop,gained:1}))
      visitor.plots.forEach(p=>{if(p.stealable){p.stealable=false;p.stolen_by_me=true}});visitor.steals_today+=stolen.length;me.steals_today=visitor.steals_today;me.warehouse_count+=stolen.length
      return reply({stolen,skipped:[{slot:1,code:'PROTECTED'},{slot:2,code:'ALREADY_STOLEN'}],gained:stolen.length,steals_today:me.steals_today,warehouse_count:me.warehouse_count,farm_xp_awarded:false,xp_delta:0})
    }
    if (endpoint === 'help') {
      const helped=visitor.plots.filter(p=>p.helpable).map(p=>p.slot)
      visitor.plots.forEach(p=>{p.helpable=false})
      return reply({helped,percent:6})
    }
    if (endpoint === 'sell' && failSell) { failSell=false; return reply({ok:false,code:'NOT_ENOUGH_STOCK',params:{crop:'carrot',have:0}},400) }
    if (endpoint === 'sell') { const coins=stock.reduce((sum,i)=>sum+i.quantity*i.today_price,0);stock=[];me.warehouse_count=0;me.coins+=coins;return reply({...me,coins_gained:coins,sold:body.items}) }
    if (endpoint === 'use_item') { me.items.fertilizer--;me.plots[body.slot].fertilizer_used=1;return reply({...me,new_ready_at:me.plots[body.slot].ready_at}) }
    if (endpoint === 'buy') {
      assert.match(body.token||'',/^[0-9a-f]{32}$/,'every purchase carries its number')
      if (body.item_type === 'plot') { me.plots.push(plot(me.plots.length));me.coins-=100 }
      if (body.item_type === 'fertilizer') { me.items.fertilizer++;me.coins-=20 }
      if (body.item_type === 'unlock') { me.unlocked.push(body.crop);crops.find(c=>c.slug===body.crop).unlocked=true;me.coins-=800 }
      return reply({...me,bought:body,cost:20})
    }
    throw new Error(`Unhandled farm mock: ${req.method()} ${endpoint}`)
  })
  return {requests,expectedFailures,failPrices:()=>{failPrices=true},setPricesDay:day=>{me.today=day},setTutorialReady:()=>{tutorialReady=true},deny:()=>{denied=true},restock:()=>{Object.assign(visitor.plots[4],{stealable:true,stolen_by_me:false})},setReady:()=>{ready=true},failHarvest:()=>{failHarvest=true},setCoins:n=>{me.coins=n},noPlantFailure:()=>{failPlant=false},unlockAll:()=>{crops.forEach(c=>{c.unlocked=true});me.unlocked=crops.map(c=>c.slug)},setPlot:(slot,value)=>{me.plots[slot]=value},addTheft:()=>{logEvents=[{id:9,day:me.today,actor:FRIEND,actor_display:'Friend Name',kind:'steal',amount:1,crops:[{crop:'soybean',n:1}],created_at:iso(0)},...logEvents]},setPits:()=>{me.tree_pits=[{slot:12,level:5,crops:['mango'],unlocked:true},{slot:13,level:6,crops:['durian'],unlocked:false}];me.plots=me.plots.filter(p=>p.slot<12).map(p=>p.crop==='durian'?plot(p.slot):p).concat({...plot(12),kind:'tree'})},setTwelve:()=>{while(me.plots.length<12)me.plots.push(plot(me.plots.length));me.plots[11]=plot(11,null,'withered_cleared')}}
}
async function layout(page,label) {
  // Measure settled colors after shared button enable/disable transitions.
  await page.evaluate(async () => {
    const animations = document.getAnimations().filter(animation => animation instanceof CSSTransition || animation.effect?.target?.closest?.('[role="dialog"]'))
    await Promise.all(animations.filter(animation => animation.effect?.getComputedTiming().iterations !== Infinity).map(animation => animation.finished.catch(() => {})))
  })
  const text=(await page.locator('.farm-page, .farm-menu').allTextContents()).join('\n')
  const visibleText = (await page.locator('.farm-page, [role="dialog"]').allInnerTexts()).join('\n')
  assert.doesNotMatch(visibleText, /\{\w+\}/, `${label}: unresolved visible placeholder`)
  for(const hidden of [FRIEND,NAMELESS,'hidden_owner','987654']) assert.ok(!text.includes(hidden), `${label}: private field leak ${hidden}`)
  const result=await page.evaluate(()=>{
    const rgb=c=>{const n=c.match(/[\d.]+/g)?.map(Number)||[0,0,0];return [...n.slice(0,3).map(v=>c.startsWith('color(srgb')?v*255:v),n[3]??1]}
    const blend=(a,b)=>[...a.slice(0,3).map((v,i)=>v*a[3]+b[i]*(1-a[3])),1]
    const lum=c=>c.slice(0,3).map(v=>v/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4).reduce((s,v,i)=>s+v*[.2126,.7152,.0722][i],0)
    const ratio=el=>{const chain=[];for(let n=el;n;n=n.parentElement)chain.unshift(n);const bg=chain.reduce((b,n)=>blend(rgb(getComputedStyle(n).backgroundColor),b),[255,255,255,1]);const fg=blend(rgb(getComputedStyle(el).color),bg);return(Math.max(lum(fg),lum(bg))+.05)/(Math.min(lum(fg),lum(bg))+.05)}
    const nodes=[...document.querySelectorAll('.farm-ui h1,.farm-ui h2,.farm-ui h3,.farm-ui button,.farm-ui p,.farm-ui span,.farm-ui small,.farm-ui time,.farm-ui label,.farm-ui strong,.farm-prices caption,.farm-prices th,.farm-prices td,[role="dialog"] button,[role="dialog"] .modal-title,[role="dialog"] .modal-body p')].filter(e=>e.getClientRects().length&&e.textContent.trim()&&!e.closest('svg'))
    return {root:!!document.querySelector('#root')?.textContent.trim(),overflow:document.documentElement.scrollWidth>innerWidth+1,clipped:[...document.querySelectorAll('.farm-plot:not(.farm-land),.farm-row,.farm-row-copy,.farm-prices th,.farm-prices td')].filter(e=>e.scrollWidth>e.clientWidth+1).map(e=>e.className),dialogButtons:[...document.querySelectorAll('[role="dialog"] .modal-footer button')].filter(e=>e.getClientRects().length).map(e=>({text:e.textContent.trim(),ratio:+ratio(e).toFixed(2),color:getComputedStyle(e).color,background:getComputedStyle(e).backgroundColor})),lowContrast:nodes.map(e=>({text:e.textContent.trim().slice(0,70),ratio:+ratio(e).toFixed(2)})).filter(e=>e.ratio<4.5),minContrast:Math.min(...nodes.map(ratio))}
  })
  assert.ok(result.root&&!result.overflow,`${label}: root/overflow ${JSON.stringify(result)}`)
  assert.deepEqual(result.clipped,[],`${label}: clipped cards`)
  assert.deepEqual(result.lowContrast,[],`${label}: contrast`)
  for (const button of result.dialogButtons) assert.ok(button.ratio >= 4.5, `${label}: dialog button ${button.text} contrast ${button.ratio}`)
  layoutReports.push({ label, ...result, minContrast: +result.minContrast.toFixed(2) })
  return result
}
// Every menu control is on screen, below the top bar, at least 44px, and 6px apart.
async function menuGeometry(page, label, expectSeeds) {
  const g = await page.evaluate(() => {
    const box = e => { const r = e.getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height, r: r.right, b: r.bottom } }
    const buttons = [...document.querySelectorAll('.farm-menu .farm-menu-btn')].map(e => ({ ...box(e), id: e.dataset.seed || e.dataset.tool, inRow: !!e.closest('.farm-menu-row') }))
    return { buttons, mode: document.querySelector('.farm-menu').dataset.mode, centre: box(document.querySelector('.farm-menu-centre')), caption: box(document.querySelector('.farm-menu-caption')),
      spot: document.querySelector('.farm-menu .farm-ring') ? box(document.querySelector('.farm-menu .farm-ring')) : null, tile: document.querySelector('.farm-land--active .farm-ring') ? box(document.querySelector('.farm-land--active .farm-ring')) : null, rings: document.querySelectorAll('.farm-menu .farm-ring').length, bar: document.querySelector('.topbar')?.getBoundingClientRect().bottom || 0, width: innerWidth, height: innerHeight,
      row: document.querySelector('.farm-menu-row') ? (e => ({ scroll: e.scrollWidth, client: e.clientWidth, ...box(e) }))(document.querySelector('.farm-menu-row')) : null }
  })
  // One highlight: the ring the menu draws lies exactly on the ring of the tile itself.
  assert.equal(g.rings, 1, `${label}: one ring in the menu`)
  assert.ok(g.spot && g.tile, `${label}: the tile and the menu both draw the ring`)
  for (const side of ['x', 'y', 'w', 'h']) assert.ok(Math.abs(g.spot[side] - g.tile[side]) <= .5, `${label}: menu ring ${side} ${g.spot[side]} is the tile's ${g.tile[side]}`)
  // The ring is only drawn: a tap on the open tile beside the buttons still reaches the backdrop and closes the menu.
  assert.equal(await page.evaluate(() => getComputedStyle(document.querySelector('.farm-menu .farm-ring')).pointerEvents), 'none', `${label}: the menu's ring takes no taps`)
  const seeds = g.buttons.filter(b => !['shovel', 'close', 'hand', 'fertilizer'].includes(b.id))
  if (expectSeeds != null) assert.equal(seeds.length, expectSeeds, `${label}: seed count`)
  for (const part of [...g.buttons.filter(b => !b.inRow), g.centre, g.caption, ...(g.row ? [g.row] : [])]) {
    assert.ok(part.x >= -0.5 && part.r <= g.width + 0.5 && part.y >= g.bar - 0.5 && part.b <= g.height + 0.5, `${label}: off screen ${JSON.stringify(part)} in ${g.width}x${g.height} below ${g.bar}`)
  }
  for (const b of g.buttons) assert.ok(b.w >= 44 && b.h >= 44, `${label}: ${b.id} is ${b.w}x${b.h}`)
  const free = g.buttons.filter(b => !b.inRow)
  let minGap = Infinity
  for (let i = 0; i < free.length; i++) for (let j = i + 1; j < free.length; j++) {
    minGap = Math.min(minGap, Math.hypot(free[i].x - free[j].x, free[i].y - free[j].y) - (free[i].w + free[j].w) / 2)
  }
  if (free.length > 1) assert.ok(minGap >= 5.5, `${label}: buttons ${minGap.toFixed(1)}px apart`)
  for (const b of free) assert.ok(Math.hypot(b.x + b.w / 2 - g.centre.x - g.centre.w / 2, b.y + b.h / 2 - g.centre.y - g.centre.h / 2) >= (b.w + g.centre.w) / 2 + 3, `${label}: ${b.id} overlaps the centre`)
  if (g.row) { const tools = free.filter(b => b.y < g.row.b && b.b > g.row.y); assert.deepEqual(tools.map(b => b.id), [], `${label}: scroll row overlaps tools`) }
  menuReports.push({ label, mode: g.mode, seeds: seeds.length, minGap: Number.isFinite(minGap) ? +minGap.toFixed(1) : null, viewport: `${g.width}x${g.height}` })
  return g
}
const menu = page => page.getByRole('dialog')
const tool = (page, name) => page.locator(`.farm-menu [data-tool="${name}"]`)
// A plot is its diamond: crops take no taps. Tap where the plot answers; the free square must be 24px on a phone, 16px for a mouse.
const plotSpot = (page, selector) => page.evaluate(selector => {
  const pad = innerWidth < 1024 ? 12 : 8, land = document.querySelector(selector), r = land.getBoundingClientRect()
  const mine = (x, y) => land.contains(document.elementFromPoint(x, y))
  let best = null
  for (let y = r.top + pad; y <= r.bottom - pad; y += 4) for (let x = r.left + pad; x <= r.right - pad; x += 4) {
    if (![[0, 0], [-pad, -pad], [pad, -pad], [-pad, pad], [pad, pad]].every(([a, b]) => mine(x + a, y + b))) continue
    const d = Math.hypot(x - (r.left + r.right) / 2, y - (r.top + r.bottom) / 2)
    if (!best || d < best.d) best = { x, y, d }
  }
  return best
}, selector)
const tapPlot = async (page, selector) => {
  await page.locator(selector).scrollIntoViewIfNeeded()
  const spot = await plotSpot(page, selector)
  assert.ok(spot, `${selector}: no free spot to tap`)
  await page.mouse.click(spot.x, spot.y)
}
const openPlot = async (page, slot) => { await tapPlot(page, `.farm-land[data-slot="${slot}"]`); await menu(page).waitFor(); await page.locator('.farm-menu--placed').waitFor({state:'attached'}) }
const closeMenu = async page => { await tool(page, 'close').click(); await menu(page).waitFor({ state: 'detached' }) }
async function assertWallet(page, label) {
  const snapshot = await page.locator('.farm-wallet').ariaSnapshot()
  assert.equal(snapshot.split(label).length, 2, `Actual balance appears once in accessibility tree: ${snapshot}`)
}
async function run(lang,width,theme) {
  const tag=`${lang}-${width}-${theme}`,D=lang==='zh'?zh:en,T=D.farm,t=(key,vars)=>translate(lang,key,vars)
  const context=await browser.newContext({viewport:{width,height:width===390?844:1000},reducedMotion:'reduce'})
  try {
    const mock=await setup(context,lang)
    const page=await context.newPage(),errors=[]
    page.on('pageerror',e=>errors.push(String(e)))
    // Only deliberately injected contract errors may emit an HTTP console line.
    page.on('console',m=>{if(m.type()==='error'&&!(/Failed to load resource/.test(m.text())&&mock.expectedFailures.has(new URL(m.location().url || 'http://local').pathname)))errors.push(m.text())})
    await quietInit(page,lang)
    await page.addInitScript(theme=>localStorage.setItem('theme',theme),theme)
    await page.addInitScript(()=>localStorage.setItem('farm.stolenSeen.v1:hidden_owner','0'))
    await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
    await page.locator('.farm-land').first().waitFor()
    await assertWallet(page, T.coins.replace('{n}', '5000'))
    assert.equal(await page.locator('.farm-land:not(.farm-land--locked)').count(),6)
    assert.equal(await page.locator('.farm-land--locked').count(),6,'every plot not bought yet is drawn as locked ground')
    assert.equal(await page.locator('.farm-props').count(),0,'no scarecrow and no well')
    assert.equal(await page.locator('.farm-eyebrow').count(),0,'the tagline is gone')
    // One field: beds touch their neighbours, and the backdrop is a drawing with a barn and a fence.
    assert.deepEqual(await page.evaluate(()=>{const r=n=>document.querySelector(`.farm-land[data-slot="${n}"]`).getBoundingClientRect();const a=r(0),b=r(1);return [Math.abs(b.left-a.left-a.width/2)<1&&Math.abs(b.top-a.top-a.height/2)<1,!!document.querySelector('.farm-backdrop .farm-fence-art')]}),[true,true],`${tag}: tiles sit edge to edge on the isometric grid and the backdrop is drawn`)
    if(width===390){const top=(await page.locator('.farm-land[data-slot="0"]').boundingBox()).y;assert.ok(top<=(lang==='zh'?360:384),`${tag}: the field starts in the upper half of a phone screen, not at ${top}`)}
    assert.equal(await page.locator('.farm-grid').evaluate(e=>getComputedStyle(e).getPropertyValue('--cols').trim()),width===390?'3':'4')
    // Tiles keep their diamond (--tilt) without aspect-ratio (Safari 14).
    assert.deepEqual(await page.locator('.farm-land').first().evaluate(el=>{el.style.aspectRatio='auto';const r=el.getBoundingClientRect();el.style.aspectRatio='';return Math.abs(r.width*getComputedStyle(el).getPropertyValue('--tilt')-r.height)<1&&r.height>=44}),true,`${tag}: plot keeps its height without aspect-ratio`)
    assert.deepEqual((await page.locator('.farm-land .farm-plot-tap').allInnerTexts()).filter(text=>text.trim()),[],`${tag}: plots show no text at rest`)
    assert.equal(await page.locator('.farm-land[data-slot="2"] .farm-plot-tap').getAttribute('aria-label'),[T.plot.replace('{n}','3'),T.crop.carrot,T.state.ripe].join(' · '))
    assert.equal(await page.locator('.farm-land[data-slot="5"] .farm-plot-tap').getAttribute('aria-label'),[T.plot.replace('{n}','6'),T.crop.soybean,T.stage.growing].join(' · '))
    // What friends did since the stored mark is told once, in one notice, by display name only.
    const told=[t('farm.news.steal',{who:'Friend Name',count:6}),t('farm.news.help',{who:D.common.member,count:4})].join(' · ')
    await page.waitForFunction(text=>document.querySelector('.farm-notice').textContent===text,told)
    assert.equal(await page.evaluate(()=>localStorage.getItem('farm.stolenSeen.v1:hidden_owner')),'3')
    const sound = page.locator('.farm-sound')
    assert.equal(await sound.getAttribute('aria-pressed'),'true','sound is on by default')
    await sound.click()
    assert.equal(await sound.getAttribute('aria-pressed'),'false')
    assert.equal(await page.evaluate(()=>localStorage.getItem('farm.sound.v1')),'off')
    await sound.click()
    assert.equal(await page.evaluate(()=>localStorage.getItem('farm.sound.v1')),'on')
    const tabColors = await page.locator('.farm-ui > .radio-inputs').evaluate(el => ({
      active: getComputedStyle(el.querySelector('input:checked + .name')).backgroundColor,
      inactive: getComputedStyle(el.querySelector('input:not(:checked) + .name')).backgroundColor,
    }))
    assert.notEqual(tabColors.active, tabColors.inactive, `${tag}: shared exclusions preserve active-tab styling`)
    const shot=async suffix=>page.screenshot({path:path.join(out,`${tag}-${suffix}.png`),fullPage:true})
    await layout(page,tag)
    await shot('my')
    const tab=async key=>{
      await page.locator(`[data-tab="${key}"]`).click()
      assert.equal(await page.locator('.farm-notice').innerText(), '', `${tag}: tab switch clears stale notice`)
    }
    const settled=()=>page.waitForFunction(()=>document.querySelector('.farm-panel')?.getAttribute('aria-busy')==='false')
    // A local zero is not ripe: the menu offers only the close button.
    await page.waitForFunction(label=>document.querySelector('[data-slot="1"] .farm-plot-tap')?.getAttribute('aria-label').includes(label),T.state.checking)
    await openPlot(page,1)
    await page.waitForFunction(label=>document.querySelector('.farm-menu-centre')?.innerText.trim()===label,T.menu.checking)
    for (const name of ['shovel','hand']) assert.equal(await tool(page,name).getAttribute('aria-disabled'),'true',`${tag}: ${name} off while checking`)
    assert.equal(await tool(page,'close').getAttribute('aria-disabled'),null)
    await tool(page,'hand').click({force:true}); await tool(page,'shovel').click({force:true})
    assert.equal(mock.requests.filter(r=>['harvest','uproot'].includes(r.endpoint)).length,0,'disabled tools send nothing')
    await page.keyboard.press('Escape'); await menu(page).waitFor({state:'detached'})
    assert.equal(await page.locator('.farm-land[data-slot="1"] .farm-plot-tap').evaluate(el=>el===document.activeElement),true,`${tag}: focus returns to the plot`)
    const before=mock.requests.filter(r=>r.endpoint==='me').length
    mock.setReady()
    await page.evaluate(()=>window.__hzFakeSocket.receive('farm_stolen',{count:1}))
    await page.locator('.farm-land[data-slot="1"][data-state="ripe"]').waitFor()
    assert.ok(mock.requests.filter(r=>r.endpoint==='me').length>before)
    if (width===1440) {
      await page.locator('.farm-land[data-slot="5"]').hover()
      const tip=page.locator('.farm-land[data-slot="5"] .farm-plot-tip')
      await tip.waitFor()
      assert.match(await tip.innerText(),new RegExp(T.detail.toRipe.replace('{time}','\\d+:\\d\\d:\\d\\d')))
      await layout(page,tag+'-hover');await shot('hover')
      await page.mouse.move(2,2)
      await tip.waitFor({state:'hidden'})
      // Keyboard: Tab onto the plot shows the same tip; a tap that returns focus from the menu does not.
      await page.locator('.farm-land[data-slot="4"] .farm-plot-tap').focus();await page.keyboard.press('Tab')
      await tip.waitFor()
      await page.keyboard.press('Enter');await menu(page).waitFor();await page.keyboard.press('Escape');await menu(page).waitFor({state:'detached'})
      assert.equal(await page.evaluate(()=>document.activeElement?.closest('.farm-land')?.dataset.slot),'5','Escape gives focus back to the plot')
      await page.locator('.farm-land[data-slot="5"] .farm-plot-tap').evaluate(el=>el.blur())
    }
    // Empty plot, top-left: seeds on the upper half, shovel and hand greyed, one tap plants.
    await openPlot(page,0)
    await menuGeometry(page,tag+'-top-left',9)
    await page.waitForFunction(label=>document.querySelector('.farm-menu-centre strong')?.innerText.trim()===label,T.menu.pickSeed)
    for (const name of ['shovel','hand']) assert.equal(await tool(page,name).getAttribute('aria-disabled'),'true')
    assert.equal(await page.locator('.farm-menu [data-tool="fertilizer"]').count(),0)
    assert.equal(await page.locator('.farm-menu-seed[data-seed="carrot"]').getAttribute('aria-label'),T.menu.seedLabel.replace('{crop}',T.crop.carrot).replace('{price}',T.menu.free))
    await layout(page,tag+'-menu-empty');await shot('menu-empty')
    for (const tree of ['mango','durian']) assert.equal(await page.locator(`.farm-menu-seed[data-seed="${tree}"]`).count(),0,'trees are not offered on a field plot')
    await page.locator('.farm-menu-seed[data-seed="carrot"]').click()
    await menu(page).getByRole('alert').filter({hasText:D.errors.PIT_WRONG_CROP}).waitFor();await settled()
    assert.equal(await page.locator('.farm-land[data-slot="0"]').getAttribute('data-state'),'empty','a failed plant leaves the plot as it was')
    await layout(page,tag+'-menu-error')
    await page.locator('.farm-menu-seed[data-seed="carrot"]').evaluate(b=>{b.click();b.click()})
    await menu(page).waitFor({state:'detached'});await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='plant').length,2,'One failed attempt plus one guarded double click')
    assert.equal(await page.locator('.farm-land[data-slot="0"]').getAttribute('data-state'),'growing')
    // Ripe: the hand is live and focused; after the harvest the same menu turns into the seed ring.
    await openPlot(page,2)
    assert.equal(await tool(page,'hand').getAttribute('aria-disabled'),null)
    await page.waitForFunction(()=>document.activeElement?.dataset.tool==='hand'&&document.activeElement.classList.contains('farm-menu-btn--primary'))
    assert.equal(await tool(page,'shovel').getAttribute('aria-disabled'),'true')
    assert.equal(await page.locator('.farm-menu-seed').count(),0)
    await menuGeometry(page,tag+'-ripe',0)
    await layout(page,tag+'-menu-ripe');await shot('menu-ripe')
    await tool(page,'hand').evaluate(b=>{b.click();b.click()})
    await page.waitForFunction(label=>document.querySelector('.farm-notice')?.textContent.includes(label),T.xp.replace('{n}','5'))
    await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='harvest').length,1)
    await menu(page).waitFor()
    await page.locator('.farm-menu-seed.farm-menu-btn--last[data-seed="carrot"]').waitFor()
    assert.equal(await page.locator('.farm-menu-seed').count(),9,'the menu stays open on the empty plot')
    assert.equal(await page.locator('.farm-flight').count(),0,'reduced motion: no flying fruit')
    assert.ok((await page.locator('.farm-land[data-slot="2"] .farm-fx--plot').innerText()).includes(T.fx.collect.replace('{n}','10').replace('{crop}',T.crop.carrot)))
    await layout(page,tag+'-menu-after-harvest');await shot('menu-after-harvest')
    await closeMenu(page)
    // Growing: fertilizer at twelve o'clock, shovel asks twice, hand greyed.
    await openPlot(page,5)
    assert.equal(await page.locator('.farm-menu-seed').count(),0)
    assert.equal(await tool(page,'hand').getAttribute('aria-disabled'),'true')
    assert.equal(await tool(page,'fertilizer').getAttribute('aria-label'),T.menu.fertilizerLabel.replace('{n}','2'))
    const twelve=await menuGeometry(page,tag+'-growing',0)
    const fert=twelve.buttons.find(b=>b.id==='fertilizer')
    assert.ok(Math.abs(fert.x+fert.w/2-twelve.centre.x-twelve.centre.w/2)<1&&fert.b<twelve.centre.y,`${tag}: fertilizer sits at twelve o'clock`)
    await layout(page,tag+'-menu-growing');await shot('menu-growing')
    // The countdown ticks every second; it must not sit in the live region.
    assert.equal((await menu(page).getByRole('status').innerText()).trim(),'','the live region holds no countdown')
    assert.match(await page.locator('.farm-menu-lines').innerText(),/\d+:\d\d:\d\d/)
    await tool(page,'shovel').click()
    await menu(page).getByRole('alert').filter({hasText:T.menu.uprootConfirm}).waitFor()
    assert.equal(mock.requests.filter(r=>r.endpoint==='uproot').length,0,'the first shovel tap only arms')
    await layout(page,tag+'-menu-uproot');await shot('menu-uproot-confirm')
    if (tag==='en-390-light') {
      await page.waitForFunction(()=>!document.querySelector('.farm-menu-btn--armed'),null,{timeout:4500})
      assert.equal(await menu(page).getByRole('alert').count(),0,'the confirmation lapses after three seconds')
    } else await tool(page,'hand').click({force:true})
    assert.equal(await page.locator('.farm-menu-btn--armed').count(),0)
    await tool(page,'fertilizer').click();await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='use_item').length,1)
    assert.equal(await tool(page,'fertilizer').getAttribute('aria-disabled'),'true')
    await tool(page,'fertilizer').click({force:true})
    await menu(page).getByRole('alert').filter({hasText:T.menu.fertilizerUsed}).waitFor()
    assert.equal(mock.requests.filter(r=>r.endpoint==='use_item').length,1)
    // A double tap only arms: the warning has to be readable before the second tap counts.
    await tool(page,'fertilizer').focus()
    await tool(page,'shovel').evaluate(b=>{b.click();b.click()})
    await page.locator('.farm-menu-btn--armed').waitFor()
    assert.equal(mock.requests.filter(r=>r.endpoint==='uproot').length,0,'a double tap does not dig')
    await page.waitForTimeout(600)
    await tool(page,'shovel').evaluate(b=>{b.click();b.click()});await settled()
    // The fertilizer button had focus and is gone with the crop: focus stays in the menu.
    assert.equal(await page.evaluate(()=>!!document.activeElement?.closest('.farm-menu')),true,'focus stays inside the menu when its control disappears')
    assert.deepEqual(mock.requests.filter(r=>r.endpoint==='uproot').map(r=>r.body),[{slot:5,crop_seq:1}])
    assert.equal(await page.locator('.farm-land[data-slot="5"]').getAttribute('data-state'),'empty')
    assert.equal(await page.locator('.farm-menu-seed').count(),9,'an uprooted plot offers seeds again')
    await closeMenu(page)
    await page.locator('.farm-land--locked .farm-plot-tap').first().click()
    await page.locator('[data-shop-item="plot"] button').waitFor()
    assert.equal(await page.locator('[data-shop-item="plot"] button').evaluate(el=>el===document.activeElement),true,`${tag}: wild ground leads to the plot item`)
    await tab('shop')
    await page.locator('.farm-shop .farm-row').first().waitFor()
    await layout(page,tag+'-shop');await shot('shop')
    await page.locator('.farm-shop .farm-row').filter({hasText:T.crop.rapeseed}).getByRole('button').click();await settled()
    assert.ok((await page.locator('.farm-celebrate').innerText()).includes(T.fx.unlock.replace('{crops}',T.crop.rapeseed)),`${tag}: a new crop gets one cheer`)
    assert.equal(await page.locator('.farm-celebrate').evaluate(el=>getComputedStyle(el).pointerEvents),'none')
    await page.locator('.farm-shop .farm-row').filter({hasText:T.fertilizerInfo.replace('{minutes}','60').replace('{n}','1')}).getByRole('button').click();await settled()
    await page.locator('.farm-shop .farm-row').filter({hasText:T.nextPlot.replace('{n}','7')}).getByRole('button').click();await settled()
    assert.equal(new Set(mock.requests.filter(r=>r.endpoint==='buy').map(r=>r.body.token)).size,3,'three purchases, three numbers')
    assert.equal(mock.requests.filter(r=>r.endpoint==='buy').length,3)
    await tab('prices')
    await page.locator('.farm-prices tbody tr').first().waitFor()
    assert.equal(await page.locator('.farm-prices tbody tr').count(), 12)
    for (const [i, [slug]] of cropRows.entries()) {
      const row = page.locator(`.farm-prices tr[data-crop="${slug}"]`)
      assert.ok((await row.locator('th').innerText()).includes(T.crop[slug]))
      assert.equal(await row.locator('.farm-crop').count(), 1)
      const previous = i === 0 ? 1 : i === 1 ? 1 : i + 2
      assert.deepEqual(await row.locator('td').allTextContents(), [String(i+1), String(previous), i === 0 ? '—' : `${i === 1 ? '↑' : '↓'} ${(Math.abs(i+1-previous)/previous*100).toFixed(1)}%`])
    }
    assert.equal(await page.locator('.farm-prices .farm-badge').innerText(), T.hot)
    assert.equal(await page.locator('.farm-prices caption').innerText(), T.prices.date.replace('{day}', '2026-12-19'))
    await page.locator('.farm-fx--banner').waitFor({state:'detached'})
    await layout(page,tag+'-prices');await shot('prices')
    await tab('warehouse')
    await page.locator('.farm-stock').first().waitFor()
    await layout(page,tag+'-warehouse');await shot('warehouse')
    const quantity = page.locator('.farm-stock').first().locator('input')
    await page.getByRole('button',{name:T.decrease.replace('{crop}',T.crop.carrot),exact:true}).click()
    assert.equal(await quantity.inputValue(),'9')
    await page.getByRole('button',{name:T.increase.replace('{crop}',T.crop.carrot),exact:true}).click()
    assert.equal(await quantity.inputValue(),'10')
    await page.getByRole('button',{name:T.sellAll,exact:true}).click()
    await page.getByRole('dialog').waitFor()
    const close = page.getByRole('dialog').locator('.btn-close')
    assert.ok(await close.isVisible(), `${tag}: visible dialog close control`)
    assert.notEqual(await close.evaluate(el => getComputedStyle(el).backgroundImage), 'none', `${tag}: close icon must not be erased`)
    await layout(page,tag+'-sell-confirm');await shot('sell-confirm')
    assert.equal(mock.requests.filter(r=>r.endpoint==='sell').length,0)
    await page.getByRole('dialog').getByRole('button',{name:T.sellAll,exact:true}).click()
    await page.getByRole('dialog').getByRole('alert').filter({hasText:D.errors.NOT_ENOUGH_STOCK}).waitFor();await settled()
    await layout(page,tag+'-sell-error')
    await page.getByRole('dialog').getByRole('button',{name:T.sellAll,exact:true}).evaluate(b=>{b.click();b.click()})
    await page.getByRole('dialog').waitFor({state:'detached'});await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='sell').length,2,'One failed attempt plus one guarded batch')
    assert.equal(mock.requests.find(r=>r.endpoint==='sell').body.items.length,3)
    await assertWallet(page, T.coins.replace('{n}', '4156'))
    await tab('my')
    const drawer=page.locator('.friend-drawer'), row=page.locator('.friend-drawer li button')
    const openDrawer=async()=>{await page.locator('.friend-drawer-tab').click();await row.first().waitFor()}
    await openDrawer()
    assert.deepEqual((await row.allInnerTexts()).map(x=>x.split('\n').map(x=>x.trim()).filter(Boolean)),[['Friend Name',T.canSteal.replace('{n}','1')],[D.common.member]])
    await layout(page,tag+'-friends');await shot('friends')
    await row.first().click();await drawer.waitFor({state:'detached'})
    await page.locator('.farm-land[data-slot]').first().waitFor()
    // The friend's farm is the owner's own field: same scene and land, two buttons, nothing on the plots.
    const stealAll=page.locator('[data-steal-all]'),helpAll=page.locator('[data-help-all]')
    assert.equal(await page.locator('.farm-scene .farm-land[data-slot]').count(),6)
    assert.equal(await page.locator('.farm-grid button:not(.farm-plot-tap)').count(),0,'no button of its own on a plot')
    assert.equal((await stealAll.innerText()).trim(),T.stealAll.button)
    assert.equal((await helpAll.innerText()).trim(),T.helpAll.button)
    const inView=await page.evaluate(()=>{const b=document.querySelector('[data-steal-all]').getBoundingClientRect(),d=document.querySelector('.glass-dock')?.getBoundingClientRect();return{bottom:b.bottom,limit:Math.min(innerHeight,d?.height?d.top:innerHeight)}})
    assert.ok(inView.bottom<=inView.limit,`${tag}: steal all is not covered ${JSON.stringify(inView)}`)
    await layout(page,tag+'-visitor');await shot('visitor')
    // A tap opens the same bubble as at home, never the plot menu.
    await page.locator('.farm-land[data-slot="2"] .farm-hit').click({force:true})
    await page.locator('.farm-land--peek[data-slot="2"] .farm-plot-tip').waitFor()
    assert.ok((await page.locator('.farm-land--peek .farm-plot-tip').innerText()).includes(T.taken))
    assert.equal(await menu(page).count(),0)
    await page.keyboard.press('Escape')
    assert.equal(await page.locator('.farm-land--peek').count(),0)
    await stealAll.evaluate(b=>{b.click();b.click()})
    const took=T.stealAll.done.replace('{n}','2').split('{crops}')[0]
    await page.waitForFunction(text=>document.querySelector('.farm-harvest-all-result')?.textContent.includes(text),took);await settled()
    assert.deepEqual(mock.requests.filter(r=>r.endpoint==='steal_all').map(r=>r.body),[{owner:FRIEND}],'one guarded request')
    assert.equal(await stealAll.isDisabled(),true)
    const answer=await page.evaluate(()=>{const box=q=>document.querySelector(q)?.getBoundingClientRect(),r=box('.farm-harvest-all-result'),d=box('.glass-dock');return{top:r.top,bottom:r.bottom,scene:box('.farm-scene').bottom,limit:Math.min(innerHeight,d?.height?d.top:innerHeight),scrollY,page:document.documentElement.scrollHeight}})
    assert.ok(answer.top>=answer.scene&&answer.bottom<=answer.limit,`${tag}: the answer is off the land and in view ${JSON.stringify(answer)}`)
    assert.ok((await page.locator('#farm-steal-note').innerText()).includes(D.errors.NOTHING_TO_STEAL),'the note says why the button is off')
    await layout(page,tag+'-visitor-after');await shot('visitor-after')
    // Helping is one request for the whole farm, and afterwards there is nothing left to press.
    await helpAll.evaluate(b=>{b.click();b.click()})
    await page.waitForFunction(text=>document.querySelector('.farm-harvest-all-result')?.textContent===text,t('farm.helpAll.done',{count:1,percent:6}));await settled()
    assert.deepEqual(mock.requests.filter(r=>r.endpoint==='help').map(r=>r.body),[{owner:FRIEND}],'one guarded help request')
    assert.equal(await helpAll.isDisabled(),true)
    await layout(page,tag+'-visitor-helped');await shot('visitor-helped')
    mock.restock()
    await openDrawer();await row.last().click();await drawer.waitFor({state:'detached'})
    await page.locator('.farm-panel h2').filter({hasText:D.common.member}).waitFor()
    await layout(page,tag+'-nameless')
    mock.deny()
    await stealAll.click();await settled()
    await page.getByRole('alert').filter({hasText:D.errors.FARM_NOT_VISIBLE}).waitFor()
    assert.equal(await page.locator('.farm-land[data-slot]').count(),0,'Revoked friend access clears cached plots')
    await tab('log')
    await page.locator('.farm-log li').first().waitFor()
    assert.equal(await page.locator('.farm-log li').count(),4,'one line per person, day and kind')
    assert.ok((await page.locator('.farm-log li p').first().innerText()).includes(t('farm.harvestAll.item',{crop:T.crop.carrot,n:3})))
    assert.equal(await page.locator('.farm-log li').filter({hasText:T.logMarket}).count(),1,'legacy Market logs still render')
    await layout(page,tag+'-log');await shot('log')
    await tab('my')
    mock.failHarvest()
    await openPlot(page,3)
    await tool(page,'hand').click()
    await menu(page).getByRole('alert').filter({hasText:T.menu.warehouseFull}).waitFor();await settled()
    assert.equal(await page.locator('.farm-land[data-slot="3"]').getAttribute('data-state'),'ripe','a refused harvest leaves the crop')
    await layout(page,tag+'-menu-full');await shot('menu-warehouse-full')
    await menu(page).getByRole('button',{name:T.menu.goSell,exact:true}).hover()
    await layout(page,tag+'-menu-full-hover')
    await menu(page).getByRole('button',{name:T.menu.goSell,exact:true}).click()
    await menu(page).waitFor({state:'detached'})
    assert.equal(await page.locator('[data-tab="warehouse"] input').isChecked(),true)
    await tab('my')
    mock.setTwelve();mock.addTheft()
    await page.evaluate(()=>window.__hzFakeSocket.receive('farm_stolen',{thief_display:'Friend Name',count:1}))
    await page.waitForFunction(()=>document.querySelectorAll('.farm-land:not(.farm-land--locked)').length===12)
    assert.equal(await page.locator('.farm-land--locked').count(),0)
    await page.waitForFunction(text=>document.querySelector('.farm-notice').textContent===text,t('farm.news.steal',{who:'Friend Name',count:1}))
    await layout(page,tag+'-twelve');await shot('twelve')
    // Bottom-right plot, all twelve seeds: the ring moves inward instead of leaving the screen.
    await openPlot(page,11)
    const corner=await menuGeometry(page,tag+'-bottom-right',10)
    assert.equal(corner.mode,'ring')
    assert.ok(corner.spot,'the tapped plot stays marked')
    await layout(page,tag+'-menu-twelve');await shot('menu-twelve-seeds')
    assert.deepEqual(await page.evaluate(()=>document.getAnimations().filter(a=>a.playState==='running'&&a.effect?.target?.closest?.('.farm-menu')).map(a=>a.animationName)),[],'reduced-motion menu does not animate')
    await closeMenu(page)
    assert.deepEqual(await page.locator('.farm-page').evaluate(el=>el.getAnimations({subtree:true}).filter(a=>a.playState==='running').map(a=>a.animationName)),[],'reduced-motion has no running farm animations')
    await page.clock.setFixedTime(new Date('2026-12-20T23:30:00Z'))
    await page.locator('.farm-scene--dusk').waitFor()
    await layout(page,tag+'-dusk');await shot('dusk')
    await page.clock.setFixedTime(new Date('2026-12-20T03:00:00Z'))
    await page.locator('.farm-scene--night').waitFor()
    await layout(page,tag+'-night');await shot('night')
    await page.clock.setFixedTime(new Date('2026-12-20T12:00:00Z'))
    await page.locator('.farm-scene--day').waitFor()
    assert.equal(await page.locator('.farm-panel a[href="/market"]').count(),0)
    assert.equal(await page.locator('.farm-panel-heading button').count(),0,'My Farm has no Market button')
    assert.equal(mock.requests.filter(r=>r.endpoint==='event').length,0)
    assert.deepEqual(errors,[],tag+': unexpected browser errors')
    reports.push({tag,result:'PASS',minContrast:Math.min(...layoutReports.filter(row=>row.label.startsWith(tag)).map(row=>row.minContrast)),pageerrors:0,consoleErrors:0})
  } finally { await context.close() }
}
async function tutorialFlow(lang,width,theme) {
  const tag=`tutorial-${lang}-${width}-${theme}`, T=(lang==='zh'?zh:en).farm
  const context=await browser.newContext({viewport:{width,height:width===390?844:1000}})
  try {
    const mock=await setup(context,lang,true)
    const page=await context.newPage(),errors=[]
    page.on('pageerror',e=>errors.push(String(e)))
    page.on('console',m=>{if(m.type()==='error'&&!(/Failed to load resource/.test(m.text())&&mock.expectedFailures.has(new URL(m.location().url||'http://local').pathname)))errors.push(m.text())})
    await quietInit(page,lang)
    await page.addInitScript(theme=>localStorage.setItem('theme',theme),theme)
    await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
    const guide=step=>page.locator(`.farm-tutorial[data-step="${step}"]`)
    const settled=()=>page.waitForFunction(()=>document.querySelector('.farm-panel')?.getAttribute('aria-busy')==='false')
    await guide('plant').waitFor()
    await page.waitForFunction(()=>localStorage.getItem('farm.stolenSeen.v1:hidden_owner')==='0') // an empty log still sets the mark, so the first visit is news
    assert.equal(await page.locator('.farm-tutorial-target').getAttribute('data-slot'),'0')
    assert.equal(await page.evaluate(()=>localStorage.getItem('farm.tutorial.v1')),'active')
    // The guide opens the first plot's menu itself, with the carrot marked and focused.
    await menu(page).waitFor(); await page.locator('.farm-menu--placed').waitFor({state:'attached'})
    const plant=page.locator('.farm-menu-seed[data-seed="carrot"]')
    assert.equal(await page.locator('.farm-menu-seed').count(),1)
    assert.equal(await plant.evaluate(el=>el===document.activeElement&&el.classList.contains('farm-menu-btn--guide')),true,'carrot is preselected')
    assert.equal(await plant.getAttribute('aria-label'),T.menu.seedLabel.replace('{crop}',T.crop.carrot).replace('{price}',T.menu.free))
    await layout(page,tag+'-plant')
    await page.screenshot({path:path.join(out,tag+'-plant.png')})
    const before=mock.requests.filter(r=>r.endpoint==='plant').length
    await plant.evaluate(el=>{el.click();el.click()})
    await guide('grow').waitFor();await settled()
    assert.equal(await menu(page).count(),0,'planting closes the menu')
    assert.equal(mock.requests.filter(r=>r.endpoint==='plant').length-before,1)
    assert.match(await page.locator('.farm-tutorial .farm-countdown').innerText(),/^0:(00:5[0-9]|01:0[01])$/)
    assert.equal(await page.locator('.farm-land--fx-plant[data-slot="0"] .farm-seeds').evaluate(el=>getComputedStyle(el).animationName),'farm-grow','only server success plays the planting pop')
    await page.screenshot({path:path.join(out,tag+'-grow.png'),fullPage:true})
    await page.reload({waitUntil:'networkidle'})
    await guide('grow').waitFor()
    // Advance only the cosmetic browser clock. The mocked server still says growing.
    const readyAt=await page.evaluate(()=>Date.now()+61000)
    await page.clock.setFixedTime(readyAt)
    await page.waitForFunction(()=>document.querySelector('.farm-tutorial .farm-countdown')?.textContent==='0:00:00')
    await guide('grow').waitFor()
    await openPlot(page,0)
    assert.equal(await tool(page,'hand').getAttribute('aria-disabled'),'true')
    await tool(page,'hand').click({force:true})
    assert.equal(mock.requests.filter(r=>r.endpoint==='harvest').length,0)
    mock.setTutorialReady()
    await page.evaluate(()=>window.__hzFakeSocket.receive('farm_stolen',{count:1}))
    await guide('harvest').waitFor()
    await layout(page,tag+'-ripe')
    await page.screenshot({path:path.join(out,tag+'-ripe.png'),fullPage:true})
    // The menu was open while the carrot ripened: the hand lights up by itself.
    await page.waitForFunction(()=>document.querySelector('.farm-menu [data-tool="hand"]')?.classList.contains('farm-menu-btn--guide'))
    await page.screenshot({path:path.join(out,tag+'-harvest-menu.png')})
    await closeMenu(page)
    await page.locator('[data-slot="0"] .farm-plot-tap').focus()
    await page.keyboard.press('Enter')
    await menu(page).waitFor()
    await page.waitForFunction(()=>document.activeElement?.dataset.tool==='hand')
    await page.keyboard.press('Space')
    await page.locator('.farm-flight span').first().waitFor()
    await guide('sell').waitFor();await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='harvest').length,1)
    assert.ok((await page.locator('.farm-xp-banner').innerText()).includes(T.xp.replace('{n}','5')))
    assert.equal((await page.locator('.farm-celebrate').innerText()).split(T.fx.level.replace('{n}','2')).length,2,'level-up is shown once')
    await page.keyboard.press('Escape'); await menu(page).waitFor({state:'detached'})
    await page.reload({waitUntil:'networkidle'})
    await guide('sell').waitFor()
    await page.getByRole('button',{name:T.tutorial.goWarehouse,exact:true}).click()
    await page.locator('.farm-stock').waitFor()
    await layout(page,tag+'-sell')
    await page.screenshot({path:path.join(out,tag+'-sell.png'),fullPage:true})
    await page.getByRole('button',{name:T.sellAll,exact:true}).click()
    assert.equal(mock.requests.filter(r=>r.endpoint==='sell').length,0)
    await page.getByRole('dialog').getByRole('button',{name:T.sellAll,exact:true}).click()
    await page.getByRole('dialog').getByRole('alert').waitFor();await settled()
    assert.equal(await page.evaluate(()=>localStorage.getItem('farm.tutorial.v1')),'active','failure does not complete tutorial')
    assert.equal(await page.locator('.farm-fx--sell').count(),0,'failure does not emit coins')
    await page.getByRole('dialog').getByRole('button',{name:T.sellAll,exact:true}).click()
    await page.getByRole('dialog').waitFor({state:'detached'});await settled()
    await page.waitForFunction(()=>localStorage.getItem('farm.tutorial.v1')==='done')
    assert.equal(await page.locator('.farm-tutorial').count(),0)
    assert.ok(await page.locator('.farm-fx--sell').isVisible())
    await assertWallet(page, T.coins.replace('{n}', '10'))
    await page.screenshot({path:path.join(out,tag+'-complete.png'),fullPage:true})
    await page.reload({waitUntil:'networkidle'})
    assert.equal(await page.locator('.farm-tutorial').count(),0)
    assert.deepEqual(errors,[],tag+': unexpected browser errors')
    tutorialReports.push({tag,result:'PASS',reload:['grow','sell','complete'],serverOnly:true,pageerrors:0,consoleErrors:0})
  } finally { await context.close() }
}
async function skipGuide() {
  const context=await browser.newContext({viewport:{width:390,height:844},reducedMotion:'reduce'})
  try {
    await setup(context,'en',true)
    const page=await context.newPage();await quietInit(page,'en')
    await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
    // The guide opens the first plot's menu by itself; Escape closes it and it does not come back.
    await menu(page).waitFor();await page.keyboard.press('Escape');await menu(page).waitFor({state:'detached'})
    await page.getByRole('button',{name:en.farm.tutorial.skip,exact:true}).click()
    assert.equal(await menu(page).count(),0,'the guide opens the menu once')
    assert.equal(await page.evaluate(()=>localStorage.getItem('farm.tutorial.v1')),'skipped')
    await page.reload({waitUntil:'networkidle'})
    assert.equal(await page.locator('.farm-tutorial').count(),0)
  } finally { await context.close() }
}
// The matrix above runs with reduced motion. This one leaves motion on: the
// harvest flight, the pop and the menu fan must run and must not break the page.
// FARM_ONLY=motion FRAME_DIR=<dir> also saves frames for a recording.
async function motionCase() {
  const frames=process.env.FRAME_DIR; if(frames) await fs.mkdir(frames,{recursive:true})
  const context=await browser.newContext({viewport:{width:390,height:844}})
  try {
    const mock=await setup(context,'zh');mock.unlockAll();mock.noPlantFailure()
    const page=await context.newPage(),errors=[];await quietInit(page,'zh')
    page.on('pageerror',e=>errors.push(String(e)))
    await page.addInitScript(()=>localStorage.setItem('farm.stolenSeen.v1:hidden_owner','0'))
    await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
    await page.locator('.farm-land').first().waitFor()
    await page.locator('.farm-field').scrollIntoViewIfNeeded()
    assert.ok((await page.locator('.farm-page').evaluate(el=>el.getAnimations({subtree:true}).filter(a=>a.playState==='running').length))>0,'crops move when motion is allowed')
    let on=true;const times=[]
    const loop=(async()=>{for(let i=0;on&&frames;i++){times.push(Date.now());await page.screenshot({path:path.join(frames,`f-${String(i).padStart(4,'0')}.jpg`),type:'jpeg',quality:80})}})()
    const wait=ms=>new Promise(r=>setTimeout(r,ms))
    try {
    await wait(1500)
    await tapPlot(page,'.farm-land[data-slot="0"]');await wait(1400)
    await page.locator('.farm-menu [data-seed="wheat"]').click();await wait(2200)
    await tapPlot(page,'.farm-land[data-slot="2"]');await wait(1300)
    await tool(page,'hand').click()
    await page.locator('.farm-flight').waitFor({state:'attached'})
    await wait(2600)
    assert.equal(await page.locator('.farm-flight').count(),0,'the flight removes itself')
    await page.locator('.farm-menu [data-seed="carrot"]').click();await wait(1800)
    await tapPlot(page,'.farm-land[data-slot="5"]');await wait(1200)
    await tool(page,'shovel').click();await wait(1200)
    await tool(page,'shovel').click();await wait(2000)
    } finally { on=false;await loop.catch(()=>{}) }
    assert.equal(await page.locator('.farm-land[data-slot="5"]').getAttribute('data-state'),'empty','the dug plot is empty')
    assert.equal(await page.locator('.farm-page').count(),1,'the farm is still mounted after every effect cleared')
    assert.deepEqual(errors,[],'motion: no browser errors')
    if(frames){await fs.writeFile(path.join(frames,'times.json'),JSON.stringify(times));console.log('recorded',times.length,'frames')}
    console.log('PASS motion zh 390')
  } finally { await context.close() }
}
// My Farm at each sky phase, both widths, light and dark: the pictures a person compares.
async function phases() {
  for (const width of [390,1440]) for (const theme of ['light','dark']) {
    const context=await browser.newContext({viewport:{width,height:width===390?844:900},reducedMotion:'reduce'})
    try {
      await setup(context,'zh')
      const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)))
      await quietInit(page,'zh')
      await page.addInitScript(theme=>localStorage.setItem('theme',theme),theme)
      await page.addInitScript(()=>localStorage.setItem('farm.stolenSeen.v1:hidden_owner','9'))
      await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
      await page.locator('.farm-land').first().waitFor()
      for (const [phase,at] of [['day','2026-12-20T18:00:00Z'],['dusk','2026-12-20T23:30:00Z'],['night','2026-12-21T03:00:00Z']]) {
        if (theme==='dark'&&phase==='dusk') continue
        await page.clock.setFixedTime(new Date(at))
        await page.locator(`.farm-scene--${phase}`).waitFor()
        assert.equal(await page.locator('.farm-backdrop linearGradient').first().getAttribute('id'),`farm-sky-${phase}`,'the backdrop is drawn for this phase')
        await page.waitForTimeout(250)
        await page.screenshot({path:path.join(out,`phase-${width}-${theme}-${phase}.png`)})
      }
      assert.deepEqual(errors,[],'phases: no browser errors')
    } finally { await context.close() }
  }
  console.log('PASS phases')
}
const farmMotion = page => page.evaluate(() => {
  const inFarm = el => el?.closest?.('.farm-page, .farm-flight, .farm-menu-backdrop')
  return { running: document.getAnimations().filter(a => a.playState === 'running' && inFarm(a.effect?.target)).map(a => a.animationName || a.transitionProperty),
    smil: [...document.querySelectorAll('animate, animateTransform, animateMotion, set')].filter(inFarm).length }
})
// Reduced motion: nothing in the farm runs, on every tab, in the menu, after a harvest, and also when the setting changes while the page is open.
async function stillCase() {
  const names=[...(await fs.readFile(fileURLToPath(new URL('../src/pages/Farm.css', import.meta.url)),'utf8')).matchAll(/@keyframes ([\w-]+)/g)].map(m=>m[1])
  assert.deepEqual(names.filter((n,i)=>names.indexOf(n)!==i),[],'a keyframes name is used once (a second one silently replaces the first)')
  const rows=[]
  // Software raster: on the GPU path a page with a frozen DOM and no script still differs by a few pixels between two captures.
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH,args:['--disable-gpu']})
  try { for (const width of [390,1440]) for (const [phase,at] of [['day','2026-12-20T18:00:00Z'],['dusk','2026-12-20T23:30:00Z'],['night','2026-12-21T03:00:00Z']]) {
    const context=await browser.newContext({viewport:{width,height:width===390?844:900}})
    try {
      const mock=await setup(context,'zh');mock.unlockAll();mock.setPlot(1,plot(1,'wheat','growing'))
      const page=await context.newPage();await quietInit(page,'zh')
      await page.clock.setFixedTime(new Date(at))
      await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
      await page.locator(`.farm-scene--${phase}`).waitFor()
      await page.mouse.move(1,1)
      const moving=await farmMotion(page)
      assert.ok(moving.running.includes('farm-spin')&&moving.running.includes('farm-drift')&&moving.running.includes('farm-walk')&&moving.running.includes('farm-frog-jump')&&moving.running.includes(phase==='night'?'farm-twinkle':'farm-birds'),`${phase}: the scene moves when motion is allowed: ${[...new Set(moving.running)]}`)
      await page.emulateMedia({reducedMotion:'reduce'}); await page.waitForTimeout(300)
      assert.deepEqual(await farmMotion(page),{running:[],smil:0},`${width} ${phase}: still after the setting changes`)
      await page.reload({waitUntil:'networkidle'}); await page.locator(`.farm-scene--${phase}`).waitFor(); await page.mouse.move(1,1); await page.waitForTimeout(800)
      assert.deepEqual(await farmMotion(page),{running:[],smil:0},`${width} ${phase}: still on load`)
      const box=await page.locator('.farm-scene').boundingBox(), clip={x:Math.ceil(box.x),y:Math.ceil(box.y),width:Math.floor(box.width),height:Math.floor(box.height)}
      const a=await page.screenshot({clip}); await page.waitForTimeout(1500); const b=await page.screenshot({clip})
      if (!a.equals(b)) { await fs.writeFile(path.join(out,'differs-a.png'),a); await fs.writeFile(path.join(out,'differs-b.png'),b) }
      assert.ok(a.equals(b),`${width} ${phase}: two pictures 1.5 s apart are identical`)
      if (phase!=='dusk') { await fs.writeFile(path.join(out,`still-${width}-${phase}-a.png`),a); await fs.writeFile(path.join(out,`still-${width}-${phase}-b.png`),b) }
      if (phase==='day') {
        await openPlot(page,2); assert.deepEqual((await farmMotion(page)).running,[],'menu opens without motion')
        await tool(page,'hand').click(); await page.locator('.farm-land--fx-harvest').waitFor()
        assert.deepEqual((await farmMotion(page)).running,[],'harvest feedback stands still')
        assert.equal(await page.locator('.farm-flight').count(),0,'no fruit flies')
        await closeMenu(page)
        for (const tab of ['warehouse','shop','prices','log','my']) { await page.locator(`[data-tab="${tab}"]`).click(); await page.waitForTimeout(250); assert.deepEqual((await farmMotion(page)).running,[],`${tab}: still`) }
      }
      await page.emulateMedia({reducedMotion:'no-preference'}); await page.waitForTimeout(100)
      assert.ok((await farmMotion(page)).running.length>0,'motion comes back with the setting')
      rows.push({width,phase,movingBefore:moving.running.length,runningReduced:0,smil:0,identicalAfterMs:1500})
    } finally { await context.close() }
  } } finally { await browser.close() }
  await fs.writeFile(path.join(out,'motion-report.json'),JSON.stringify(rows,null,2)+'\n')
  console.log('PASS still',rows.length)
}
// The whole field on one screen without scrolling, with 7 and with 12 plots, and every plot can be tapped. Variants: the guide's card, a site announcement, both, and a bar below the scene (what a "harvest all" control would add).
async function fitCase() {
  const rows=[]
  const cases=[]
  for (const lang of ['zh','en']) for (const [width,height] of [[360,740],[390,844],[1280,720],[1366,768],[1440,900],[1920,1080]]) {
    for (const plots of [6,12]) cases.push({lang,width,height,plots,extra:''})
    for (const extra of ['guide','banner','guide+banner','bar']) if (width>=1024) cases.push({lang,width,height,plots:6,extra})
  }
  for (const {lang,width,height,plots,extra} of cases) {
    const context=await browser.newContext({viewport:{width,height},reducedMotion:'reduce'})
    try {
      const mock=await setup(context,lang,extra.includes('guide'))
      if (extra.includes('banner')) await context.route('**/api/announcements',r=>r.fulfill({contentType:'application/json',body:JSON.stringify({ok:true,unread_count:1,seen_at:null,announcements:[{id:1,title_zh:'公告标题',title_en:'Announcement',body_zh:'正文',body_en:'Body',tone:'info',link:null,created_at:iso(-1000),starts_at:iso(-1000),ends_at:null,unread:true}]})}))
      if (plots===12) ['carrot','wheat','sunflower','corn','durian','grape','mango','cotton','soybean','rapeseed','strawberry','watermelon'].forEach((crop,i)=>mock.setPlot(i,plot(i,crop,i%4===1?'growing':'ripe',{durian:crop==='durian'?{fruits_taken:2,next_fruit_at:iso(-3600000),cycle_ready:true}:undefined})))
      const page=await context.newPage();await quietInit(page,lang)
      await page.addInitScript(()=>localStorage.setItem('farm.stolenSeen.v1:hidden_owner','9'))
      await page.clock.setFixedTime(new Date('2026-12-20T18:00:00Z'))
      await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
      await page.locator('.farm-land').first().waitFor()
      if (extra.includes('guide')) { await menu(page).waitFor(); await closeMenu(page); assert.equal(await page.locator('.farm-tutorial').count(),1) }
      if (extra.includes('banner')) await page.locator('.ann-banner').waitFor()
      if (extra==='bar') await page.locator('.farm-scene').evaluate(el=>{const d=document.createElement('div');d.style.cssText='position:sticky;bottom:0;height:60px';el.after(d)})
      await page.waitForTimeout(150)
      const m=await page.evaluate(()=>{const b=s=>document.querySelector(s).getBoundingClientRect(),lands=[...document.querySelectorAll('.farm-land')].map(e=>e.getBoundingClientRect()),sc=b('.farm-scene'),w=lands[0].width,h=lands[0].height;return {scrollY,firstRowY:Math.round(lands[0].top),fieldBottom:Math.round(Math.max(...lands.map(r=>r.top+r.height*1.27))),sceneTop:Math.round(sc.top),sceneHeight:Math.round(sc.height),sceneBottom:Math.round(sc.bottom),pageHeight:document.documentElement.scrollHeight,tile:w.toFixed(0)+'x'+h.toFixed(0),inscribed:+(w*h/(w+h)).toFixed(1),overflowX:document.documentElement.scrollWidth>innerWidth}})
      const row={lang,viewport:`${width}x${height}`,plots,extra,...m}; rows.push(row); console.log(JSON.stringify(row))
      const name=`${row.viewport}, ${plots} plots ${extra}`
      assert.equal(m.scrollY,0); assert.equal(m.overflowX,false)
      // Only a short window with both the guide and a banner may scroll: the scene stops shrinking at 300px.
      if (width<1024) assert.ok(m.sceneBottom<=height,`${name}: the whole scene shows without scrolling (${m.sceneBottom})`)
      else if (!(height<800&&extra==='guide+banner')) assert.ok(m.pageHeight<=height,`${name}: the page does not scroll (${m.pageHeight})`)
      assert.ok(m.sceneHeight>=300,`${name}: the scene stays usable`)
      assert.ok(await page.evaluate(()=>{const s=document.querySelector('.farm-scene').getBoundingClientRect(),b=document.querySelector('.farm-backdrop').getBoundingClientRect();return s.width*600/b.width<=1400}),`${name}: the landscape reaches both sides of the frame`)
      if (width===390) { const [w,h]=m.tile.split('x').map(Number); assert.ok(w>=100&&h>=60&&m.inscribed>=38&&w*h/Math.hypot(w,h)>=44,`${name}: a tile is at least 100x60 and holds a 44px circle (${m.tile}, square ${m.inscribed})`) }
      for (const selector of await page.locator('.farm-land').evaluateAll(els=>els.map(e=>e.dataset.slot!=null?`.farm-land[data-slot="${e.dataset.slot}"]`:`.farm-land[data-locked-slot="${e.dataset.lockedSlot}"]`))) assert.ok(await plotSpot(page,selector),`${name}: ${selector} can be tapped`)
      if (lang==='zh') await page.screenshot({path:path.join(out,`fit-${width}x${height}-${extra||plots}.png`)})
      if (extra==='guide+banner') { await page.locator('.ann-banner button').last().click(); await page.locator('.ann-banner').waitFor({state:'detached'}); await page.waitForTimeout(150); assert.ok((await page.locator('.farm-scene').boundingBox()).height>=m.sceneHeight&&await page.evaluate(()=>document.documentElement.scrollHeight<=innerHeight),`${name}: closing the banner gives its room back`) }
    } finally { await context.close() }
  }
  await fs.writeFile(path.join(out,'fit-report.json'),JSON.stringify(rows,null,2)+'\n')
  console.log('PASS fit',rows.length)
}
// Keyboard focus: both tones of the ring are drawn, undimmed, at every phase and theme; and a scene out of view stands still.
async function focusCase() {
  for (const theme of ['light','dark']) for (const [phase,at] of [['day','2026-12-20T18:00:00Z'],['dusk','2026-12-20T23:30:00Z'],['night','2026-12-21T03:00:00Z']]) {
    const context=await browser.newContext({viewport:{width:1440,height:900}})
    try {
      await setup(context,'zh'); const page=await context.newPage(); await quietInit(page,'zh')
      await page.addInitScript(theme=>{localStorage.setItem('theme',theme);localStorage.setItem('farm.stolenSeen.v1:hidden_owner','9')},theme)
      await page.clock.setFixedTime(new Date(at)); await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
      await page.locator(`.farm-scene--${phase}`).waitFor()
      await page.locator('[data-tab="my"] input').focus(); await page.keyboard.press('Tab')
      assert.equal(await page.evaluate(()=>document.activeElement.closest('.farm-land')?.dataset.slot),'0','Tab reaches the first plot')
      const ring=await page.evaluate(()=>{const el=document.activeElement.querySelector('.farm-ring');let filtered=false;for(let n=el;n;n=n.parentElement)if(getComputedStyle(n).filter!=='none')filtered=true;return {opacity:getComputedStyle(el).opacity,filtered,strokes:[getComputedStyle(el,'::before').backgroundColor,getComputedStyle(el,'::after').backgroundColor]}})
      assert.deepEqual(ring,{opacity:'1',filtered:false,strokes:['rgb(255, 246, 216)','rgb(23, 58, 41)']},`${theme} ${phase}: focus ring`)
      await page.screenshot({path:path.join(out,`focus-1440-${theme}-${phase}.png`)})
      if (theme==='light'&&phase==='day') {
        assert.ok((await farmMotion(page)).running.length>0)
        await page.evaluate(()=>{const d=document.createElement('div');d.style.height='3000px';document.querySelector('.farm-page').after(d);scrollTo(0,2500)})
        await page.locator('.farm-scene[data-offscreen]').waitFor({state:'attached'}); assert.deepEqual((await farmMotion(page)).running,[],'a scene out of view is paused')
        await page.evaluate(()=>scrollTo(0,0))
        await page.locator('.farm-scene:not([data-offscreen])').waitFor(); assert.ok((await farmMotion(page)).running.length>0,'and moves again in view')
      }
    } finally { await context.close() }
  }
  console.log('PASS focus')
}
// Tree pits: beside the field, after it in the tab order, the open one offers only its tree and the locked one says its level.
async function pitCase() {
  for (const [lang,width,height] of [['zh',390,844],['en',360,740],['en',1440,900],['zh',1280,720]]) {
    const context=await browser.newContext({viewport:{width,height},reducedMotion:'reduce'})
    try {
      const mock=await setup(context,lang);mock.setPits();mock.unlockAll();mock.noPlantFailure()
      const D=lang==='zh'?zh:en,T=D.farm,tag=`pits-${lang}-${width}`
      const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));await quietInit(page,lang)
      await page.addInitScript(()=>localStorage.setItem('farm.stolenSeen.v1:hidden_owner','9'))
      await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
      await page.locator('.farm-land--pit').first().waitFor()
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1),false,`${tag}: page overflow`)
      assert.equal(await page.locator('.farm-land--pit').count(),2);assert.equal(await page.locator('.farm-land[data-locked-slot]').count(),6,'pits are not counted as field plots')
      // Every tile, pits included, still owns a tappable spot, and no pit lies over a field tile.
      for (const selector of await page.locator('.farm-land').evaluateAll(els=>els.map(e=>e.dataset.lockedPit!=null?`.farm-land[data-locked-pit="${e.dataset.lockedPit}"]`:e.dataset.slot!=null?`.farm-land[data-slot="${e.dataset.slot}"]`:`.farm-land[data-locked-slot="${e.dataset.lockedSlot}"]`))) assert.ok(await plotSpot(page,selector),`${tag}: ${selector} can be tapped`)
      const geo=await page.evaluate(()=>{const sc=document.querySelector('.farm-scene').getBoundingClientRect(),hit=e=>e.querySelector('.farm-hit').getBoundingClientRect(),pits=[...document.querySelectorAll('.farm-land--pit')].map(hit),tiles=[...document.querySelectorAll('.farm-land:not(.farm-land--pit)')].map(hit)
        const centre=r=>[r.left+r.width/2,r.top+r.height/2],inside=(p,r)=>Math.abs(p[0]-(r.left+r.width/2))/(r.width/2)+Math.abs(p[1]-(r.top+r.height/2))/(r.height/2)<1
        return {inScene:pits.every(r=>r.left>=sc.left-1&&r.right<=sc.right+1&&r.top>=sc.top&&r.bottom<=sc.bottom),clear:pits.every(p=>!tiles.some(t=>inside(centre(p),t))&&!tiles.some(t=>inside(centre(t),p))),size:[Math.round(pits[0].width),Math.round(tiles[0].width)],order:[...document.querySelectorAll('.farm-land')].map(e=>e.matches('.farm-land--pit')).join().replace(/false,/g,'').replace(/,?false$/,'')}})
      assert.deepEqual([geo.inScene,geo.clear,geo.size[0]===geo.size[1],geo.order],[true,true,true,'true,true'],`${tag}: pits sit in the scene, clear of the field, a plot's size, after the field in the DOM ${JSON.stringify(geo)}`)
      assert.equal(await page.locator('.farm-land[data-slot="12"] .farm-plot-tap').getAttribute('aria-label'),[T.pit.name,T.state.empty].join(' · '))
      await openPlot(page,12)
      assert.deepEqual(await page.locator('.farm-menu-seed').evaluateAll(els=>els.map(e=>e.dataset.seed)),['mango'],`${tag}: the pit offers only its tree`)
      await page.screenshot({path:path.join(out,`${tag}-menu.png`)})
      await page.locator('.farm-menu-seed[data-seed="mango"]').click()
      await page.waitForFunction(()=>document.querySelector('.farm-panel')?.getAttribute('aria-busy')==='false')
      assert.deepEqual(mock.requests.filter(r=>r.endpoint==='plant').map(r=>r.body),[{slot:12,crop:'mango'}])
      if (await menu(page).count()) await closeMenu(page)
      // A field plot never lists a tree, however many plots of one crop are planted.
      await openPlot(page,0)
      const seeds=await page.locator('.farm-menu-seed').evaluateAll(els=>els.map(e=>[e.dataset.seed,e.getAttribute('aria-disabled')]))
      assert.ok(seeds.length>=9&&!seeds.some(([slug])=>['mango','durian'].includes(slug)),`${tag}: field seeds ${seeds}`)
      await closeMenu(page)
      const locked=page.locator('.farm-land[data-locked-pit="13"] .farm-plot-tap')
      assert.equal(await locked.getAttribute('aria-label'),T.pit.locked.replace('{level}','6'))
      await tapPlot(page,'.farm-land[data-locked-pit="13"]')
      await page.locator('.farm-notice').filter({hasText:T.pit.lockedNotice.replace('{level}','6').replace('{crop}',T.crop.durian)}).waitFor()
      assert.equal(await menu(page).count(),0,'a locked pit opens no menu')
      await page.screenshot({path:path.join(out,`${tag}.png`)})
      assert.deepEqual(errors,[])
    } finally { await context.close() }
  }
  console.log('PASS tree pits')
}
// Soil levels: four browns in one field, one level per confirmed upgrade, and a plain word when it cannot be done yet.
async function soilCase() {
  for (const [lang,width,height] of [['zh',390,844],['en',320,568],['en',1440,900]]) for (const theme of ['light','dark']) {
    const context=await browser.newContext({viewport:{width,height},reducedMotion:'reduce'})
    try {
      const mock=await setup(context,lang),D=lang==='zh'?zh:en,T=D.farm,tag=`soil-${lang}-${width}-${theme}`
      const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));await quietInit(page,lang)
      await page.addInitScript(theme=>{localStorage.setItem('theme',theme);localStorage.setItem('farm.stolenSeen.v1:hidden_owner','9')},theme)
      const button=tool(page,'upgrade'),sent=()=>mock.requests.filter(r=>r.endpoint==='upgrade_plot').map(r=>r.body)
      const label=(key,level,extra={})=>Object.entries({soil:T.soil[level],price:SOILS[level].price,...extra}).reduce((text,[name,value])=>text.replace(`{${name}}`,value),T.menu[key])
      const alert=()=>menu(page).getByRole('alert').innerText()
      await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
      await page.locator('.farm-land[data-slot="0"]').waitFor()
      await openPlot(page,0)
      assert.equal(await button.getAttribute('aria-disabled'),'true')
      await button.click({force:true})
      assert.equal(await alert(),D.errors.NEED_ALL_PLOTS.replace('{n}','6'))
      assert.equal(await page.evaluate(()=>document.activeElement?.dataset.tool),'upgrade','focus stays on the button')
      mock.setTwelve();for (let i=0;i<12;i++) mock.setPlot(i,plot(i,i%4===3?'carrot':i%4===1?'wheat':null,i%4===3?'ripe':i%4===1?'growing':'empty',{soil:Math.floor(i/3)}));mock.setCoins(10500)
      await page.reload({waitUntil:'networkidle'})
      assert.deepEqual(await page.locator('.farm-land[data-soil]').evaluateAll(els=>els.map(e=>Number(e.dataset.soil))),[0,0,0,1,1,1,2,2,2,3,3,3])
      const browns=await page.locator('.farm-land[data-soil]').evaluateAll(els=>els.map(e=>e.querySelector('.farm-soil').getAttribute('src')))
      assert.deepEqual(browns.map(c=>browns.indexOf(c)),[0,0,0,3,3,3,6,6,6,9,9,9],`${tag}: one picture per level ${browns}`)
      await page.screenshot({path:path.join(out,`${tag}.png`)})
      // A growing crop: the first tap explains, a double tap is one tap, the second pays once.
      await openPlot(page,1)
      assert.equal(await button.innerText(),label('upgrade',1))
      await layout(page,tag+'-menu');await menuGeometry(page,tag+'-menu',0);await page.screenshot({path:path.join(out,`${tag}-menu.png`)})
      await button.dblclick()
      assert.deepEqual(sent(),[],'a double tap does not pay')
      assert.equal(await button.innerText(),label('upgradeYes',1))
      assert.equal(await alert(),label('upgradeConfirm',1,{n:1})+T.menu.upgradeNext)
      await page.evaluate(()=>getSelection().removeAllRanges());await layout(page,tag+'-confirm');await menuGeometry(page,tag+'-confirm',0);await page.screenshot({path:path.join(out,`${tag}-confirm.png`)})
      await page.waitForTimeout(600);await button.click()
      await page.locator('.farm-land[data-slot="1"][data-soil="1"]').waitFor()
      assert.deepEqual(sent(),[{slot:1,soil:0}])
      // The next level is a new decision with its own price; now it needs 8000 and 8000 are left.
      await page.waitForFunction(text=>document.querySelector('.farm-menu [data-tool="upgrade"]')?.innerText===text,label('upgrade',2))
      await button.click()
      assert.equal(await alert(),label('upgradeConfirm',2,{n:2})+T.menu.upgradeFaster.replace('{n}','10')+T.menu.upgradeNext)
      await menuGeometry(page,tag+'-confirm-long',0)
      await closeMenu(page)
      assert.equal(sent().length,1,'closing the menu cancels')
      // Black soil to golden costs 25000: greyed, with what is missing.
      await openPlot(page,6)
      assert.equal(await button.innerText(),label('upgradeShort',3,{n:17000}));assert.equal(await button.getAttribute('aria-disabled'),'true')
      await button.click({force:true})
      assert.equal(await alert(),T.menu.needCoins.replace('{n}','17000'))
      await layout(page,tag+'-short');await menuGeometry(page,tag+'-short');await page.screenshot({path:path.join(out,`${tag}-short.png`)})
      await closeMenu(page)
      await page.locator('.farm-land[data-slot="9"]').evaluate(e=>e.scrollIntoView({block:'center'}));await openPlot(page,9)
      assert.equal(await button.count(),0,'the best soil has no upgrade')
      await closeMenu(page)
      // Another device was faster: nothing is paid, and the menu shows the level the plot has now.
      mock.setCoins(33000);await page.reload({waitUntil:'networkidle'});await openPlot(page,3)
      mock.setPlot(3,plot(3,null,'empty',{soil:2}))
      await button.click();await page.waitForTimeout(600);await button.click()
      await page.waitForFunction(text=>document.querySelector('.farm-menu [data-tool="upgrade"]')?.innerText===text,label('upgrade',3))
      assert.equal(await alert(),D.errors.PLOT_CHANGED)
      // The last level takes the button away: focus stays in the menu, so Escape still closes it.
      await button.click();await page.waitForTimeout(600);await button.click();await button.waitFor({state:'detached'})
      assert.deepEqual(sent(),[{slot:1,soil:0},{slot:3,soil:1},{slot:3,soil:2}])
      assert.ok(await page.evaluate(()=>document.querySelector('.farm-menu').contains(document.activeElement)),'focus stays in the menu')
      // While the answer is still being read back the menu stays open, whatever is pressed.
      await page.locator('.farm-menu [data-tool="close"]:not([aria-disabled])').waitFor()
      await page.keyboard.press('Escape');await menu(page).waitFor({state:'detached'})
      assert.deepEqual(errors,[])
      console.log('PASS soil',lang,width,theme)
    } finally { await context.close() }
  }
}
// A long press on empty ground sows all of it: finger, mouse and Shift+Enter. A tap, a scroll and a planted plot stay what they were.
async function holdCase() {
  for (const width of [390,1440]) for (const theme of ['light','dark']) {
    const touch=width===390,context=await browser.newContext({viewport:{width,height:touch?844:1000},hasTouch:touch,isMobile:touch,reducedMotion:'reduce'})
    try {
      const mock=await setup(context,'zh'),T=zh.farm,tag=`hold-${width}-${theme}`,t=(key,vars)=>translate('zh',key,vars)
      const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));await quietInit(page,'zh')
      await page.addInitScript(theme=>{localStorage.setItem('theme',theme);localStorage.setItem('farm.stolenSeen.v1:hidden_owner','9')},theme)
      mock.setTwelve();for (let i=0;i<12;i++) mock.setPlot(i,i<4?plot(i,['carrot','wheat','corn','sunflower'][i],i%2?'growing':'ripe'):plot(i,null,'empty',{soil:i%4}));mock.setCoins(6)
      await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
      const land=slot=>page.locator(`.farm-land[data-slot="${slot}"]`),sent=()=>mock.requests.filter(r=>r.endpoint==='plant_all').length
      const empty=()=>page.locator('.farm-land[data-state="empty"]').count(),settled=()=>page.waitForFunction(()=>document.querySelector('.farm-panel')?.getAttribute('aria-busy')==='false')
      const answer=text=>page.waitForFunction(text=>document.querySelector('.farm-harvest-all [role="status"]')?.innerText.replace(/\n+/g,'|')===text,text)
      await land(0).waitFor()
      const cdp=touch?await context.newCDPSession(page):null
      // `to` moves the finger while it is down; the press ends after `ms`.
      const press=async (slot,ms,to)=>{
        await land(slot).evaluate(e=>e.scrollIntoView({block:'center'}))
        const b=await land(slot).boundingBox(),x=b.x+b.width/2,y=b.y+b.height/2
        const at=(type,y)=>touch?cdp.send('Input.dispatchTouchEvent',{type,touchPoints:type==='touchEnd'?[]:[{x,y}]}):type==='touchStart'?page.mouse.move(x,y).then(()=>page.mouse.down()):type==='touchMove'?page.mouse.move(x,y):page.mouse.up()
        await at('touchStart',y);if(to)for(let n=1;n<=6;n++)await at('touchMove',y+to*n/6)
        await page.waitForTimeout(ms);await at('touchEnd',y+(to||0))
      }
      await page.screenshot({path:path.join(out,`${tag}-before.png`),fullPage:true})
      await press(5,80);await menu(page).waitFor();await page.keyboard.press('Escape');await menu(page).waitFor({state:'detached'})
      await press(5,700,60);await page.waitForTimeout(200)
      if (await menu(page).count()) {await page.keyboard.press('Escape');await menu(page).waitFor({state:'detached'})}
      if(touch){ // two fingers down: a pinch, not a press
        const b=await land(5).boundingBox(),one={id:0,x:b.x+b.width/2,y:b.y+b.height/2}
        await cdp.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[one]});await cdp.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[one,{id:1,x:one.x,y:one.y-200}]})
        await page.waitForTimeout(700);await cdp.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]})
      }
      assert.equal(sent(),0,`${tag}: no tap, moving finger or pinch plants`);assert.equal(await empty(),8);assert.equal(await menu(page).count(),0)
      await press(5,700)
      await answer([t('farm.plantAll.done',{count:6,crop:T.crop.wheat,cost:6}),t('farm.plantAll.skipped',{count:2})].join('|'));await settled()
      assert.equal(sent(),1,`${tag}: one press, one request`);assert.equal(await empty(),2);assert.equal(await menu(page).count(),0,`${tag}: letting go does not open the menu`)
      assert.equal(await page.evaluate(()=>String(getSelection())),'',`${tag}: nothing is selected`)
      await layout(page,tag);await page.screenshot({path:path.join(out,`${tag}-short.png`),fullPage:true})
      await press(10,700);await answer(t('errors.INSUFFICIENT_COINS',{need:1,have:0}));await settled();assert.equal(await empty(),2)
      mock.setCoins(5000)
      await land(10).locator('.farm-plot-tap').focus();await page.keyboard.down('Shift');await page.keyboard.down('Enter');await page.keyboard.down('Enter');await page.keyboard.up('Enter');await page.keyboard.up('Shift') // held: the second down is a repeat
      await answer(t('farm.plantAll.done',{count:2,crop:T.crop.wheat,cost:2}));await settled()
      assert.equal(sent(),3);assert.equal(await empty(),0);assert.equal(await menu(page).count(),0)
      assert.equal(await page.evaluate(()=>document.activeElement?.closest('.farm-land')?.dataset.slot),'10',`${tag}: focus stays on the plot`)
      await page.evaluate(()=>{document.activeElement.blur();scrollTo(0,0)});await page.screenshot({path:path.join(out,`${tag}-after.png`),fullPage:true})
      await press(0,700);await menu(page).waitFor();assert.equal(sent(),3,`${tag}: a planted plot has no long press`)
      assert.deepEqual(errors,[])
      console.log('PASS hold',width,theme)
    } finally { await context.close() }
  }
}
// Narrow phones, the coins-short path and the last-twelve-hours wilt.
async function narrowCases() {
  for (const [lang,width,height,mode] of [['zh',360,740,'ring'],['en',320,568,'scroll']]) {
    const D=lang==='zh'?zh:en,T=D.farm,tag=`${lang}-${width}-narrow`
    const context=await browser.newContext({viewport:{width,height},reducedMotion:'reduce'})
    try {
      const mock=await setup(context,lang)
      mock.unlockAll();mock.setCoins(3)
      mock.setPlot(2,plot(2,'carrot','ripe',{wither_at:iso(6*3600000)}))
      const page=await context.newPage(),errors=[]
      page.on('pageerror',e=>errors.push(String(e)))
      await quietInit(page,lang)
      await page.addInitScript(()=>localStorage.setItem('farm.stolenSeen.v1:hidden_owner','0'))
      await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
      await page.locator('.farm-land').first().waitFor()
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1),false,`${tag}: page overflow`)
      await openPlot(page,0)
      const g=await menuGeometry(page,tag+'-empty',10)
      assert.equal(g.mode,mode,`${tag}: menu mode`)
      if(mode==='scroll') assert.ok(g.row.scroll>g.row.client,'the seed row scrolls sideways')
      await page.screenshot({path:path.join(out,`${tag}-menu-empty.png`)})
      // Three coins: corn (20) is greyed, a tap sends nothing, says how many are missing and offers the warehouse.
      const before=mock.requests.length
      const wheat=page.locator('.farm-menu [data-seed="corn"]')
      assert.equal(await wheat.getAttribute('aria-disabled'),'true')
      await wheat.scrollIntoViewIfNeeded();await wheat.click({force:true})
      const short=await menu(page).getByRole('alert').innerText()
      assert.match(short,/\d+/,`${tag}: says how many coins are missing`)
      assert.ok(short.includes(T.menu.needCoins.split('{n}')[0].trim()),short)
      assert.equal(mock.requests.length,before,'a greyed seed sends no request')
      await menuGeometry(page,tag+'-coins-short',10)
      await page.screenshot({path:path.join(out,`${tag}-menu-coins-short.png`)})
      await menu(page).getByRole('button',{name:T.menu.goWarehouse,exact:true}).click()
      await menu(page).waitFor({state:'detached'})
      assert.equal(await page.locator('[data-tab="warehouse"] input').isChecked(),true)
      await page.locator('[data-tab="my"]').click()
      // Six hours before withering: the crop droops and the menu says how long is left.
      assert.match(await page.locator('.farm-land[data-slot="2"] .farm-crop-plant').first().getAttribute('style')||'',/skew/,`${tag}: wilting crop droops`)
      await openPlot(page,2)
      const wilt=await page.locator('.farm-menu').innerText()
      assert.ok(wilt.includes(T.detail.wilting.split('{time}')[0].trim()),`${tag}: wilt line in ${wilt}`)
      await menuGeometry(page,tag+'-ripe',0)
      await page.screenshot({path:path.join(out,`${tag}-menu-wilting.png`)})
      await closeMenu(page)
      assert.deepEqual(errors,[],`${tag}: no browser errors`)
      console.log('PASS narrow',lang,width)
    } finally { await context.close() }
  }
}
// Digging up the guide's carrot ends the guide without claiming a harvest.
async function uprootGuide() {
  const context=await browser.newContext({viewport:{width:390,height:844},reducedMotion:'reduce'})
  try {
    const mock=await setup(context,'en',true)
    const page=await context.newPage();await quietInit(page,'en')
    await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
    await menu(page).waitFor()
    await page.locator('.farm-menu [data-seed="carrot"]').click();await menu(page).waitFor({state:'detached'})
    await openPlot(page,0)
    await tool(page,'shovel').click();await page.waitForTimeout(600);await tool(page,'shovel').click()
    await page.locator('.farm-menu-seed').first().waitFor()
    assert.equal(mock.requests.filter(r=>r.endpoint==='uproot').length,1)
    await closeMenu(page);await page.waitForTimeout(500)
    assert.ok(!(await page.locator('#root').innerText()).includes(en.farm.tutorial.complete),'no harvest is announced after digging up')
    assert.equal(await menu(page).count(),0,'the guide does not reopen the menu')
    console.log('PASS guide uproot')
  } finally { await context.close() }
}
async function priceRefresh() {
  for (const width of [390, 1440]) {
    const context = await browser.newContext({viewport:{width,height:900},reducedMotion:'reduce'})
    try {
      const mock = await setup(context,'en')
      mock.failPrices()
      const page = await context.newPage(), errors = []
      page.on('pageerror',e=>errors.push(e.message))
      page.on('console',m=>{if(m.type()==='error'&&!(/Failed to load resource/.test(m.text())&&mock.expectedFailures.has(new URL(m.location().url||'http://local').pathname)))errors.push(m.text())})
      await quietInit(page,'en')
      await page.clock.install()
      await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
      await page.locator('[data-tab="prices"]').click()
      await page.getByRole('alert').filter({hasText:'Prices unavailable'}).waitFor()
      await page.getByRole('button',{name:en.farm.retry,exact:true}).click()
      await page.locator('.farm-prices tbody tr').first().waitFor()
      assert.equal(await page.locator('.farm-prices tbody tr').count(),12)
      const before = mock.requests.filter(r=>r.endpoint==='prices').length
      mock.setPricesDay('2026-12-20')
      await page.clock.fastForward(30001)
      await page.waitForFunction(()=>document.querySelector('.farm-prices caption')?.textContent.includes('2026-12-20'))
      assert.ok(mock.requests.filter(r=>r.endpoint==='prices').length>before,'visible polling refreshes the board')
      assert.deepEqual(errors,[])
      console.log('PASS prices retry/poll',width)
    } finally { await context.close() }
  }
}
// A purchase whose answer never arrives: locked while waiting, said plainly,
// and the next press repeats the same number instead of buying again.
async function purchaseRetry() {
  for (const [width, lang] of [[390, 'zh'], [1440, 'en']]) {
    const context = await browser.newContext({ viewport: { width, height: 900 } })
    try {
      await setup(context, lang)
      const page = await context.newPage(), T = lang === 'zh' ? zh.farm : en.farm
      const sent = []; let release, step = 0
      await context.route('**/api/farm/buy', async route => {
        sent.push(route.request().postDataJSON()); step++
        if (step === 1) { await new Promise(done => { release = done }); return route.abort() }
        return route.fallback()
      })
      await quietInit(page, lang)
      await page.goto(server.base + '/farm', { waitUntil: 'networkidle' })
      await page.locator('[data-tab="shop"]').click()
      const button = page.locator('[data-shop-item="fertilizer"] button')
      await button.evaluate(el => { el.click(); el.click(); el.click() })
      await page.waitForFunction(() => document.querySelector('[data-shop-item="fertilizer"] button').disabled)
      assert.equal(await button.innerText(), T.buying)
      assert.equal(await page.locator('.farm-shop button:not([data-xp-guide]):not(:disabled)').count(), 0, 'every buy button waits')
      if (width === 390) await page.screenshot({ path: path.join(out, `purchase-wait-${width}.png`) })
      release()
      await page.locator('.farm-notice').getByText(T.purchaseUnknown).waitFor()
      assert.equal(await page.locator('[data-shop-item="fertilizer"] .farm-shop-result').innerText(), T.purchaseUnknown, 'said next to the button too')
      assert.equal(sent.length, 1, 'three taps, one request')
      await page.screenshot({ path: path.join(out, `purchase-unknown-${width}.png`) })
      await button.click(); await page.locator('.farm-notice').getByText(T.saved, { exact: true }).waitFor()
      assert.equal(sent[1].token, sent[0].token, 'the same purchase is repeated')
      await button.click(); await page.waitForFunction(() => !document.querySelector('[data-shop-item="fertilizer"] button').disabled)
      await page.waitForTimeout(300)
      assert.equal(sent.length, 3); assert.notEqual(sent[2].token, sent[0].token, 'a new purchase gets a new number')
      console.log('PASS purchase retry', width)
    } finally { await context.close() }
  }
}
async function memberGate() {
  for (const role of ['user', 'admin', null]) for (const width of [390, 1440]) {
    const context = await browser.newContext({ viewport: { width, height: 900 } })
    try {
      if (role) await setup(context, 'en', false, role)
      else await mockApi(context, { loggedIn: false, user: null })
      const farmRequests = [], errors = []
      context.on('request', req => { if (new URL(req.url()).pathname.startsWith('/api/farm/')) farmRequests.push(req.url()) })
      const page = await context.newPage()
      page.on('pageerror', e => errors.push(e.message))
      await quietInit(page, 'en')
      await page.goto(server.base + '/farm', { waitUntil: 'networkidle' })
      assert.equal(await page.locator('.farm-page').count(), role ? 1 : 0, `${role}-${width}`)
      if (role) {   // the way in is the card on the games page
        await page.goto(server.base + '/fun/games', { waitUntil: 'networkidle' })
        for (const to of ['/farm', '/pet']) assert.ok(await page.locator(`a[href="${to}"]`).count(), `${to} entry shown`)
      } else {
        assert.equal(await page.locator('a[href="/pet"]').count(), 0, 'no pet entry for a guest')
        assert.notEqual(new URL(page.url()).pathname, '/farm'); assert.deepEqual(farmRequests, [], 'a guest reads no farm API')
      }
      assert.deepEqual(errors, [], 'no page errors')
      console.log('PASS farm gate', role || 'guest', width)
    } finally { await context.close() }
  }
}
// FARM_ONLY=zh-390-dark runs one combination while iterating; the gate is the full matrix.
const only=process.env.FARM_ONLY
try { for(const lang of ['en','zh'])for(const width of [390,1440])for(const theme of ['light','dark']){if(only&&only!==`${lang}-${width}-${theme}`)continue;await run(lang,width,theme);console.log('PASS',lang,width,theme);await tutorialFlow(lang,width,theme);console.log('PASS tutorial',lang,width,theme)} if(!only||only==='soil')await soilCase(); if(!only||only==='hold')await holdCase(); if(!only||only==='phases')await phases(); if(!only||only==='fit')await fitCase(); if(!only||only==='focus')await focusCase(); if(!only||only==='pits')await pitCase(); if(!only||only==='still')await stillCase(); if(!only||only==='motion')await motionCase(); if(!only||only==='narrow')await narrowCases(); if(!only||only==='rest'){await skipGuide(); await uprootGuide(); await priceRefresh(); await purchaseRetry(); await memberGate()} }
finally { await browser.close();await server.stop();await fs.writeFile(path.join(out,'report.json'),JSON.stringify(reports,null,2)+'\n');await fs.writeFile(path.join(out,'layout-report.json'),JSON.stringify(layoutReports,null,2)+'\n');await fs.writeFile(path.join(out,'menu-report.json'),JSON.stringify(menuReports,null,2)+'\n');await fs.writeFile(path.join(out,'tutorial-report.json'),JSON.stringify(tutorialReports,null,2)+'\n') }
console.log(`${reports.length}/8 farm UI combinations and ${tutorialReports.length}/8 full tutorials passed; 1 motion-on case, 2 narrow-phone menu cases, 6 soil cases, 4 long-press cases, skip/reload and uproot guide cases, 2 price retry/poll cases, 2 lost-answer purchases and 6 member/guest gates passed; screenshots: ${path.relative(process.cwd(),out)}`)
