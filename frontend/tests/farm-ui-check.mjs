// Full Chromium: 390/1440 x en/zh x light/dark; all API responses mocked.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { ensureServer, launchBrowser, loadPlaywright, mockApi, quietInit } from './smoke-lib.mjs'

if (!process.env.CHROME_PATH || /headless.shell/i.test(process.env.CHROME_PATH)) throw new Error('Set CHROME_PATH to full Chromium')
const out = process.env.SHOT_DIR || fileURLToPath(new URL('../../Doc/fix-shots/20261220-farm-prices/', import.meta.url))
await fs.mkdir(out, { recursive: true })
const server = await ensureServer({ port: 5204 })
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const reports = [], layoutReports = [], tutorialReports = []
const FRIEND = 'hidden_friend_handle', NAMELESS = 'hidden_nameless_handle'
const iso = offset => new Date(Date.now() + offset).toISOString()
const plot = (slot, crop = null, state = 'empty', extra = {}) => ({ slot, crop, state, planted_at: iso(-3600000), ready_at: crop ? iso(state === 'ripe' ? -3600000 : 3600000) : null, wither_at: crop ? iso(170000000) : null, yield_total: 10, yield_left: 10, crop_seq: 1, fertilizer_used: 0, protected_until: iso(-1800000), ...extra })
const cropRows = [
  ['carrot','veg',1,0,0,null], ['wheat','grain',2,2,50,null], ['soybean','oil',4,10,150,null], ['corn','grain',8,20,400,null],
  ['rapeseed','oil',12,30,800,null], ['sunflower','cash',16,40,1500,null], ['cotton','cash',24,60,3000,null],
  ['strawberry','fruit',3,4,null,2], ['watermelon','fruit',6,15,null,3], ['grape','fruit',10,25,null,4], ['mango','fruit',20,50,null,5], ['durian','fruit',48,500,null,6],
]
async function setup(context, lang, tutorial = false) {
  await mockApi(context, { user: { username: 'hidden_owner', display_name: 'Reader', role: 'horizon', lang } })
  const crops = cropRows.map(([slug,category,hours,seed,unlock_price,unlock_level], i) => ({ slug, category, hours, seed, unlock_price, unlock_level, yield: 10, base_price: i+1, today_price: i+1, is_hot: slug === 'wheat', unlocked: slug !== 'rapeseed', planted_now: ['carrot','sunflower','durian'].includes(slug) ? 1 : 0, limit: slug === 'durian' ? 1 : 3 }))
  const me = { plots: [plot(0), plot(1,'wheat','growing', { ready_at: iso(2300) }), plot(2,'carrot','ripe'), plot(3,'sunflower','ripe',{ protected_until: iso(1800000) }), plot(4,'durian','ripe',{ wither_at:null, durian:{ fruits_taken:2, next_fruit_at:iso(-3600000), cycle_ready:true } }), plot(5,'soybean','growing')], coins:5000, level:6, warehouse_count:23, warehouse_cap:200, unlocked:crops.filter(c=>c.unlocked).map(c=>c.slug), free_seeds:{durian:1}, items:{fertilizer:2}, steals_today:0, steal_cap:10, today:'2026-12-19' }
  let stock = [{crop:'carrot',quantity:10,today_price:1,is_hot:false},{crop:'wheat',quantity:8,today_price:2,is_hot:true},{crop:'grape',quantity:5,today_price:10,is_hot:false}]
  if (tutorial) {
    Object.assign(me, { plots: Array.from({length:6}, (_,slot)=>plot(slot,null,'empty',{crop_seq:0})), coins:0, level:1, warehouse_count:0, unlocked:['carrot'], items:{fertilizer:0} })
    stock = []
    crops.forEach(c=>{ c.planted_now=0; c.unlocked=c.slug==='carrot' })
  }
  const visitor = { owner:{username:FRIEND,display_name:'Friend Name'}, plots: [plot(0,'carrot','ripe',{stealable:true,stolen_by_me:false,yield_left:987654,yield_total:987654}),plot(1,'wheat','ripe',{stealable:false,stolen_by_me:false,protected_until:iso(1800000)}),plot(2,'corn','ripe',{stealable:false,stolen_by_me:true}),plot(3),plot(4,'durian','ripe',{stealable:true,wither_at:null,durian:{fruits_taken:1,next_fruit_at:iso(-3600000),cycle_ready:true}}),plot(5,'soybean','growing')], steals_today:0,steal_cap:10 }
  const requests = [], expectedFailures = new Set()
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
      if (endpoint === 'friends') return reply({friends:[{username:NAMELESS,display_name:null,has_ripe:false,ripe_count:0},{username:FRIEND,display_name:'Friend Name',has_ripe:true,ripe_count:1}]})
      if (endpoint.startsWith('u/') && denied) return reply({ok:false,code:'FARM_NOT_VISIBLE'},404)
      if (endpoint.startsWith('u/')) return reply({...visitor,owner:{...visitor.owner,display_name:endpoint.endsWith(NAMELESS)?'':'Friend Name'}})
      if (endpoint === 'log') return reply({events:[{id:1,actor:FRIEND,actor_display:'Friend Name',kind:'steal',slot:2,crop:'carrot',amount:1,created_at:iso(-3600000)},{id:2,actor:NAMELESS,actor_display:null,kind:'steal',slot:0,crop:'wheat',amount:1,created_at:iso(-7200000)},{id:3,actor:'hidden_owner',kind:'market_click',created_at:iso(-500000)}]})
    }
    await new Promise(r=>setTimeout(r,160))
    if (endpoint === 'plant' && failPlant) { failPlant=false; return reply({ok:false,code:'CROP_LIMIT_EXCEEDED',params:{limit:3}},400) }
    if (endpoint === 'plant') { me.plots[body.slot]=plot(body.slot,body.crop,'growing',tutorial?{planted_at:iso(0),ready_at:iso(60000),seconds_to_ready:60}:{}); crops.find(c=>c.slug===body.crop).planted_now++; return reply({...me,planted:me.plots[body.slot]}) }
    if (endpoint === 'harvest') {
      if (failHarvest) return reply({ok:false,code:'WAREHOUSE_FULL'},409)
      const crop=me.plots[body.slot].crop; if(tutorial)me.level=2; if(tutorial)stock=[{crop,quantity:10,today_price:1,is_hot:false}]; me.plots[body.slot]=plot(body.slot); me.warehouse_count+=10
      return reply({...me,gained:10,crop,farm_xp_awarded:true,xp_delta:5})
    }
    if (endpoint === 'steal' && denied) return reply({ok:false,code:'FARM_NOT_VISIBLE'},404)
    if (endpoint === 'steal') { visitor.plots[body.slot].stealable=false;visitor.plots[body.slot].stolen_by_me=true;visitor.steals_today++;me.steals_today++;me.warehouse_count++;return reply({gained:1,crop:'carrot',yield_left_hidden:true,steals_today:me.steals_today,warehouse_count:me.warehouse_count,farm_xp_awarded:false,xp_delta:0}) }
    if (endpoint === 'sell' && failSell) { failSell=false; return reply({ok:false,code:'NOT_ENOUGH_STOCK',params:{crop:'carrot',have:0}},400) }
    if (endpoint === 'sell') { const coins=stock.reduce((sum,i)=>sum+i.quantity*i.today_price,0);stock=[];me.warehouse_count=0;me.coins+=coins;return reply({...me,coins_gained:coins,sold:body.items}) }
    if (endpoint === 'use_item') { me.items.fertilizer--;me.plots[body.slot].fertilizer_used=1;return reply({...me,new_ready_at:me.plots[body.slot].ready_at}) }
    if (endpoint === 'buy') {
      if (body.item_type === 'plot') { me.plots.push(plot(me.plots.length));me.coins-=100 }
      if (body.item_type === 'fertilizer') { me.items.fertilizer++;me.coins-=20 }
      if (body.item_type === 'unlock') { me.unlocked.push(body.crop);crops.find(c=>c.slug===body.crop).unlocked=true;me.coins-=800 }
      return reply({...me,bought:body,cost:20})
    }
    throw new Error(`Unhandled farm mock: ${req.method()} ${endpoint}`)
  })
  return {requests,expectedFailures,failPrices:()=>{failPrices=true},setPricesDay:day=>{me.today=day},setTutorialReady:()=>{tutorialReady=true},deny:()=>{denied=true},setReady:()=>{ready=true},failHarvest:()=>{failHarvest=true},setTwelve:()=>{while(me.plots.length<12)me.plots.push(plot(me.plots.length));me.plots[11]=plot(11,null,'withered_cleared')}}
}
async function layout(page,label) {
  // Measure settled colors after shared button enable/disable transitions.
  await page.evaluate(async () => {
    const animations = document.getAnimations().filter(animation => animation instanceof CSSTransition || animation.effect?.target?.closest?.('[role="dialog"]'))
    await Promise.all(animations.filter(animation => animation.effect?.getComputedTiming().iterations !== Infinity).map(animation => animation.finished.catch(() => {})))
  })
  const text=(await page.locator('.farm-page, .farm-sheet').allTextContents()).join('\n')
  const visibleText = (await page.locator('.farm-page, [role="dialog"]').allInnerTexts()).join('\n')
  assert.doesNotMatch(visibleText, /\{\w+\}/, `${label}: unresolved visible placeholder`)
  for(const hidden of [FRIEND,NAMELESS,'hidden_owner','987654']) assert.ok(!text.includes(hidden), `${label}: private field leak ${hidden}`)
  const result=await page.evaluate(()=>{
    const rgb=c=>{const n=c.match(/[\d.]+/g)?.map(Number)||[0,0,0];return [...n.slice(0,3).map(v=>c.startsWith('color(srgb')?v*255:v),n[3]??1]}
    const blend=(a,b)=>[...a.slice(0,3).map((v,i)=>v*a[3]+b[i]*(1-a[3])),1]
    const lum=c=>c.slice(0,3).map(v=>v/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4).reduce((s,v,i)=>s+v*[.2126,.7152,.0722][i],0)
    const ratio=el=>{const chain=[];for(let n=el;n;n=n.parentElement)chain.unshift(n);const bg=chain.reduce((b,n)=>blend(rgb(getComputedStyle(n).backgroundColor),b),[255,255,255,1]);const fg=blend(rgb(getComputedStyle(el).color),bg);return(Math.max(lum(fg),lum(bg))+.05)/(Math.min(lum(fg),lum(bg))+.05)}
    const nodes=[...document.querySelectorAll('.farm-ui h1,.farm-ui h2,.farm-ui h3,.farm-ui button,.farm-ui p,.farm-ui span,.farm-ui small,.farm-ui time,.farm-ui label,.farm-ui strong,.farm-prices caption,.farm-prices th,.farm-prices td,[role="dialog"] button,[role="dialog"] .modal-title,[role="dialog"] .modal-body p')].filter(e=>e.getClientRects().length&&e.textContent.trim()&&!e.closest('svg'))
    return {root:!!document.querySelector('#root')?.textContent.trim(),overflow:document.documentElement.scrollWidth>innerWidth+1,clipped:[...document.querySelectorAll('.farm-plot,.farm-row,.farm-row-copy,.farm-prices th,.farm-prices td')].filter(e=>e.scrollWidth>e.clientWidth+1).map(e=>e.className),dialogButtons:[...document.querySelectorAll('[role="dialog"] .modal-footer button')].filter(e=>e.getClientRects().length).map(e=>({text:e.textContent.trim(),ratio:+ratio(e).toFixed(2),color:getComputedStyle(e).color,background:getComputedStyle(e).backgroundColor})),lowContrast:nodes.map(e=>({text:e.textContent.trim().slice(0,70),ratio:+ratio(e).toFixed(2)})).filter(e=>e.ratio<4.5),minContrast:Math.min(...nodes.map(ratio))}
  })
  assert.ok(result.root&&!result.overflow,`${label}: root/overflow ${JSON.stringify(result)}`)
  assert.deepEqual(result.clipped,[],`${label}: clipped cards`)
  assert.deepEqual(result.lowContrast,[],`${label}: contrast`)
  for (const button of result.dialogButtons) assert.ok(button.ratio >= 4.5, `${label}: dialog button ${button.text} contrast ${button.ratio}`)
  layoutReports.push({ label, ...result, minContrast: +result.minContrast.toFixed(2) })
  return result
}
async function assertWallet(page, label) {
  const snapshot = await page.locator('.farm-wallet').ariaSnapshot()
  assert.equal(snapshot.split(label).length, 2, `Actual balance appears once in accessibility tree: ${snapshot}`)
}
async function run(lang,width,theme) {
  const tag=`${lang}-${width}-${theme}`,D=lang==='zh'?zh:en,T=D.farm
  const context=await browser.newContext({viewport:{width,height:width===390?844:1000},reducedMotion:'reduce'})
  try {
    const mock=await setup(context,lang)
    const page=await context.newPage(),errors=[]
    page.on('pageerror',e=>errors.push(String(e)))
    // Only deliberately injected contract errors may emit an HTTP console line.
    page.on('console',m=>{if(m.type()==='error'&&!(/Failed to load resource/.test(m.text())&&mock.expectedFailures.has(new URL(m.location().url || 'http://local').pathname)))errors.push(m.text())})
    await quietInit(page,lang)
    await page.addInitScript(theme=>localStorage.setItem('theme',theme),theme)
    await page.goto(server.base+'/farm',{waitUntil:'networkidle'})
    await page.locator('.farm-plot').first().waitFor()
    await assertWallet(page, T.coins.replace('{n}', '5000'))
    assert.equal(await page.locator('.farm-plot').count(),6)
    assert.equal(await page.locator('.farm-grid').evaluate(e=>getComputedStyle(e).gridTemplateColumns.split(' ').length),width===390?2:6)
    const tabColors = await page.locator('.farm-tabs').evaluate(el => ({
      active: getComputedStyle(el.querySelector('[aria-pressed="true"]')).backgroundColor,
      inactive: getComputedStyle(el.querySelector('[aria-pressed="false"]')).backgroundColor,
    }))
    assert.notEqual(tabColors.active, tabColors.inactive, `${tag}: shared exclusions preserve active-tab styling`)
    const shot=async suffix=>page.screenshot({path:path.join(out,`${tag}-${suffix}.png`),fullPage:true})
    await layout(page,tag)
    await shot('my')
    const tab=async key=>{
      await page.locator('.farm-tabs button').filter({hasText:T.tabs[key]}).click()
      assert.equal(await page.locator('.farm-notice').innerText(), '', `${tag}: tab switch clears stale notice`)
    }
    const settled=()=>page.waitForFunction(()=>document.querySelector('.farm-panel')?.getAttribute('aria-busy')==='false')
    await page.waitForFunction(label=>document.querySelector('[data-slot="1"]')?.textContent.includes(label),T.state.checking)
    assert.equal(await page.locator('[data-slot="1"] button').isDisabled(),true)
    assert.equal(await page.locator('[data-slot="1"] .farm-plot-action').textContent(),T.inspect)
    const before=mock.requests.filter(r=>r.endpoint==='me').length
    mock.setReady()
    await page.evaluate(()=>window.__hzFakeSocket.receive('farm_ripe',{count:1,slots:[1],day:'2026-12-19'}))
    await page.waitForFunction(label=>document.querySelector('[data-slot="1"] .farm-plot-action')?.textContent===label,T.harvest)
    assert.ok(mock.requests.filter(r=>r.endpoint==='me').length>before)
    await page.locator('[data-slot="0"] button').click()
    await page.getByRole('dialog').waitFor()
    const plantClose = page.getByRole('dialog').locator('.btn-close')
    assert.ok(await plantClose.isVisible(), `${tag}: visible plant close control`)
    assert.notEqual(await plantClose.evaluate(el=>getComputedStyle(el).backgroundImage), 'none', `${tag}: plant close icon must not be erased`)
    await layout(page,tag+'-plant')
    await page.locator('.farm-plant-list .farm-row').first().locator('button').click()
    await page.getByRole('dialog').getByRole('alert').filter({hasText:D.errors.CROP_LIMIT_EXCEEDED.replace('{limit}','3')}).waitFor();await settled()
    await page.locator('.farm-plant-list .farm-row').first().locator('button').evaluate(b=>{b.click();b.click()})
    await page.getByRole('dialog').waitFor({state:'detached'});await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='plant').length,2,'One failed attempt plus one guarded double click')
    await page.locator('[data-slot="2"] button').click()
    await page.waitForFunction(label=>document.querySelector('.farm-notice')?.textContent.includes(label),T.xp.replace('{n}','5'))
    await settled()
    assert.equal(await page.locator('.farm-fx--harvest').first().evaluate(el=>getComputedStyle(el).animationName),'none','reduced-motion success remains static')
    await page.locator('[data-slot="5"] .farm-plot-tap').click()
    await page.getByRole('button',{name:T.fertilize+' · '+T.plot.replace('{n}','6'),exact:true}).click();await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='use_item').length,1)
    await tab('shop')
    await page.locator('.farm-shop .farm-row').first().waitFor()
    await layout(page,tag+'-shop');await shot('shop')
    await page.locator('.farm-shop .farm-row').filter({hasText:T.crop.rapeseed}).getByRole('button').click();await settled()
    await page.locator('.farm-shop .farm-row').filter({hasText:T.fertilizerInfo.replace('{minutes}','60').replace('{n}','1')}).getByRole('button').click();await settled()
    await page.locator('.farm-shop .farm-row').filter({hasText:T.nextPlot.replace('{n}','7')}).getByRole('button').click();await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='buy').length,3)
    await tab('prices')
    await page.locator('.farm-prices tbody tr').first().waitFor()
    assert.equal(await page.locator('.farm-prices tbody tr').count(), 12)
    for (const [i, [slug]] of cropRows.entries()) {
      const row = page.locator(`.farm-prices tr[data-crop="${slug}"]`)
      assert.ok((await row.locator('th').innerText()).includes(T.crop[slug]))
      assert.equal(await row.locator('svg').count(), 1)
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
    await tab('friends')
    await page.getByRole('button',{name:T.visit,exact:true}).first().waitFor()
    assert.match(await page.locator('.farm-panel .farm-row').first().innerText(),/Friend Name/)
    assert.equal(await page.locator('.farm-panel .farm-row').first().locator('p').innerText(), lang === 'en' ? '1 ripe plot' : T.friendRipe.replace('{n}','1'))
    await layout(page,tag+'-friends')
    await page.getByRole('button',{name:T.visit,exact:true}).first().click()
    await page.locator('.farm-grid').waitFor()
    assert.equal(await page.locator('[data-slot="1"] button').isDisabled(),true)
    assert.equal(await page.locator('[data-slot="2"] button').isDisabled(),true)
    assert.ok((await page.locator('[data-slot="2"]').textContent()).includes(T.taken))
    await layout(page,tag+'-visitor');await shot('visitor')
    await page.locator('[data-slot="0"] button').evaluate(b=>{b.click();b.click()})
    await page.waitForFunction(label=>document.querySelector('.farm-notice')?.textContent.includes(label),T.gained.replace('{n}','1').replace('{crop}',T.crop.carrot));await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='steal').length,1)
    assert.equal(await page.locator('[data-slot="0"] button').isDisabled(),true)
    await page.getByRole('button',{name:T.backFriends,exact:true}).click()
    await page.getByRole('button',{name:T.visit,exact:true}).last().click()
    await page.locator('.farm-grid').waitFor()
    assert.ok((await page.locator('.farm-panel h2').textContent()).includes(D.common.member))
    await layout(page,tag+'-nameless')
    mock.deny()
    await page.locator('[data-slot="4"] button').click();await settled()
    await page.getByRole('alert').filter({hasText:D.errors.FARM_NOT_VISIBLE}).waitFor()
    assert.equal(await page.locator('.farm-grid').count(),0,'Revoked friend access clears cached plots')
    await tab('log')
    await page.locator('.farm-log li').first().waitFor()
    assert.equal(await page.locator('.farm-log li').count(),3)
    assert.equal(await page.locator('.farm-log li').filter({hasText:T.logMarket}).count(),1,'legacy Market logs still render')
    await layout(page,tag+'-log');await shot('log')
    await tab('my')
    mock.failHarvest()
    await page.locator('[data-slot="3"] button').click()
    await page.waitForFunction(label=>document.querySelector('.farm-notice')?.textContent===label,D.errors.WAREHOUSE_FULL);await settled()
    mock.setTwelve()
    await page.evaluate(()=>window.__hzFakeSocket.receive('farm_ripe',{count:1}))
    await page.waitForFunction(()=>document.querySelectorAll('.farm-plot').length===12)
    await layout(page,tag+'-twelve');await shot('twelve')
    assert.equal(await page.locator('.farm-crop-stem').first().evaluate(e=>getComputedStyle(e).animationName),'none')
    assert.deepEqual(await page.locator('.farm-page').evaluate(el=>el.getAnimations({subtree:true}).filter(a=>a.playState==='running').map(a=>a.animationName)),[],'reduced-motion has no running farm animations')
    await page.clock.setFixedTime(new Date('2026-12-20T00:00:00Z'))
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
    assert.equal(await page.locator('.farm-tutorial-target').getAttribute('data-slot'),'0')
    assert.equal(await page.evaluate(()=>localStorage.getItem('farm.tutorial.v1')),'active')
    await layout(page,tag+'-plant')
    await page.locator('[data-slot="0"] .farm-plot-tap').focus()
    await page.keyboard.press('Enter')
    await page.getByRole('dialog').waitFor()
    assert.equal(await page.locator('.farm-plant-list .farm-tutorial-target').count(),1)
    const plant=page.locator('.farm-plant-list .farm-tutorial-target button')
    assert.equal(await plant.evaluate(el=>el===document.activeElement),true,'carrot is preselected')
    const before=mock.requests.filter(r=>r.endpoint==='plant').length
    await plant.evaluate(el=>{el.click();el.click()})
    await guide('grow').waitFor();await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='plant').length-before,1)
    assert.match(await page.locator('[data-slot="0"] .farm-countdown').innerText(),/^0:(00:5[0-9]|01:0[01])$/)
    assert.equal(await page.locator('.farm-fx--plant').count(),2,'only server success emits sprout')
    assert.equal(await page.locator('.farm-fx--plot.farm-fx--plant svg').first().evaluate(el=>getComputedStyle(el).animationName),'farm-sprout')
    await page.screenshot({path:path.join(out,tag+'-grow.png'),fullPage:true})
    await page.reload({waitUntil:'networkidle'})
    await guide('grow').waitFor()
    // Advance only the cosmetic browser clock. The mocked server still says growing.
    const readyAt=await page.evaluate(()=>Date.now()+61000)
    await page.clock.setFixedTime(readyAt)
    await page.waitForFunction(()=>document.querySelector('[data-slot="0"] .farm-countdown')?.textContent==='0:00:00')
    await guide('grow').waitFor()
    assert.equal(await page.locator('[data-slot="0"] .farm-plot-tap').isDisabled(),true)
    assert.equal(mock.requests.filter(r=>r.endpoint==='harvest').length,0)
    mock.setTutorialReady()
    await page.evaluate(()=>window.__hzFakeSocket.receive('farm_ripe',{count:1}))
    await guide('harvest').waitFor()
    await layout(page,tag+'-ripe')
    await page.screenshot({path:path.join(out,tag+'-ripe.png'),fullPage:true})
    await page.locator('[data-slot="0"] .farm-plot-tap').focus()
    await page.keyboard.press('Space')
    await guide('sell').waitFor();await settled()
    assert.equal(mock.requests.filter(r=>r.endpoint==='harvest').length,1)
    assert.ok((await page.locator('.farm-xp-banner').innerText()).includes(T.xp.replace('{n}','5')))
    assert.equal((await page.locator('.farm-xp-banner').innerText()).split(T.fx.level.replace('{n}','2')).length,2,'level-up is shown once')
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
    await page.getByRole('button',{name:en.farm.tutorial.skip,exact:true}).click()
    assert.equal(await page.evaluate(()=>localStorage.getItem('farm.tutorial.v1')),'skipped')
    await page.reload({waitUntil:'networkidle'})
    assert.equal(await page.locator('.farm-tutorial').count(),0)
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
      await page.getByRole('button',{name:en.farm.tabs.prices,exact:true}).click()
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
async function closedBetaGate() {
  for (const role of ['user', 'admin']) for (const width of [390, 1440]) {
    const context = await browser.newContext({ viewport: { width, height: 900 } })
    try {
      await mockApi(context, { user: { username: 'beta-reader', display_name: 'Reader', role } })
      const farmRequests = [], errors = []
      context.on('request', req => { if (new URL(req.url()).pathname.startsWith('/api/farm/')) farmRequests.push(req.url()) })
      const page = await context.newPage()
      page.on('pageerror', e => errors.push(e.message))
      page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()) })
      await quietInit(page, 'en')
      await page.goto(server.base + '/farm', { waitUntil: 'networkidle' })
      assert.equal(new URL(page.url()).pathname, '/home', `${role}-${width}: farm redirects`)
      assert.equal(await page.locator('a[href="/farm"]').count(), 0, 'farm entry hidden')
      assert.equal(await page.locator('.farm-page').count(), 0, 'farm never mounts')
      assert.ok((await page.locator('#root').innerText()).trim(), 'redirect has content')
      assert.deepEqual(farmRequests, [], 'denied users do not read farm APIs')
      assert.deepEqual(errors, [], 'no browser errors')
      console.log('PASS closed beta', role, width)
    } finally { await context.close() }
  }
}
try { for(const lang of ['en','zh'])for(const width of [390,1440])for(const theme of ['light','dark']){await run(lang,width,theme);console.log('PASS',lang,width,theme);await tutorialFlow(lang,width,theme);console.log('PASS tutorial',lang,width,theme)} await skipGuide(); await priceRefresh(); await closedBetaGate() }
finally { await browser.close();await server.stop();await fs.writeFile(path.join(out,'report.json'),JSON.stringify(reports,null,2)+'\n');await fs.writeFile(path.join(out,'layout-report.json'),JSON.stringify(layoutReports,null,2)+'\n');await fs.writeFile(path.join(out,'tutorial-report.json'),JSON.stringify(tutorialReports,null,2)+'\n') }
console.log(`${reports.length}/8 farm UI combinations and ${tutorialReports.length}/8 full tutorials passed; skip/reload, 2 price retry/poll cases and 4 closed-beta gates passed; screenshots: ${path.relative(process.cwd(),out)}`)
