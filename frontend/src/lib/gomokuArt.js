// Drawn textures for the gomoku table: a laminated bamboo board, and what it
// stands on (a tatami mat by day, a walnut table at night). Canvas only, no
// image files; seeded, so the board has the same grain on every visit.

/** Seeded, so a drawing is the same on every visit. */
export function randomFrom(seed) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const BAMBOO = ['#dfb873', '#e6c384', '#d8ad66', '#e2bd7a', '#d2a55f', '#e9ca8f', '#dbb26d']

/** Bamboo laid in narrow upright strips: fibres, joints (the nodes of the
 *  cane), glue lines, then one lamp from the upper left. */
export function paintBamboo(canvas, size) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  canvas.width = canvas.height = size
  const random = randomFrom(20261224), u = size / 640
  let x = 0, last = -1
  while (x < size) {
    const w = (25 + random() * 9) * u
    let tone = Math.floor(random() * BAMBOO.length)
    if (tone === last) tone = (tone + 1) % BAMBOO.length
    last = tone
    ctx.fillStyle = BAMBOO[tone]
    ctx.fillRect(x, 0, w + 1, size)
    // The strip is very slightly round.
    const round = ctx.createLinearGradient(x, 0, x + w, 0)
    round.addColorStop(0, 'rgba(92,52,8,.16)')
    round.addColorStop(.22, 'rgba(255,240,200,.14)')
    round.addColorStop(.7, 'rgba(255,240,200,.02)')
    round.addColorStop(1, 'rgba(92,52,8,.14)')
    ctx.fillStyle = round
    ctx.fillRect(x, 0, w, size)
    // Fibres: long, thin, broken.
    for (let n = 0; n < 46; n++) {
      const fx = x + random() * w, y = random() * size * 1.2 - size * .2, length = (60 + random() * 300) * u
      ctx.strokeStyle = random() < .62 ? `rgba(112,66,16,${.05 + random() * .13})` : `rgba(255,243,208,${.06 + random() * .16})`
      ctx.lineWidth = (.35 + random() * .8) * u
      ctx.beginPath()
      ctx.moveTo(fx, y)
      ctx.quadraticCurveTo(fx + (random() - .5) * 1.6 * u, y + length / 2, fx + (random() - .5) * 1.2 * u, y + length)
      ctx.stroke()
    }
    // Joints, never level with the neighbour's.
    for (let y = (40 + random() * 210) * u; y < size; y += (215 + random() * 120) * u) {
      const shade = ctx.createLinearGradient(0, y - 13 * u, 0, y + 15 * u)
      shade.addColorStop(0, 'rgba(120,72,18,0)')
      shade.addColorStop(.42, 'rgba(120,72,18,.20)')
      shade.addColorStop(.5, 'rgba(84,46,8,.46)')
      shade.addColorStop(.56, 'rgba(255,240,196,.40)')
      shade.addColorStop(1, 'rgba(255,240,196,0)')
      ctx.fillStyle = shade
      ctx.fillRect(x, y - 13 * u, w, 28 * u)
      for (let n = 0; n < 7; n++) {
        ctx.fillStyle = `rgba(88,48,10,${.10 + random() * .2})`
        ctx.fillRect(x + random() * w, y + (random() * 12 - 9) * u, (.7 + random()) * u, (2 + random() * 6) * u)
      }
    }
    ctx.fillStyle = 'rgba(82,44,6,.34)'
    ctx.fillRect(x + w - .9 * u, 0, .9 * u, size)
    ctx.fillStyle = 'rgba(255,244,212,.30)'
    ctx.fillRect(x, 0, .8 * u, size)
    x += w
  }
  const lamp = ctx.createRadialGradient(size * .24, size * .1, 0, size * .24, size * .1, size * 1.25)
  lamp.addColorStop(0, 'rgba(255,248,222,.40)')
  lamp.addColorStop(.42, 'rgba(255,240,200,.06)')
  lamp.addColorStop(1, 'rgba(82,42,4,.32)')
  ctx.fillStyle = lamp
  ctx.fillRect(0, 0, size, size)
  // Lacquer: one soft diagonal reflection.
  const sheen = ctx.createLinearGradient(0, size * .1, size, size * .72)
  sheen.addColorStop(.30, 'rgba(255,255,255,0)')
  sheen.addColorStop(.42, 'rgba(255,255,255,.13)')
  sheen.addColorStop(.47, 'rgba(255,255,255,.05)')
  sheen.addColorStop(.52, 'rgba(255,255,255,.10)')
  sheen.addColorStop(.64, 'rgba(255,255,255,0)')
  ctx.fillStyle = sheen
  ctx.fillRect(0, 0, size, size)
}

function paintTatami(ctx, size) {
  const random = randomFrom(77)
  ctx.fillStyle = '#c3bd8c'
  ctx.fillRect(0, 0, size, size)
  const rush = 4, warp = 32
  for (let y = 0; y < size; y += rush) {
    for (let x = 0; x < size; x += warp) {
      const over = ((x / warp) + (y / rush)) % 2 === 0, tint = random() * 12
      const g = ctx.createLinearGradient(0, y, 0, y + rush)
      g.addColorStop(0, `rgba(${240 - tint},${236 - tint},${196 - tint},${over ? .62 : .34})`)
      g.addColorStop(1, `rgba(${116 + tint},${112 + tint},66,${over ? .42 : .52})`)
      ctx.fillStyle = g
      ctx.fillRect(x, y, warp, rush)
      if (random() < .16) {
        ctx.fillStyle = `rgba(${random() < .5 ? '128,134,72' : '232,214,150'},.30)`
        ctx.fillRect(x, y, warp * (1 + Math.floor(random() * 2)), rush)
      }
    }
  }
  for (let x = 0; x < size; x += warp) {
    ctx.fillStyle = 'rgba(78,74,38,.20)'
    ctx.fillRect(x, 0, 1.5, size)
    ctx.fillStyle = 'rgba(255,252,224,.20)'
    ctx.fillRect(x + 2, 0, 1.5, size)
  }
}

function paintWalnut(ctx, size) {
  const random = randomFrom(4242), plank = size / 4
  for (let p = 0; p < 4; p++) {
    const y0 = p * plank
    ctx.save()
    ctx.beginPath(); ctx.rect(0, y0, size, plank); ctx.clip()
    ctx.fillStyle = ['#3a261a', '#432c1d', '#352217', '#3f291b'][p]
    ctx.fillRect(0, y0, size, plank)
    // Whole periods across the tile, so it repeats without a seam.
    const wave = 1 + Math.floor(random() * 2), phase = random() * 6.28, swing = 5 + random() * 9
    for (let n = 0; n < 60; n++) {
      const base = y0 + (n / 60) * (plank + 30) - 15 + random() * 4
      ctx.strokeStyle = random() < .6 ? `rgba(14,7,3,${.14 + random() * .3})` : `rgba(196,136,84,${.05 + random() * .12})`
      ctx.lineWidth = .5 + random() * 1.6
      ctx.beginPath()
      for (let x = 0; x <= size; x += 16) {
        const y = base + Math.sin(phase + (x / size) * Math.PI * 2 * wave) * swing + Math.sin((x / size) * Math.PI * 6) * 1.5
        if (x) ctx.lineTo(x, y); else ctx.moveTo(x, y)
      }
      ctx.stroke()
    }
    ctx.restore()
    ctx.fillStyle = 'rgba(0,0,0,.55)'
    ctx.fillRect(0, y0, size, 2)
    ctx.fillStyle = 'rgba(255,206,150,.08)'
    ctx.fillRect(0, y0 + 2, size, 1.5)
  }
}

/** One stroke of a wide ink brush: hundreds of bristles that start together,
 *  run dry at the end and leave gaps along the edges. */
function paintBrush(ctx, w, h) {
  const random = randomFrom(88), bristles = 230
  ctx.lineCap = 'round'
  for (let n = 0; n < bristles; n++) {
    const across = n / (bristles - 1), off = across * 2 - 1, edge = off * off
    const y = h * (.13 + across * .74)
    const from = w * (.035 + edge * .05 + random() * .025), to = w * (.985 - edge * .07 - random() * .13)
    const bend = h * .05 * (1 - edge * .4), wobble = (random() - .5) * 5
    ctx.lineWidth = 2.2 + random() * 3.4
    // Dry bristles let the board through; most of them sit near the edges.
    const dry = random() < .07 + edge * .3
    ctx.setLineDash(dry ? [w * (.1 + random() * .3), w * (.004 + random() * .02), w * (.05 + random() * .2), w * (.01 + random() * .03)] : [])
    ctx.strokeStyle = `rgba(${22 + random() * 14},${14 + random() * 8},${9 + random() * 5},${dry ? .62 : .95})`
    ctx.beginPath()
    ctx.moveTo(from, y + bend + wobble)
    ctx.bezierCurveTo(w * .3, y - bend, w * .66, y - bend * .5 + wobble, to, y + bend * .7)
    ctx.stroke()
  }
  ctx.setLineDash([])
  ctx.fillStyle = 'rgba(24,15,10,.92)'
  for (let n = 0; n < 16; n++) {
    ctx.beginPath()
    ctx.arc(w * (.8 + random() * .19), h * (.06 + random() * .88), 1 + random() * 3.4, 0, 7)
    ctx.fill()
  }
}

let brush
export function brushTexture() {
  if (brush === undefined) {
    const canvas = document.createElement('canvas')
    canvas.width = 1200; canvas.height = 480
    const ctx = canvas.getContext('2d')
    if (ctx) paintBrush(ctx, 1200, 480)
    brush = ctx ? canvas.toDataURL('image/png') : ''
  }
  return brush
}

const tables = {}
/** A repeating tile as a data: URL; drawn once per theme. '' where canvas is missing. */
export function tableTexture(dark) {
  const key = dark ? 'walnut' : 'tatami'
  if (tables[key] === undefined) {
    const canvas = document.createElement('canvas')
    canvas.width = canvas.height = 512
    const ctx = canvas.getContext('2d')
    if (ctx) (dark ? paintWalnut : paintTatami)(ctx, 512)
    tables[key] = ctx ? canvas.toDataURL('image/jpeg', .86) : ''
  }
  return tables[key]
}
