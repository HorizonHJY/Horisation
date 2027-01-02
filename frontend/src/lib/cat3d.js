/**
 * A small software 3D renderer for the pet-page cat: ellipsoids on a rig → RGBA pixels.
 * No WebGL and no DOM, so every browser and Node (tests, previews) get the same picture.
 * The cat is built facing +z, y up, one unit ≈ half a head. The coat and face are painted
 * per pixel in the cat's own coordinates, so turning, foreshortening and paws in front of
 * the face come for free. A different cat = a different `look`.
 */
export const BOX = { w: 7, h: 6.2, ground: 1.25 }    // the canvas, in cat units
const CAM = 0.33                                       // camera tilt, looking down (rad)
const CS = Math.cos(CAM), SN = Math.sin(CAM)
const OUT = 0.062                                      // outline width
const clamp = (v, a = 0, b = 1) => (v < a ? a : v > b ? b : v)
const step = (a, b, v) => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t) }
const lerp = (a, b, t) => a + (b - a) * t
const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k]
const norm = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l] }
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const mul = (m, v) => [0, 1, 2].map(i => m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2])   // m = three axes
const ID = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

/** Rotation axes for yaw (about y), then pitch (nose up), then roll. */
function rot(yaw, pitch, roll) {
  const [a, b, c, d, e, f] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch), Math.cos(roll), Math.sin(roll)]
  const Y = (v) => [a * v[0] + b * v[2], v[1], -b * v[0] + a * v[2]]
  const P = (v) => [v[0], c * v[1] + d * v[2], -d * v[1] + c * v[2]]
  const R = (v) => [e * v[0] - f * v[1], f * v[0] + e * v[1], v[2]]
  return ID.map(v => Y(P(R(v))))
}

/** The rig: pose numbers → a list of ellipsoids {c centre, m axes, r radii, k canonical centre, g group}. */
function build(p, S) {
  const out = []
  // The clips are written for the adult. A kitten's trunk and steps shrink around its feet,
  // while a raised paw keeps its place beside the head, which does not shrink.
  const low = (x, y, z) => [x * S.x, 0.19 + (y - 0.19) * S.y, z * S.z]
  const paw = (x, y, z) => { const a = low(x, y, z), k = step(0.45, 1.1, y); return a.map((v, i) => lerp(v, chest[i] + [x - p.cx, y - p.cy, z - p.cz][i], k)) }
  const put = (c, m, r, k, g = 0, solid = true) => out.push({ c, m, r, k, g, solid })
  // A tube along a quadratic curve; canon(t) is where that slice sits on the standing cat.
  const tube = (a, b, c, n, rad, canon, side = [1, 0, 0], g = 0, solid = true) => {
    for (let i = 0; i <= n; i++) {
      const t = i / n, s = 1 - t
      const q = [0, 1, 2].map(j => s * s * a[j] + 2 * s * t * b[j] + t * t * c[j])
      const T = norm([0, 1, 2].map(j => 2 * s * (b[j] - a[j]) + 2 * t * (c[j] - b[j])))
      const U = norm(cross(T, side))
      put(q, [norm(cross(U, T)), U, T], rad(t), canon(t), g, solid)
    }
  }
  // A lock of long fur: a flat tube (thin along `side`) that ends in a point, painted as the coat it grows from.
  const lock = (a, b, c, r, canon, side, g) => tube(a, b, c, 10, t => { const q = r * (1 - 0.85 * t); return [0.17 - 0.12 * t, q, q + 0.03] }, canon, side, g, false)
  const hip = low(p.hx, p.hy, p.hz), chest = low(p.cx, p.cy, p.cz)
  const mid = low(p.bend, (p.hy + p.cy) / 2 + p.arch, (p.hz + p.cz) / 2)
  tube(hip, mid, chest, 8, t => {
    const r = S.r * (0.66 - 0.1 * t + 0.11 * Math.sin(t * Math.PI))
    return [r * p.fat, r * (0.98 - 0.02 * t), r]
  }, t => [0, 1.02, lerp(-0.72, 0.62, t)])
  // Legs: joint on the trunk → knee → paw.
  const leg = (x, y, z, sx, front) => {
    const j = front ? add(chest, [sx * 0.3 * S.x, -0.12, 0.04]) : add(hip, [sx * 0.36 * S.x, -0.1, -0.02])
    const f = paw(x, y, z)
    const knee = [(j[0] + f[0]) / 2 + sx * 0.05, (j[1] + f[1]) / 2, (j[2] + f[2]) / 2 + (front ? 0.5 * step(1.35, 1.75, y) - 0.03 : 0.1)]   // a paw at the cheek brings its arm in front of the head
    const kz = front ? 0.62 : -0.72
    tube(j, knee, f, 7, t => { const r = S.r * (front ? lerp(0.31, 0.215, t) : lerp(0.44, 0.215, Math.sqrt(t))); return [r, r, r * (1.6 - 0.8 * t * t)] },
      t => [sx * 0.34, lerp(0.8, 0.2, t), kz, 1])
    const fwd = norm([sx * 0.06, clamp((y - 0.2) * 0.5, -0.6, 0.9), 1])
    const X = norm(cross([0, 1, 0], fwd))
    put(add(f, fwd, 0.1), [X, cross(fwd, X), fwd], [0.25 * S.r, 0.19 * S.r, 0.29 * S.r], [sx * 0.34, 0.1, kz + 0.1])
  }
  leg(p.ax, p.ay, p.az, 1, true); leg(p.bx, p.by, p.bz, -1, true)
  leg(p.dx, p.dy, p.dz, 1, false); leg(p.ex, p.ey, p.ez, -1, false)
  // Tail: a chain that keeps turning by tc (up) and tw (sideways) from its base direction.
  let q = add(hip, [0, 0.3, -0.42], S.r), up = p.tp, sw = p.ts
  for (let i = 0; i <= 17; i++) {
    const t = i / 17, r = 0.225 * S.r - S.taper * t + S.fluff * 0.2 * Math.sin(Math.PI * Math.pow(t, 0.75))
    const d = [Math.sin(sw) * Math.cos(up), Math.sin(up), -Math.cos(sw) * Math.cos(up)], X = [Math.cos(sw), 0, Math.sin(sw)]
    put(q, [X, cross(d, X), d], [r, r, r * (i === 17 ? 1 : 1.7)], [0, 9, t, 0, S.rings / (2.125 * S.tail)], 0, false)
    q = add(q, d, 0.125 * S.tail)
    up += p.tc / 17; sw += p.tw / 17
  }
  // Head and ears, in the head's own frame.
  const H = rot(p.hY, p.hP, p.hR), hc = add(chest, [p.nx, p.ny, p.nz], S.neck)
  const hp = (c, r, m = ID, k = c) => put(add(hc, mul(H, c)), m.map(v => mul(H, v)), r, k, 1)
  hp([0, 0.04, 0], [1.02, 0.84, 0.84]); hp([0.32, -0.17, 0.1], [0.76, 0.68, 0.76]); hp([-0.32, -0.17, 0.1], [0.76, 0.68, 0.76])
  hp([0, -0.36, 0.5], [0.4, 0.27, 0.42])
  if (S.fluff) {                                       // long coat: a deep chest with three points, three on each cheek
    const k = S.fluff, at = (o, x, y, z) => add(o, [x * S.x, y * S.neck, z * S.neck])
    put(at(chest, 0, 0.12, 0.2), ID, [0.66 * S.r, 0.6 * S.r, 0.5 * S.r], [0, 1.1, 0.8])
    for (const x of [0, 1, -1]) lock(at(chest, x * 0.28, 0, 0.36), at(chest, x * 0.36, -0.3, 0.68), at(chest, x * 0.38, -0.56 + Math.abs(x) * 0.16, 0.6), 0.3 * k, t => [x * 0.3, 1 - t * 0.5, 1], [0, 0, 1], 0)
    for (const s of [1, -1]) for (const [x, y, X, Y] of [[0.74, -0.06, 1.22, -0.3], [0.66, -0.26, 1.14, -0.56], [0.5, -0.4, 0.92, -0.8]]) {
      const a = [s * x, y, 0], c = [s * lerp(x, X, k), lerp(y, Y, k), -0.06]
      lock(...[a, [s * lerp(x, X, 0.55), lerp(y, Y, 0.35), 0], c].map(v => add(hc, mul(H, v))), 0.28, t => [lerp(a[0], c[0], t), lerp(y, c[1], t), -0.3], H[2], 1)
    }
  }
  for (const s of [1, -1]) {
    const spread = 0.42 + p.eo + (s > 0 ? p.el : p.er)
    const E = rot(s * 0.5, -0.12 - p.eb, -s * spread), tip = S.tuft ? 18 : 14
    for (let i = 0; i <= tip; i++) {
      const t = i / 14, w = lerp(0.42, 0.13, Math.pow(t, 1.15))
      const o = add([s * 0.54, 0.38, -0.02], mul(E, [-s * 0.06 * t, t * 0.68, 0]))
      put(add(hc, mul(H, o)), E.map(v => mul(H, v)), [w, t > 1 ? 0.09 : 0.17, lerp(0.24, 0.1, Math.min(t, 1))], [s * 20 - s * 0.06 * t, t * 0.68, 0], 1, false)
    }
  }
  // A ball of yarn, group 2, painted by its own winding.
  if (p.ball) {
    const m = rot(0, -p.bs, 0)
    put([p.bax, 0.34, p.baz], m, [0.34, 0.34, 0.34], [0, 0, 0], 2, false)
  }
  return out
}

const yarn = (x, y, z) => {
  const a = Math.abs(x) > 0.17 ? y + z * 0.4 : Math.abs(y) > 0.15 ? z - x * 0.5 : x + y * 0.3
  return 0.5 + 0.5 * Math.sin(a * 62)
}

/** Little floating marks: hearts and Z's, [kind, x, y, size, alpha] in cat units on the canvas. */
function mark([kind, mx, my, s, al], L, data, W, H, ox, oy, px) {
  const x0 = Math.floor(ox + (mx - s * 1.3) * px), x1 = Math.ceil(ox + (mx + s * 1.3) * px)
  const y0 = Math.floor(oy - (my + s * 1.3) * px), y1 = Math.ceil(oy - (my - s * 1.3) * px)
  for (let j = Math.max(0, y0); j <= Math.min(H - 1, y1); j++) for (let i = Math.max(0, x0); i <= Math.min(W - 1, x1); i++) {
    let x = ((i + 0.5 - ox) / px - mx) / s, y = ((oy - j - 0.5) / px - my) / s, d
    const aa = 0.75 / px / s
    if (kind === 'heart') {
      const ax = Math.abs(x); y += 0.12
      d = ax + y > 0.72 ? Math.hypot(ax - 0.4, y - 0.36) - 0.5 : Math.hypot(...((q) => [ax - q, y + 0.62 - q])(Math.max(0, (ax + y + 0.62) / 2))) * Math.sign(ax - y - 0.62)
    } else {
      x -= y * 0.12
      const diag = Math.abs((x - y) * 0.707)
      d = Math.max(Math.min(Math.abs(Math.abs(y) - 0.55), Math.abs(y) < 0.55 ? diag : 9), Math.abs(x) - 0.55) - 0.15
    }
    const f = step(aa, -aa, d), e = step(0.17 + aa, 0.17 - aa, d) * al
    if (e <= 0) continue
    const o = (j * W + i) * 4, a0 = data[o + 3] / 255, a = e + a0 * (1 - e), c = kind === 'heart' ? L.heart : L.line
    for (let k = 0; k < 3; k++) data[o + k] = ((255 + (c[k] - 255) * f) * e + data[o + k] * a0 * (1 - e)) / a
    data[o + 3] = a * 255
  }
}

/** How much of a pattern's ink (0–1) one point of fur takes, in canonical coordinates. `up` = 0–1, hips off the floor. */
const fur = (M, head, x, y, z, a, up) => (
  head ? (Math.abs(x) > 10 ? M.ear(Math.sign(x), y) : M.head(x, y, z, a))
    : y > 5 ? M.tail(z) : y > 1.75 ? M.body(0, 1.3, -1.2, a, up) : M.body(x, y, z, a, up))   // the middle one is the seam under the tail

const C = [0, 0, 0]
const mix = (c, k) => { if (k > 0) for (let i = 0; i < 3; i++) C[i] += (c[i] - C[i]) * (k > 1 ? 1 : k) }

/** The face, painted on the head in its own coordinates; aa = one pixel. Everything sits at z > 0. */
function face(p, L, x, y, z, aa) {
  const ink = L.ink || L.line
  // cheeks: two short whiskers a side
  const ax = Math.abs(x)
  for (let i = 0; i < 2; i++) {
    const t = (ax - 0.72) / 0.24, wy = -0.4 - i * 0.13 - t * (0.02 + i * 0.03)
    if (t > 0 && t < 1 && z > -0.02) mix(L.whisker || ink, 0.5 * step(aa + 0.012, 0.012 - aa, Math.abs(y - wy)))
  }
  if (z < 0.1) return
  for (const s of [-1, 1]) {
    const ex = x - s * L.eye.x, ey = y - L.eye.y, rx = L.eye.rx, ry = L.eye.ry
    if (Math.abs(ex) > rx + 0.1 || Math.abs(ey) > ry + 0.12) continue
    const open = clamp(p.open)
    if (open < 0.16 + 0.5 * p.joy) {                               // closed: one drawn arc, down for sleep, up for joy
      const u = ex / (rx * 0.86), d = Math.abs(ey + 0.04 - lerp(-1, 1, p.joy) * 0.12 * (0.55 - u * u))
      if (Math.abs(u) < 1.05) mix(ink, step(0.034 + aa, 0.034 - aa, d * 0.85) * step(1.05, 0.96, Math.abs(u)))
      continue
    }
    const k = Math.hypot(ex / rx, ey / ry), a2 = aa / rx
    const lid = ry * (2 * open - 1) + 0.1 * (1 - (ex / rx) ** 2) * (1 - open)   // upper lid line
    const vis = step(aa, -aa, ey - lid) * step(-ry * 1.4, -ry * 1.4 + 0.01, ey)
    if (k > 1 + a2 * 2) continue
    const inside = step(1 + a2, 1 - a2, k)
    if (vis > 0) {
      const inkRing = step(0.86 - a2, 0.86 + a2, k)
      const v = clamp((ey / ry + 1) / 2)
      const save = [C[0], C[1], C[2]]
      mix(L.iris[0], 1); mix(L.iris[1], step(0.95, 0.35, v)); mix(L.iris[2], step(0.5, 0.05, v) * 0.9)
      const gx = p.gx * 0.2, gy = p.gy * 0.2
      const pk = Math.hypot((ex / rx - gx) / (0.62 * p.pupil), (ey / ry - gy) / (0.66 * Math.max(p.pupil, 0.75)))
      mix(L.iris[0], 0.6 * step(1.35, 0.95, pk))
      mix(L.pupil, step(1 + a2, 1 - a2, pk))
      mix([255, 255, 255], step(1 + a2 * 4, 1 - a2 * 4, Math.hypot((ex / rx + 0.24 - gx * 0.6) / 0.2, (ey / ry - 0.3 - gy * 0.6) / 0.2)))
      mix([255, 236, 214], 0.75 * step(1 + a2 * 6, 1 - a2 * 6, Math.hypot((ex / rx - 0.24 - gx * 0.6) / 0.1, (ey / ry + 0.3 - gy * 0.6) / 0.1)))
      mix(L.pupil, 0.35 * step(0.12, 0, lid - ey))     // the lid's shadow
      mix(ink, inkRing)
      const o = inside * vis
      for (let i = 0; i < 3; i++) C[i] = save[i] + (C[i] - save[i]) * o
    }
    mix(ink, inside * step(0.03 + aa, 0.03 - aa, Math.abs(ey - lid)) * (open < 0.97 ? 1 : 0))
  }
  // nose, mouth
  const ny = y - L.nose
  const m = p.mouth, my = ny + 0.13
  if (m > 0.03) {
    const mw = 0.14 + 0.07 * m, mh = 0.07 + 0.17 * m, cy = my + mh * 0.85
    const k = Math.hypot(x / mw, cy / (mh * (cy > 0 ? 0.75 : 1)))
    if (k < 1.3) {
      mix(ink, step(1.16 + aa * 6, 1.16 - aa * 6, k))
      mix(L.mouth, step(1 + aa * 5, 1 - aa * 5, k))
      mix(L.tongue, step(1 + aa * 5, 1 - aa * 5, k) * step(1.05, 0.95, Math.hypot(x / (mw * 0.8), (cy + mh * 0.85) / (mh * 0.8))))
    }
  }
  if (ax < 0.3 && ny < 0.02 && ny > -0.4) {            // the soft ω, and the short line above it
    const u = (ax - 0.095) / 0.1, d = Math.abs(my + 0.05 * (1 - u * u))
    if (ax < 0.2) mix(ink, step(0.021 + aa, 0.021 - aa, d) * step(0.2, 0.185, ax))
    if (ny > -0.14) mix(ink, step(0.019 + aa, 0.019 - aa, ax))
  }
  const nk = Math.hypot(x / 0.115, (ny - 0.012 * (1 - (x / 0.1) ** 2)) / 0.068)
  if (nk < 1.5) {
    mix(ink, step(1.2 + aa * 9, 1.2 - aa * 9, nk)); mix(L.noseC, step(0.96 + aa * 9, 0.96 - aa * 9, nk))
    mix([255, 226, 226], 0.9 * step(1.2, 0.6, Math.hypot((x + 0.035) / 0.04, (ny - 0.03) / 0.018)))
  }
}

let buf = null
/**
 * Draw one frame. `px` = pixels per cat unit; returns { data, w, h } with straight-alpha RGBA.
 * The buffers are reused, so copy `data` before the next call if you need to keep it.
 */
export function render(p, L, px) {
  const W = Math.round(BOX.w * px), H = Math.round(BOX.h * px), N = W * H
  if (!buf || buf.N !== N) {
    buf = { N, data: new Uint8ClampedArray(N * 4), D: new Float32Array(N), Z: new Float32Array(N), G: new Uint8Array(N), A: new Float32Array(N * 7), S: new Float32Array(N) }
  }
  const { data, D, Z, G, A, S } = buf
  data.fill(0); D.fill(9); Z.fill(-99); A.fill(0); S.fill(0)
  const ox = W / 2, oy = H - BOX.ground * px
  px *= L.shape.size                                   // from here on, one unit of this cat
  const aa = 0.75 / px

  // Rig → world → camera. The lowest point always touches the floor; p.y is the jump on top.
  const R = rot(p.yaw, p.pitch, p.roll), prims = build(p, L.shape), up = step(0.7, 0.85, p.hy)
  let low = 99
  for (const e of prims) {
    e.c = mul(R, add(e.c, [0, -0.9, 0])); e.m = e.m.map(v => mul(R, v))
    e.ey = Math.hypot(e.m[0][1] * e.r[0], e.m[1][1] * e.r[1], e.m[2][1] * e.r[2])
    if (e.solid) low = Math.min(low, e.c[1] - e.ey)
  }
  const box = [W, H, 0, 0]
  for (const e of prims) {
    let [x, y, z] = e.c; y += p.y - low
    if (e.g === 2) y = e.r[1]
    else y = Math.max(y, e.ey)                 // the tail rests on the floor, never under it
    // soft contact shadow, light from the upper left
    const hgt = Math.max(0, y - e.ey), sa = (e.solid ? 0.1 : e.g ? 0 : 0.05) * Math.exp(-hgt * 1.3)
    if (sa > 0.01) {
      const rx = (Math.max(e.r[0], e.r[2]) * 1.25 + hgt * 0.15), ry = rx * 0.5
      const gx = x + 0.12 + hgt * 0.12, gy = -z * SN - 0.02
      const x0 = Math.max(0, Math.floor(ox + (gx - rx) * px)), x1 = Math.min(W - 1, Math.ceil(ox + (gx + rx) * px))
      const y0 = Math.max(0, Math.floor(oy - (gy + ry) * px)), y1 = Math.min(H - 1, Math.ceil(oy - (gy - ry) * px))
      for (let j = y0; j <= y1; j++) for (let i = x0; i <= x1; i++) {
        const u = ((i + 0.5 - ox) / px - gx) / rx, v = ((oy - j - 0.5) / px - gy) / ry, q = 1 - u * u - v * v
        if (q > 0) { const n = j * W + i; S[n] += (1 - S[n]) * sa * q * q }
      }
      box[0] = Math.min(box[0], x0); box[1] = Math.min(box[1], y0); box[2] = Math.max(box[2], x1); box[3] = Math.max(box[3], y1)
    }
    e.v = [x, y * CS - z * SN, y * SN + z * CS]
    e.a = e.m.map((m, i) => [m[0] / e.r[i], (m[1] * CS - m[2] * SN) / e.r[i], (m[1] * SN + m[2] * CS) / e.r[i]])
    const pad = OUT + 2 * aa, hx = Math.hypot(...e.m.map((m, i) => m[0] * e.r[i])) + pad
    const hy = Math.hypot(...e.m.map((m, i) => (m[1] * CS - m[2] * SN) * e.r[i])) + pad
    e.b = [Math.max(0, Math.floor(ox + (e.v[0] - hx) * px)), Math.max(0, Math.floor(oy - (e.v[1] + hy) * px)),
      Math.min(W - 1, Math.ceil(ox + (e.v[0] + hx) * px)), Math.min(H - 1, Math.ceil(oy - (e.v[1] - hy) * px))]
    box[0] = Math.min(box[0], e.b[0]); box[1] = Math.min(box[1], e.b[1]); box[2] = Math.max(box[2], e.b[2]); box[3] = Math.max(box[3], e.b[3])
  }

  // Pass 0: nearest surface + distance to the silhouette. Pass 1: blend the surfaces close behind it.
  // On screen an ellipsoid is q = d·Md < 1 around its centre, and its front is z = √((1 - q)/vv) - b/vv.
  for (let pass = 0; pass < 2; pass++) for (const e of prims) {
    const [a0, a1, a2] = e.a, vv = a0[2] * a0[2] + a1[2] * a1[2] + a2[2] * a2[2], soft = e.g ? 0.16 : 0.34, g = e.g, ez = e.v[2]
    const bx = (a0[0] * a0[2] + a1[0] * a1[2] + a2[0] * a2[2]) / vv, by = (a0[1] * a0[2] + a1[1] * a1[2] + a2[1] * a2[2]) / vv
    const xx = a0[0] * a0[0] + a1[0] * a1[0] + a2[0] * a2[0] - bx * bx * vv, yy = a0[1] * a0[1] + a1[1] * a1[1] + a2[1] * a2[1] - by * by * vv
    const xy = a0[0] * a0[1] + a1[0] * a1[1] + a2[0] * a2[1] - bx * by * vv
    // canonical y and z along this slice: a leg hangs down, the tail only has its length
    const [y1, y2, z1, z2] = e.k[3] ? [0, -e.r[2], e.r[1], 0] : [e.r[1], 0, 0, e.k[1] === 9 ? e.k[4] * e.r[2] : e.r[2]]
    for (let j = e.b[1]; j <= e.b[3]; j++) {
      const dy = (oy - j - 0.5) / px - e.v[1]
      let i0 = e.b[0], i1 = e.b[2]
      if (pass) {                                      // the exact span of this row
        const h = xy * xy * dy * dy - xx * (yy * dy * dy - 1)
        if (h <= 0) continue
        const r = Math.sqrt(h), c = ox + e.v[0] * px - 0.5
        i0 = Math.max(i0, Math.ceil(c + (-xy * dy - r) / xx * px)); i1 = Math.min(i1, Math.floor(c + (-xy * dy + r) / xx * px))
      }
      let n = j * W + i0, dx = (i0 + 0.5 - ox) / px - e.v[0]
      for (let i = i0; i <= i1; i++, n++, dx += 1 / px) {
        if (pass && G[n] !== g) continue
        const gx = xx * dx + xy * dy, gy = xy * dx + yy * dy, q = gx * dx + gy * dy
        if (q >= 4) continue
        if (!pass) {
          if (q < 1) {
            const z = ez + Math.sqrt((1 - q) / vv) - bx * dx - by * dy
            if (z > Z[n]) { Z[n] = z; G[n] = g }
          }
          if (q < 0.6) D[n] = -0.2
          else if (D[n] > -0.2) {
            const d = (q - 1) / (1 + 1 / Math.sqrt(q)) / Math.sqrt(gx * gx + gy * gy)
            if (d < D[n]) D[n] = d
          }
        } else if (q < 1) {
          const z = Math.sqrt((1 - q) / vv) - bx * dx - by * dy, w = 1 - (Z[n] - z - ez) / soft
          if (w > 0) {
            const k = w * w * w, o = n * 7
            const l0 = a0[0] * dx + a0[1] * dy + a0[2] * z, l1 = a1[0] * dx + a1[1] * dy + a1[2] * z, l2 = a2[0] * dx + a2[1] * dy + a2[2] * z
            const nx = a0[0] * l0 + a1[0] * l1 + a2[0] * l2, ny = a0[1] * l0 + a1[1] * l1 + a2[1] * l2, nz = a0[2] * l0 + a1[2] * l1 + a2[2] * l2
            const nl = k / Math.sqrt(nx * nx + ny * ny + nz * nz)
            A[o] += nx * nl; A[o + 1] += ny * nl; A[o + 2] += nz * nl; A[o + 6] += k
            A[o + 3] += k * (e.k[0] + l0 * e.r[0]); A[o + 4] += k * (e.k[1] + l1 * y1 + l2 * y2); A[o + 5] += k * (e.k[2] + l1 * z1 + l2 * z2)
          }
        }
      }
    }
  }

  // Shade.
  const around = (r) => [0, 1, 2, 3, 4, 5, 6, 7].map(i => { const a = i * Math.PI / 4, q = r * (i & 1 ? 1 : 0.55); return Math.round(Math.cos(a) * q) + Math.round(Math.sin(a) * q) * W })
  const near = around(Math.max(1.5, 0.05 * px)), wide = around(0.17 * px)
  for (let j = box[1]; j <= box[3]; j++) for (let i = box[0]; i <= box[2]; i++) {
    const n = j * W + i, d = D[n], body = step(OUT + aa, OUT - aa, d), sh = S[n]
    if (body <= 0 && sh <= 0) continue
    let dark = 0
    if (A[n * 7 + 6] > 0) {
      const o = n * 7, k = 1 / A[o + 6], z = Z[n]
      let nx = A[o] * k, ny = A[o + 1] * k, nz = A[o + 2] * k
      const nl = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz + 1e-6); nx *= nl; ny *= nl; nz *= nl
      const x = A[o + 3] * k, y = A[o + 4] * k, zc = A[o + 5] * k, head = G[n] === 1
      const ear = head && Math.abs(x) > 10
      dark = G[n] === 2 ? 0 : fur(L, head, x, y, zc, aa, up)
      const warm = L.warm && G[n] !== 2 ? fur(L.warm, head, x, y, zc, aa, up) : 0
      // light: broad and soft from the upper left, cool lilac in the shade
      const lit = clamp(0.56 - 0.3 * nx + 0.42 * ny + 0.2 * nz), rim = step(0.55, 0.05, nz)
      for (let c = 0; c < 3; c++) {
        let w = lerp(L.white[1][c], L.white[0][c], step(0.12, L.full, lit))
        if (warm) w = lerp(w, lerp(L.warm.ink[1][c], L.warm.ink[0][c], step(0.1, 1.08, lit)), warm)
        const b = lerp(L.black[1][c], L.black[0][c], step(0.1, 0.95, lit))
        C[c] = w + (b - w) * dark
      }
      if (G[n] === 2) { const s = yarn(x, y, zc) * (0.55 + 0.45 * lit); for (let c = 0; c < 3; c++) C[c] = lerp(L.yarn[1][c], L.yarn[0][c], s) }
      if (ear) {                                       // pink inner ear on the front face
        const ex = Math.abs(Math.abs(x) - 20 + 0.03), t = y / 0.68
        mix(L.pink, step(0.02, 0.1, zc) * step(0.02, -0.05, ex - lerp(0.3, 0.03, clamp(t + 0.02))) * step(0.92, 0.8, t) * 0.95)
      }
      mix(L.shade, L.rim * rim * (1 - dark))
      if (head && !ear) face(p, L, x, y, zc, aa)
      // creases: a line and a soft shadow where something nearer overlaps this point
      let line = 0, occ = 0
      const slope = Math.min(2.5, Math.sqrt(nx * nx + ny * ny) / Math.max(nz, 0.1))
      for (let r = 0; r < 8; r++) {                    // empty pixels are at z = -99, so they never count
        const m = n + near[r], f = n + wide[r]
        if (Z[m] > z) line = Math.max(line, G[m] !== G[n] ? step(0, 0.06, Z[m] - z) : step(0.2, 0.42, Z[m] - z - slope * 0.045))
        if (Z[f] > z) occ += step(0.05, 0.75, Z[f] - z - slope * 0.1)
      }
      mix(L.shade2, 0.09 * occ * (1 - dark * 0.4))
      mix(L.line, line * lerp(0.72, 0.6, dark))
    }
    // outline: brown on the white fur, near black beside the patches
    const o = n * 4, edge = A[n * 7 + 6] > 0 ? step(-aa, aa, d) : 1
    if (edge > 0 && body > 0) {
      let k = dark
      if (A[n * 7 + 6] <= 0) k = nearDark(n, W, L, A, G, up, Math.ceil(OUT * px) + 1)
      for (let c = 0; c < 3; c++) C[c] = lerp(C[c], lerp(L.line[c], L.lineDark[c], k), edge)
    }
    const al = body + sh * (1 - body)
    for (let c = 0; c < 3; c++) data[o + c] = (C[c] * body + L.shadow[c] * sh * (1 - body)) / al
    data[o + 3] = al * 255
  }
  for (const m of p.marks || []) mark(m, L, data, W, H, ox, oy, px)
  return { data, w: W, h: H }
}

/** Fur darkness of the closest painted pixel, for the outline just outside it. */
function nearDark(n, W, L, A, G, up, r) {
  for (let s = 1; s <= r; s++) for (let i = 0; i < 9; i++) {
    const m = n + s * (i % 3 - 1 + (Math.floor(i / 3) - 1) * W), k = A[m * 7 + 6]
    if (k > 0) {
      const x = A[m * 7 + 3] / k, y = A[m * 7 + 4] / k, z = A[m * 7 + 5] / k
      if (G[m] === 2) return 0
      return fur(L, G[m] === 1, x, y, z, 0.04, up)
    }
  }
  return 0
}

const none = () => 0, all = () => 1
/** 1 inside a blob, 0 outside; (cx, cy, cz) centre, (sx, sy, sz) squash, r radius. */
const blob = (x, y, z, cx, cy, cz, sx, sy, sz, r) => r - Math.hypot((x - cx) * sx, (y - cy) * sy, (z - cz) * sz)
const waveHead = (x) => 0.028 * Math.sin(x * 17) + 0.016 * Math.sin(x * 31 + 1)
const waveBody = (y, z) => 0.022 * Math.sin(y * 9 + z * 5) + 0.012 * Math.sin(z * 19 - y * 8)

/** Tabby markings. Forehead: the M, running back over the crown. Cheek: lines from the eye and along the jaw.
 *  Mackerel: a spine line, ribs that taper down the flank, rings on the legs. `w` softens the edges. */
const bar = (d, half, w = 0.025) => step(half + w, half - w, Math.abs(d))
const forehead = (x, y, z) => {
  const ax = Math.abs(x), back = z < 0.4 ? 1 : step(0.5, 0.56, y)
  return step(0.26, 0.34, y) * Math.max(bar(ax - Math.min(0.2, Math.max(0, 1.05 * (y - 0.3))), 0.048), bar(ax - 0.37 - 0.1 * (y - 0.3), 0.05), back * bar(ax, 0.038))
}
const cheek = (x, y, z) => {
  const t = Math.abs(x) - 0.72
  return step(0, 0.1, t) * Math.max(bar(y + 0.06 + 0.25 * t, 0.045), bar(y + 0.34 + 0.1 * t, 0.045)) * step(0.6, 0.3, z)
}
const mackerel = (x, y, z, w) => {
  const ax = Math.abs(x), leg = step(0.44, 0.4, y) * step(0.34, 0.24, Math.min(Math.abs(z - 0.62), Math.abs(z + 0.72)))
  const rib = Math.sin(z * 15 + 1.4 * Math.sin(y * 3.2 + 0.6)) - 0.15 - 1.1 * step(1.25, 0.62, y), ring = Math.sin(y * 52 - 10.9) - 0.1
  return Math.max(Math.max(step(1.5, 1.6, y), step(-1.05, -1.15, z) * step(1.15, 1.25, y)) * step(0.17, 0.1, ax), step(-w * 6, 0.1 + w * 6, rib) * (1 - leg) * step(0.8, 0.66, z), leg * step(-0.1, 0.25, ring) * step(0.17, 0.2, y))
}

/** What the cats share: paper white, warm black, brown line, amber eyes. A look overrides what differs.
 *  Each fur is [lit, shaded]; `full` is the light at which the white fur is fully lit. */
const BASE = {
  full: 0.8, rim: 0.16, white: [[255, 253, 250], [205, 191, 201]], black: [[92, 80, 84], [40, 33, 37]],
  shade: [196, 178, 192], shade2: [120, 92, 104], line: [112, 78, 76], lineDark: [40, 32, 36], shadow: [46, 35, 28],
  heart: [232, 104, 112], yarn: [[244, 150, 122], [176, 74, 66]],
  pink: [222, 152, 156], noseC: [233, 142, 148], mouth: [146, 52, 62], tongue: [240, 142, 146],
  iris: [[122, 62, 18], [214, 134, 32], [250, 196, 88]], pupil: [26, 18, 20],
  eye: { x: 0.46, y: -0.1, rx: 0.265, ry: 0.3 }, nose: -0.36,
  head: none, ear: none, body: none, tail: none,
  shape: { size: 1, x: 1, y: 1, z: 1, r: 1, neck: 1, tail: 1, taper: 0.03, fluff: 0, tuft: 0, rings: 0 },
}

/** A kitten of any breed: the same coat and clips on a small round trunk with short legs and a
 *  short pointed tail, under a head that stays big, with bigger eyes set lower. */
const KITTEN = {
  eye: { x: 0.47, y: -0.15, rx: 0.295, ry: 0.33 }, nose: -0.42,
  shape: { size: 0.86, x: 0.8, y: 0.66, z: 0.62, r: 0.84, neck: 0.9, tail: 0.55, taper: 0.09 },
}

/**
 * The breeds, by slug: this list is the breeds a member can choose. +x is the cat's own left, +z its front.
 * head / ear / body / tail say where the `black` ink goes over the `white` fur; `warm` is a second ink under it.
 */
export const LOOKS = {
  // One grey coat with a little blue in it, copper eyes, pale whiskers.
  blue: {
    ...BASE,
    full: 1.1, white: [[148, 158, 170], [56, 64, 76]], shade: [178, 190, 202], shade2: [38, 45, 55],
    line: [43, 49, 58], whisker: [236, 240, 244], pink: [226, 158, 160], noseC: [236, 148, 152],
    iris: [[120, 54, 10], [222, 122, 24], [255, 190, 74]],
  },
  // White; from the photos: a patch in front of the left ear, a dot on the forehead, patches on the
  // left hip, the back of the left thigh and under the tail, a dot on both heels, a dark tail.
  tuxedo: {
    ...BASE,
    head(x, y, z, a) {
      const d = Math.min((0.62 * (x - 0.46) + (y - 0.36)) * 0.85 + waveHead(x), x + 0.02 - 0.1 * (0.8 - y),
        0.8 * (z + 0.2 + 0.09 * Math.sin(y * 6 + 1) - 0.25 * Math.max(0, 0.45 - y)))
      const dot = 1 - Math.hypot((x + 0.17 - y * 0.02) / 0.062, (y - 0.5) / 0.1)
      return Math.max(step(-a, a, d), z > 0 ? step(-a * 9, a * 9, dot) : 0)
    },
    ear: (s, y) => (s > 0 ? step(0.34, 0.24, y) : 0),
    body(x, y, z, a, up) {
      const hip = blob(x, y, z, 0.6, 1.3, -0.42, 0.7, 1.05, 0.86, 0.33), thigh = blob(x, y, z, 0.56, 0.7, -1, 0.8, 1, 0.8, 0.27)
      const under = blob(x, y, z, 0.08, 1.02, -1.32, 0.85, 0.95, 0.5, 0.21)
      const heel = blob(Math.abs(x), y, z, 0.36, 0.25, -1, 1, 0.8, 0.45, 0.085) - (1 - up)     // folded under when the hips are down
      return step(-a, a, Math.max(hip, thigh, under, heel) + waveBody(y, z) * (y < 0.42 ? 0.3 : 1))
    },
    tail: all,
  },
  // White blaze, muzzle and legs; orange over the right eye, black by the left ear; orange then black down the left side.
  calico: {
    ...BASE,
    iris: [[62, 74, 16], [138, 158, 38], [206, 216, 96]],
    head: (x, y, z, a) => step(-a, a, Math.min(x - 0.2 + 0.16 * (y - 0.5), (0.45 * (x - 0.5) + (y - 0.2)) * 0.9) + waveHead(x + y)),
    ear: (s) => (s > 0 ? 1 : 0),
    body: (x, y, z, a) => step(-a, a, Math.max(blob(x, y, z, 0.5, 1.2, -0.72, 0.7, 0.75, 0.9, 0.4), blob(x, y, z, -0.4, 1.6, 0.05, 0.8, 0.8, 0.9, 0.3)) + waveBody(y, z)),
    tail: none,
    warm: {
      ink: [[255, 188, 106], [196, 104, 48]],
      head: (x, y, z, a) => step(-a, a, Math.min(-x - 0.2 + 0.1 * (y - 0.5), (y + 0.16 - 0.25 * (x + 0.5)) * 0.9) + waveHead(x - y)),
      ear: (s) => (s < 0 ? 1 : 0),
      body: (x, y, z, a) => step(-a, a, Math.max(blob(x, y, z, 0.55, 1.15, -0.1, 0.7, 0.75, 0.9, 0.36), blob(x, y, z, -0.5, 1.15, -0.75, 0.7, 0.8, 0.9, 0.42)) + waveBody(z, y)),
      tail: all,
    },
  },
  // Honey gold that darkens softly along the back, the crown and the end of the tail; cream below; green eyes. No stripes.
  golden: {
    ...BASE,
    full: 1.05, white: [[250, 208, 136], [186, 124, 62]], black: [[150, 106, 62], [78, 52, 34]],
    shade: [255, 236, 190], shade2: [116, 76, 40], line: [104, 70, 40], lineDark: [66, 44, 30],
    pink: [232, 164, 146], noseC: [214, 122, 104], iris: [[26, 82, 50], [74, 164, 92], [178, 226, 138]],
    head: (x, y, z) => 0.62 * step(0.18, 0.86, y - 0.25 * z),
    ear: (s, y) => 0.6 * step(0.1, 0.62, y),
    body: (x, y, z) => 0.8 * step(0.78, 1.8, y - 0.08 * z),
    tail: (t) => lerp(0.5, 1, step(0.3, 0.85, t)),
    warm: {
      ink: [[255, 246, 224], [222, 188, 146]],
      head: (x, y, z) => step(0.66, 0.26, Math.hypot(x * 0.8, (y + 0.56) * 1.15, (z - 0.8) * 0.6)),
      ear: none,
      body: (x, y, z) => Math.max(step(1.02, 0.2, y), step(0.6, 1.1, z) * step(1.6, 0.95, y)),
      tail: none,
    },
  },
  // Charcoal, never flat black: a lit top, a pale rim and a black line keep every part readable. Yellow-green eyes, four white mittens.
  black: {
    ...BASE,
    full: 1.15, rim: 0.5, white: [[104, 102, 110], [26, 25, 31]], shade: [150, 154, 172], shade2: [8, 8, 12],
    line: [16, 15, 20], whisker: [214, 214, 224], pink: [150, 104, 110], noseC: [96, 78, 84],
    iris: [[88, 92, 12], [206, 200, 44], [252, 244, 140]],
    warm: {
      ink: [[255, 254, 252], [186, 180, 196]],
      head: none, ear: none, tail: none,
      body: (x, y, z, a) => step(-a - 0.02, a + 0.02, Math.min(0.33 - y, Math.abs(x) - 0.12 + step(0.32, 0.2, y)) + 0.01 * Math.sin(x * 26 + z * 7)),
    },
  },
  // Cream, with a seal-brown mask, ears, feet and tail that fade into it; blue eyes.
  siamese: {
    ...BASE,
    full: 0.95, white: [[253, 243, 226], [208, 182, 162]], black: [[112, 84, 74], [50, 34, 32]],
    ink: [36, 22, 22], whisker: [240, 230, 218], pink: [150, 108, 100], noseC: [92, 62, 58], lineDark: [40, 26, 26],
    iris: [[30, 84, 160], [74, 156, 232], [186, 232, 255]],
    head: (x, y, z) => step(0.92, 0.5, Math.hypot(x * 0.92, (y + 0.2) * 1.05, (z - 0.85) * 0.7)),
    ear: (s, y) => step(-0.02, 0.22, y),
    body: (x, y) => step(0.5, 0.24, y),
    tail: (t) => step(0, 0.22, t),
    warm: {
      ink: [[226, 196, 164], [168, 132, 112]],
      head: none, ear: none, tail: () => 0.4,
      body: (x, y, z) => 0.55 * step(1.15, 1.65, y - 0.15 * z),
    },
  },
  // A big red-brown cat with a long coat: ruff, tufted ears, plumed tail. Soft broken stripes, cream bib, muzzle and feet.
  mainecoon: {
    ...BASE,
    shape: { ...BASE.shape, size: 1.05, r: 1.05, fluff: 1, tuft: 1, rings: 1 },
    full: 1.05, white: [[196, 142, 96], [108, 66, 46]], black: [[74, 50, 42], [34, 22, 22]],
    shade: [236, 200, 160], shade2: [70, 40, 30], line: [74, 44, 34], lineDark: [38, 24, 24], whisker: [250, 244, 234],
    pink: [214, 150, 132], noseC: [196, 108, 96], iris: [[92, 74, 12], [196, 164, 40], [246, 226, 120]],
    head: (x, y, z) => Math.max(0.9 * forehead(x, y, z), 0.8 * cheek(x, y, z) * step(-0.05, 0.3, z), 0.4 * step(0.2, 0.8, y - 0.4 * z)),
    ear: (s, y) => step(0.3, 0.7, y),
    body: (x, y, z) => Math.max(0.75 * mackerel(x, y, z, 0.05), 0.7 * step(1.25, 1.75, y)),
    tail: (t) => 0.35 + 0.6 * step(-0.2, 0.7, Math.sin(t * 30)) * (1 - step(0.7, 0.85, t)) + 0.65 * step(0.7, 0.85, t),
    warm: {
      ink: [[255, 246, 230], [214, 184, 164]],
      head: (x, y, z) => step(0.72, 0.42, Math.hypot(x * 0.8, (y + 0.56) * 1.05, (z - 0.8) * 0.6)),
      ear: none, tail: none,
      body: (x, y, z) => Math.max(step(0.4, 0.3, y), step(0.62, 0.78, z + 0.03 * Math.sin(x * 26))),
    },
  },
  // Li Hua: short olive-brown coat ruled with near-black stripes, an M on the forehead, rings on legs and tail; green eyes.
  tabby: {
    ...BASE,
    shape: { ...BASE.shape, r: 1.04, rings: 1 },
    full: 1.05, white: [[202, 174, 134], [112, 86, 66]], black: [[66, 54, 48], [30, 24, 24]],
    shade: [228, 212, 180], shade2: [66, 50, 38], line: [66, 50, 42], lineDark: [34, 26, 26], whisker: [248, 242, 230],
    pink: [214, 150, 136], noseC: [190, 104, 92], iris: [[64, 86, 18], [150, 178, 46], [222, 236, 128]],
    head: (x, y, z) => Math.max(forehead(x, y, z), cheek(x, y, z)),
    ear: (s, y) => 0.8 * step(0.25, 0.6, y),
    body: (x, y, z) => mackerel(x, y, z, 0.02),
    tail: (t) => Math.max(step(-0.1, 0.25, Math.sin(t * 36)), step(0.84, 0.9, t)),
    warm: {
      ink: [[250, 238, 214], [206, 180, 150]],
      head: (x, y, z) => step(0.66, 0.4, Math.hypot(x * 0.85, (y + 0.56) * 1.1, (z - 0.8) * 0.6)),
      ear: none, tail: none,
      body: (x, y, z) => 0.8 * Math.max(step(0.75, 0.4, y) * step(0.3, 0.1, Math.abs(x)), step(0.62, 0.9, z)),
    },
  },
  // Ragdoll: milk white and long-haired, soft grey-brown ears, mask and tail, a white blaze between blue eyes, white feet.
  ragdoll: {
    ...BASE,
    shape: { ...BASE.shape, size: 1.02, fluff: 0.9 },
    full: 0.92, white: [[255, 250, 243], [212, 196, 192]], black: [[142, 114, 106], [76, 56, 56]],
    line: [116, 88, 88], lineDark: [70, 54, 58], whisker: [250, 246, 242], pink: [226, 170, 168], noseC: [232, 150, 152],
    iris: [[36, 92, 176], [92, 170, 240], [204, 238, 255]],
    head: (x, y, z) => 0.92 * step(0.1, 0.34, Math.abs(x) - 0.3 * (0.3 - y)) * step(-0.52, -0.3, y) * step(-0.3, 0.15, z),
    ear: (s, y) => step(-0.05, 0.25, y),
    body: none,
    tail: (t) => step(0, 0.3, t),
    warm: {
      ink: [[236, 218, 198], [184, 158, 148]],
      head: none, ear: none, tail: none,
      body: (x, y, z) => 0.8 * step(1.05, 1.65, y - 0.2 * z),
    },
  },
}

/** The look of a breed at one stage of its life, for `render`. A cat whose breed was taken off the list is
 *  shown as the mascot until its owner picks another. */
export function lookOf(breed, stage) {
  const look = LOOKS[breed] || LOOKS.tuxedo
  return stage === 'kitten' ? { ...look, ...KITTEN, shape: { ...look.shape, ...KITTEN.shape } } : look
}
