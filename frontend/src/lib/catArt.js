// The board of the cat puzzle as an ink and watercolour drawing: a wash per colour with
// pigment gathered at its edge, paper grain, and a hand-drawn line between two
// colours. Canvas only, no image files; the same board looks the same every time.
import { randomFrom } from './gomokuArt.js'

// One pigment per region letter, [r, g, b].
const DAY = [[104, 150, 207], [243, 194, 84], [136, 184, 102], [224, 126, 98], [172, 148, 212],
  [98, 190, 178], [240, 172, 186], [196, 160, 116], [226, 216, 176]]
const NIGHT = [[62, 98, 152], [184, 136, 46], [84, 126, 66], [164, 76, 58], [116, 92, 158],
  [48, 124, 118], [172, 98, 120], [126, 96, 66], [168, 152, 104]]
const INK = { day: [50, 40, 36], night: [14, 16, 26] }, PAPER = { day: [253, 249, 240], night: [30, 36, 54] }

/** Smooth noise in 0..1 with about `cells` blobs across the picture. */
function cloud(random, cells) {
  const w = cells + 2, grid = Float32Array.from({ length: w * w }, random)
  const ease = t => t * t * (3 - 2 * t)
  return (x, y) => {
    const gx = x * cells, gy = y * cells, i = Math.floor(gx), j = Math.floor(gy), u = ease(gx - i), v = ease(gy - j)
    const a = j * w + i, top = grid[a] + (grid[a + 1] - grid[a]) * u, low = grid[a + w] + (grid[a + w + 1] - grid[a + w]) * u
    return top + (low - top) * v
  }
}

/** Distance from a point in a cell to the nearest line of its region, in cells.
 *  `side(dr, dc)` tells whether the neighbour there is another colour. */
function toEdge(u, v, side) {
  const dr = v < .5 ? -1 : 1, dc = u < .5 ? -1 : 1
  const x = Math.min(u, 1 - u), y = Math.min(v, 1 - v), R = .2
  const row = side(dr, 0), col = side(0, dc)
  if (row && col) return x < R && y < R ? R - Math.hypot(R - x, R - y) : Math.min(x, y)
  if (row) return y
  if (col) return x
  return side(dr, dc) ? Math.hypot(x, y) : 1
}

export function paintBoard(canvas, { n, regions }, size, night) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  canvas.width = canvas.height = size
  const random = randomFrom([...regions].reduce((h, c) => Math.imul(h, 31) + c.charCodeAt(0) | 0, n))
  const mood = night ? 'night' : 'day', pigment = night ? NIGHT : DAY, ink = INK[mood], paper = PAPER[mood]
  const wobbleX = cloud(random, n * 3), wobbleY = cloud(random, n * 3), press = cloud(random, n * 5)
  const pool = cloud(random, n), bloom = cloud(random, n * 4), tooth = cloud(random, 170)
  const image = ctx.createImageData(size, size), px = image.data
  const colour = (r, c) => r < 0 || c < 0 || r >= n || c >= n ? '' : regions[r * n + c]
  const line = .026 * n ** .25, blur = 1.4 * n / size
  for (let y = 0, at = 0; y < size; y++) {
    for (let x = 0; x < size; x++, at += 4) {
      const fx = x / size, fy = y / size
      // A hand does not draw straight: the cell a pixel belongs to is looked up a little beside it.
      const gx = Math.min(n - 1e-6, Math.max(0, fx * n + (wobbleX(fx, fy) - .5) * .085))
      const gy = Math.min(n - 1e-6, Math.max(0, fy * n + (wobbleY(fx, fy) - .5) * .085))
      const c = Math.floor(gx), r = Math.floor(gy), u = gx - c, v = gy - r, own = regions[r * n + c]
      const d = toEdge(u, v, (dr, dc) => colour(r + dr, c + dc) !== own)
      const grain = (tooth(fx, fy) - .5) * .11 + (random() - .5) * .05
      // How much pigment lies here: a wash that is uneven, with a darker rim.
      const rim = Math.max(0, 1 - Math.abs(d - .1) / .07) * .13
      const load = .8 + (pool(fx, fy) - .5) * .36 + (bloom(fx, fy) - .5) * .16 + rim + grain
      const wet = d < .062 ? Math.max(0, (d - .035) / .027) : 1                  // a sliver of bare paper beside the ink
      const inner = Math.min(u, 1 - u, v, 1 - v)                                // the thin lines between cells of one colour
      const pencil = d > .1 && inner < .017 ? .3 * Math.min(1, press(fx, fy) * 1.5) : 0
      const half = line * (.55 + press(fx, fy) * .9)
      const stroke = Math.max(pencil, Math.min(1, Math.max(0, (half - d) / blur + .5)) * (.88 + grain))
      const hue = pigment[own.charCodeAt(0) - 65]
      for (let k = 0; k < 3; k++) {
        const dry = paper[k] * (1 + grain * .5)
        const t = Math.min(1.25, load) * wet
        const wash = dry + (hue[k] - dry) * t
        px[at + k] = wash + (ink[k] - wash) * stroke
      }
      px[at + 3] = 255
    }
  }
  ctx.putImageData(image, 0, 0)
}
