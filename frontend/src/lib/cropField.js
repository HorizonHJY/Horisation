// Where the plants of one plot stand. Numbers only, no drawing.
//
// A plot's top is a square of 100 x 100 seen as a diamond. `u` runs along the
// furrows, `v` across them. `x` and `y` are that point in percent of the tile's
// box, whatever the tile's height: x = (u + v) / 2, y = 50 + (v - u) / 2.
// growing / ripe: the picture's width when the tile is 1200 wide. rows: the `v`
// of each row, `across` plants in it. The soil picture has ridges at 10, 35, 60 and
// 86; of three rows the middle one stands in a furrow.
const THREE = [10, 48, 86], TWO = [35, 60]
export const FIELDS = {
  carrot: { growing: 375, ripe: 309, rows: THREE, across: 3 },
  wheat: { growing: 566, ripe: 478, rows: THREE, across: 3 },
  soybean: { growing: 643, ripe: 492, rows: THREE, across: 2 },
  corn: { growing: 843, ripe: 742, rows: THREE, across: 2 },
  rapeseed: { growing: 583, ripe: 526, rows: THREE, across: 3 },
  sunflower: { growing: 873, ripe: 779, rows: TWO, across: 2 },
  cotton: { growing: 586, ripe: 476, rows: THREE, across: 2 },
  strawberry: { growing: 572, ripe: 449, rows: THREE, across: 2 },
  watermelon: { growing: 609, ripe: 553, rows: THREE, across: 1 },
  grape: { growing: 950, ripe: 776, rows: TWO, across: 1, straight: true },
  // Trees belong in a pit; one planted before there were pits stands in the middle of its plot.
  mango: { sprout: 1200, growing: 1200, ripe: 1200, rows: [50], across: 1, tree: true },
  durian: { sprout: 1200, growing: 1200, ripe: 1200, rows: [50], across: 1, tree: true },
}
// Every field crop starts the same way: seeds in the soil (`sown`, a picture of its own, no plants), then a seedling where each pair of seeds lay: [u, v].
const SPOTS = [[71, 12], [28, 12], [49, 37], [77, 63], [28, 62], [52, 88]]
const SAME = { sprout: 185, withered: 250 }

const r1 = n => Math.round(n * 10) / 10

/** The plants of one plot, back to front; `k` is a plant's width over the tile's.
 *  `stage` is the plot's field stage (lib/farm `fieldStage`): seed and sown draw no plants. */
export function cropField(crop, stage) {
  const field = FIELDS[crop], shared = field?.tree ? 0 : SAME[stage], width = shared || field?.[stage]
  if (!width) return []
  const points = shared ? SPOTS : field.rows.flatMap((v, row) => {
    // Neighbouring rows are set off against each other, as when planted by hand.
    const shift = field.straight || field.tree ? 0 : field.across > 1 ? (row % 2 ? 6 : -6) : (row % 2 ? -20 : 20)
    return Array.from({ length: field.across }, (_, i) => [(i + .5) / field.across * 100 + shift, v])
  })
  return points.map(([u, v]) => ({ u: r1(u), v, x: r1((u + v) / 2), y: r1(50 + (v - u) / 2), k: Math.round(width / 1.2) / 1000, tree: !!field?.tree })).sort((a, b) => a.y - b.y || a.x - b.x).map((plant, n) => ({ ...plant, n }))
}
