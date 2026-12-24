// Where the plants of one plot stand. Numbers only, no drawing.
//
// A plot's top is a square of 100 x 100 ploughed into five ridges (LandPlot draws
// it flat and lays it down as a diamond). `u` runs along a ridge, `v` across
// them; ridge i has its crest at RIDGE(i). A plant is put on a crest, so it
// grows out of the same furrows the soil shows. `x` and `y` are that point in
// percent of the tile's box, whatever the tile's height: x = (u + v) / 2,
// y = 50 + (v - u) / 2.
export const RIDGE = i => 9.1 + 18.4 * i

// k: a plant's width over the tile's. rows: [ridge, plants on it]. hill: half
// width of the soil pushed up at the stem (0 = leaves or fruit lie on the ground
// and hide the base). shade: the shadow's width over the plant's.
const ROWS9 = [[0, 3], [2, 3], [4, 3]], ROWS6 = [[0, 2], [2, 2], [4, 2]]
export const FIELDS = {
  carrot: { k: .5, rows: ROWS9, hill: .07, shade: .34 },
  wheat: { k: .54, rows: ROWS9, hill: .12, shade: .36 },
  soybean: { k: .6, rows: ROWS6, hill: .05, shade: .42 },
  corn: { k: .68, rows: ROWS6, hill: .05, shade: .42 },
  rapeseed: { k: .54, rows: ROWS9, hill: .05, shade: .38 },
  sunflower: { k: .76, rows: [[1, 2], [3, 2]], hill: .05, shade: .36 },
  cotton: { k: .62, rows: ROWS6, hill: .05, shade: .44 },
  strawberry: { k: .58, rows: ROWS6, hill: 0, shade: .54 },
  watermelon: { k: .68, rows: [[0, 1], [2, 1], [4, 1]], hill: 0, shade: .56 },
  // A trellis runs along its ridge: one long plant per row, drawn sheared.
  grape: { k: .8, rows: [[1, 1], [3, 1]], hill: 0, shade: 0, along: true },
  mango: { k: 1.16, rows: [[2, 1]], hill: .045, shade: .46, tree: true },
  durian: { k: 1.16, rows: [[2, 1]], hill: .045, shade: .46, tree: true },
}
const WITHERED = { k: .5, rows: ROWS6, hill: .06, shade: .3 }
// Every crop starts the same way: seeds in the soil (`sown`, drawn by the plot, no plants), then the same seedlings in the same places.
const SEEDLINGS = { k: .46, rows: ROWS6, hill: .04, shade: .26 }

const r1 = n => Math.round(n * 10) / 10

/** The plants of one plot, back to front. `stage` is the plot's field stage
 *  (lib/farm `fieldStage`): seed and sown draw no plants. */
export function cropField(crop, stage) {
  const field = stage === 'withered' ? WITHERED : stage === 'sprout' ? SEEDLINGS : stage === 'growing' || stage === 'ripe' ? FIELDS[crop] : null
  if (!field) return []
  const plants = []
  field.rows.forEach(([ridge, count], row) => {
    const v = RIDGE(ridge)
    // Neighbouring rows are set off against each other, as when planted by hand.
    const shift = field.rows.length < 2 || field.along ? 0 : count > 1 ? (row % 2 ? 6 : -6) : (row % 2 ? -20 : 20)
    for (let i = 0; i < count; i++) {
      const u = (i + .5) / count * 100 + shift
      plants.push({ u: r1(u), v: r1(v), x: r1((u + v) / 2), y: r1(50 + (v - u) / 2), k: field.k, hill: field.hill, shade: field.shade, along: !!field.along, tree: !!field.tree })
    }
  })
  return plants.sort((a, b) => a.y - b.y || a.x - b.x).map((plant, n) => ({ ...plant, n }))
}
