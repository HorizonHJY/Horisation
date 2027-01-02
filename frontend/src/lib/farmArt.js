import { fieldPlots, fieldStage, growthInfo, MAX_PLOTS } from './farm'

// The farm's pictures (src/assets/farm), by name:
// `<crop>-<stage>` a plant on a square canvas, root at 50% / 83%; a fruit tree on 1000 x 1150, root at 50% / 95.6%
// `sown`, `sprout`, `withered` what every field crop shares, and `soil-<level>`, `land-wild`, `pit-empty`, `pit-planted` the ground
// `icon-<crop>` the produce, `seed-<crop>` the packet, `land-wild-sign` and `pit-sign` the signs.
const files = import.meta.glob('../assets/farm/*.webp', { eager: true, import: 'default' })
export const art = name => files[`../assets/farm/${name}.webp`]
/** A crop's own picture of a stage, or the one that all crops share. */
export const plantArt = (crop, stage) => art(`${crop}-${stage}`) || art(stage)

const loaded = new Map() // url → its decoded picture, kept so that a later stage is there at once
const load = url => {
  if (!loaded.has(url)) {
    const image = new Image()
    image.src = url
    loaded.set(url, image.decode().then(() => image, () => loaded.delete(url)))
  }
  return loaded.get(url)
}
const loadAll = urls => Promise.all([...new Set(urls)].filter(Boolean).map(load))

/** Fetches what these plots show, so a field appears whole; a slow network holds it
 *  for `wait` ms at most. What they grow into next, and the `later` pictures, follow. */
export async function loadField(plots, later = [], wait = 2500) {
  const wild = fieldPlots(plots).length < MAX_PLOTS ? ['land-wild', 'land-wild-sign'] : []
  const now = [...plots.flatMap(plot => [art(`soil-${plot.soil || 0}`), plantArt(plot.crop, growthInfo(plot)?.mature ? 'mature' : fieldStage(plot))]),
    ...[...wild, 'pit-empty', 'pit-planted', 'pit-sign'].map(art)]
  await Promise.race([loadAll(now), new Promise(done => setTimeout(done, wait))])
  loadAll([...plots.flatMap(plot => [art(`soil-${(plot.soil || 0) + 1}`), ...(plot.crop ? ['sprout', 'growing', 'mature', 'ripe'] : []).map(stage => plantArt(plot.crop, stage))]),
    art('sown'), ...later.map(art)])
}
