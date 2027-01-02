// The farm's pictures (src/assets/farm). A new picture is used as soon as its file is there:
// `<crop>-growing`, `<crop>-ripe`, `sprout`, `withered`, `soil-<level>`, `icon-<crop>` (the
// produce) and `seed-<crop>` (the packet). Plants stand on a square canvas, root at 50% / 83%.
const files = import.meta.glob('../assets/farm/*.webp', { eager: true, import: 'default' })
export const art = name => files[`../assets/farm/${name}.webp`]
export const plantArt = (crop, stage) => art(stage === 'sprout' || stage === 'withered' ? stage : `${crop}-${stage}`)

const loaded = new Map() // url → its decoded picture, kept so that a later stage is there at once
const load = url => {
  if (!loaded.has(url)) {
    const image = new Image()
    image.src = url
    loaded.set(url, image.decode().then(() => image, () => loaded.delete(url)))
  }
  return loaded.get(url)
}
const loadAll = names => Promise.all(names.map(art).filter(Boolean).map(load))

/** Fetches what these plots show, so a field appears whole; a slow network holds it
 *  for `wait` ms at most. What they grow into next, and the `later` pictures, follow. */
export async function loadField(plots, later = [], wait = 2500) {
  const crops = [...new Set(plots.map(plot => plot.crop).filter(Boolean))]
  const now = [...new Set(plots.map(plot => `soil-${plot.soil || 0}`)), ...(crops.length ? ['sprout'] : []),
    ...(plots.some(plot => plot.state === 'withered_cleared') ? ['withered'] : []),
    ...plots.filter(plot => plot.crop).map(plot => `${plot.crop}-${plot.state === 'ripe' ? 'ripe' : 'growing'}`)]
  await Promise.race([loadAll(now), new Promise(done => setTimeout(done, wait))])
  loadAll([...crops.map(crop => `${crop}-ripe`), ...later])
}
