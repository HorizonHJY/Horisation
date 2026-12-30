/** Draws kittens off the page's own thread: { slug, pose, px } → { slug, px, data, w, h, ms }. */
import { LOOKS, lookOf, render } from './cat3d'

const looks = Object.fromEntries(Object.keys(LOOKS).map(slug => [slug, lookOf(slug, 'kitten')]))

self.onmessage = ({ data: { slug, pose, px } }) => {
  const start = performance.now()
  const { data, w, h } = render(pose, looks[slug], px), copy = data.slice()      // render reuses its buffer
  self.postMessage({ slug, px, data: copy, w, h, ms: performance.now() - start }, [copy.buffer])
}
