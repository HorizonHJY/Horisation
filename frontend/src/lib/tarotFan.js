/* The fan's "card under the hand". No React and no DOM globals, so the tests
   can drive it with stand-in elements. */

const REACH = 3        // neighbours that lean away, each side
const STEP_PX = 7      // the nearest moves REACH steps, the farthest one

/**
 * One card up at a time. What is up is remembered by element, never by seat:
 * a taken card leaves the fan without any "leave" event and the seats behind
 * it renumber, so anything looked up by number afterwards is the wrong card.
 * `raise(null)` lowers everything; `part` false lights the card only.
 */
export function createRaise() {
  let up = null
  let parted = []
  return function raise(el, part = true) {
    if ((el || null) === up) return
    if (up) up.classList.remove('is-raised')
    for (const n of parted) n.style.removeProperty('--push-x')
    parted = []
    up = el || null
    if (!up) return
    up.classList.add('is-raised')
    if (!part) return
    let before = up
    let after = up
    for (let d = 1; d <= REACH; d++) {
      const push = (REACH + 1 - d) * STEP_PX
      before = before && before.previousElementSibling
      after = after && after.nextElementSibling
      if (before) { before.style.setProperty('--push-x', `${-push}px`); parted.push(before) }
      if (after) { after.style.setProperty('--push-x', `${push}px`); parted.push(after) }
    }
  }
}

/**
 * Which of a row's `count` cards shows at viewport x. The cards are evenly
 * spaced from the row's left edge and each lies over the one before it, so
 * the card showing is the last one that starts at or before x. Arithmetic,
 * not hit testing: the raised card covers its neighbours, and a finger's
 * events all go to the element it first pressed.
 */
export function cardAt(x, rowLeft, rowWidth, cardWidth, count) {
  const pitch = count > 1 ? (rowWidth - cardWidth) / (count - 1) : 0
  if (!(pitch > 0)) return 0
  return Math.max(0, Math.min(count - 1, Math.floor((x - rowLeft) / pitch)))
}
