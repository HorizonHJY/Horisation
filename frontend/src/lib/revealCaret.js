/* Scroll a text field so that the caret shows, with the whole of its line.
   Browsers do this for typing. They do not when a script inserts the text, and
   leaving a one-line field takes it back to the start. */

const COPIED = ['fontFamily', 'fontSize', 'fontWeight', 'fontStyle', 'fontStretch', 'lineHeight', 'letterSpacing',
  'wordSpacing', 'textTransform', 'textIndent', 'tabSize', 'wordBreak', 'overflowWrap', 'lineBreak']

/** The scroll position nearest to `now` that shows `from`–`to`; `from` wins
 *  where both do not fit. */
export function nearestScroll(now, size, from, to) {
  return Math.max(0, Math.min(from, Math.max(now, to - size)))
}

/* No browser says where the caret is drawn, so the text is laid out once more
   in an unseen box of the same type and width, with a mark at the caret. */
function caretAt(el, style, at) {
  const box = document.createElement('div')
  const mark = document.createElement('span')
  for (const k of COPIED) box.style[k] = style[k]
  Object.assign(box.style, { position: 'fixed', top: '0', left: '0', visibility: 'hidden', boxSizing: 'content-box' })
  if (el.tagName === 'TEXTAREA') {
    box.style.whiteSpace = 'pre-wrap'
    box.style.width = `${el.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight)}px`
  } else {
    box.style.whiteSpace = 'pre'
  }
  // What follows decides where the line wraps. At a line's end there is
  // nothing to mark, so a space of no width stands in.
  const rest = el.value.slice(at)
  mark.textContent = !rest || rest[0] === '\n' ? '\u200b' : rest
  box.append(el.value.slice(0, at), mark)
  document.body.append(box)
  const from = box.getBoundingClientRect()
  const first = mark.getClientRects()[0]
  box.remove()
  return first && { x: first.left - from.left, middle: first.top + first.height / 2 - from.top }
}

function reveal(el, at) {
  const style = getComputedStyle(el)
  const caret = caretAt(el, style, at)
  if (!caret) return
  const px = k => parseFloat(style[k])
  if (el.tagName === 'TEXTAREA') {
    const half = px('lineHeight') / 2
    el.scrollTop = nearestScroll(el.scrollTop, el.clientHeight,
      caret.middle - half, caret.middle + half + px('paddingTop') + px('paddingBottom'))
  } else {
    // Two characters' room on both sides, where the text has them.
    const room = px('fontSize') * 2
    el.scrollLeft = nearestScroll(el.scrollLeft, el.clientWidth - px('paddingLeft') - px('paddingRight'),
      caret.x - room, caret.x + room)
  }
}

export function revealCaret(el, at) {
  // The character before the caret can be the last on the line above.
  if (at > 0) reveal(el, at - 1)
  reveal(el, at)
}
