/** The picture in a paste, or null. Words win: Excel and Word put a picture of the copied text next to it. */
export function pastedPicture(data) {
  const file = [...data.files].find(f => f.type.startsWith('image/'))
  const text = data.getData('text/plain')
  return file && (!text || text.includes(file.name)) ? file : null   // a file copied in Finder carries its name as text
}

/** Puts the picture at `url` on the clipboard. Call it straight from the click: Safari wants the write there, not after the download. */
export const copyPicture = (url) => navigator.clipboard.write([new ClipboardItem({ 'image/png': pngOf(url) })])

/** PNG is the one picture format that every browser takes. */
async function pngOf(url) {
  const img = new Image()
  img.crossOrigin = 'anonymous'
  img.src = `${url}?copy=1`   // its own cache entry: the chat's <img> was answered without CORS (Doc/server.md, R2 bucket CORS)
  await img.decode()
  const canvas = Object.assign(document.createElement('canvas'), { width: img.naturalWidth, height: img.naturalHeight })
  canvas.getContext('2d').drawImage(img, 0, 0)
  return new Promise((done, fail) => canvas.toBlob(blob => blob ? done(blob) : fail(new Error('no PNG')), 'image/png'))
}
