/* File names for the Market exports.

   The server sends the PDF's name twice in Content-Disposition: an ASCII
   `filename="…"` and the real one, which is usually Chinese, as RFC 5987
   `filename*=UTF-8''…`. `dispositionName` prefers the second.

   `cleanExportName` is what the name box allows while typing: the characters
   Windows, macOS and phones refuse in a file name are dropped. The server
   applies the same rule again (export_pdf.safe_filename); this copy only
   keeps the box honest about what the file will be called. */

export const PDF_EXT = '.pdf'

const FORBIDDEN = /[/\\:*?"<>|]/g
// eslint-disable-next-line no-control-regex
const CONTROL = /[\u0000-\u001f\u007f]/g

export function cleanExportName(value) {
  return String(value ?? '').replace(FORBIDDEN, '').replace(CONTROL, '')
}

export function dispositionName(header) {
  const value = String(header || '')
  const star = /filename\*\s*=\s*UTF-8''([^;]+)/i.exec(value)
  if (star) {
    try {
      const name = decodeURIComponent(star[1].trim())
      if (name) return name
    } catch { /* malformed escape: fall through to the plain name */ }
  }
  const plain = /filename\s*=\s*"([^"]+)"/i.exec(value)
  return plain ? plain[1] : null
}

/* The name the server will give the file for what is in the box: trimmed,
   without a typed ".pdf" (the server adds one), or null for "use the
   default". */
export function requestedExportName(value) {
  const stem = cleanExportName(value).trim().replace(/\.pdf$/i, '').replace(/^[ .]+|[ .]+$/g, '')
  return stem || null
}
