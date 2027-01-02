import React, { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import Modal from './Modal'
import { useI18n } from '../i18n'
import {
  MAX_ZOOM, minZoom, clampZoom, cropRect, clampCenter, panBy, outputSize, croppedName,
} from '../lib/cropMath'
import './ImageCropModal.css'

/** A blurred copy of the picture that fills the frame, as a small canvas. Made
 *  by shrinking it and growing it back in steps: Safari has no canvas `filter`. */
function blurredCopy(img, { nw, nh }, aspect) {
  const { sx, sy, sw, sh } = cropRect({ nw, nh, aspect })
  let from = img, box = [sx, sy, sw, sh]
  for (const w of [128, 32, 12, 24, 48, 96, 192]) {
    const c = document.createElement('canvas')
    c.width = w; c.height = Math.max(1, Math.round(w / aspect))
    const ctx = c.getContext('2d')
    ctx.fillStyle = '#fff'
    ctx.fillRect(0, 0, c.width, c.height)
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(from, ...box, 0, 0, c.width, c.height)
    from = c; box = [0, 0, c.width, c.height]
  }
  const ctx = from.getContext('2d')
  ctx.fillStyle = 'rgba(0, 0, 0, .08)' // token-lint-allow: canvas paint, as dark as FramedPhoto's copy
  ctx.fillRect(0, 0, from.width, from.height)
  return from
}

/**
 * The one crop step for uploads that land in a fixed-shape frame (profile and
 * group pictures round, place and guide covers 16:9). Opens filling the frame;
 * zoomed out, the whole picture fits (inside the circle when `round`) and a
 * blurred copy of it fills the rest, in the saved picture too.
 *
 * Drag to move, slider / wheel / pinch to zoom, arrow keys and + − on the
 * focused frame. Confirm hands back a JPEG `File` already cut to `aspect`
 * (at most `maxWidth` px wide, never upscaled), so nothing changes on the
 * server. Portalled to <body> because it opens on top of other dialogs.
 */
export default function ImageCropModal({
  file, aspect, round = false, maxWidth = 1600, onCancel, onConfirm,
}) {
  const { t } = useI18n()
  const [src, setSrc] = useState('')
  const [nat, setNat] = useState(null)            // { nw, nh }
  const [backdrop, setBackdrop] = useState(null)  // { canvas, url }
  const [failed, setFailed] = useState(false)
  const [busy, setBusy] = useState(false)
  const [view, setView] = useState({ zoom: 1, cx: 0.5, cy: 0.5 })
  const [frameW, setFrameW] = useState(0)
  const frameRef = useRef(null)
  const imgRef = useRef(null)
  const pointers = useRef(new Map())
  const pinch = useRef(null)

  useEffect(() => {
    const url = URL.createObjectURL(file)
    setSrc(url); setNat(null); setFailed(false); setView({ zoom: 1, cx: 0.5, cy: 0.5 })
    return () => URL.revokeObjectURL(url)
  }, [file])

  useEffect(() => {
    const node = frameRef.current
    if (!node) return
    const measure = () => setFrameW(node.clientWidth)
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(measure)
    ro.observe(node)
    return () => ro.disconnect()
  }, [])

  const onLoad = (e) => {
    const img = e.currentTarget
    const size = { nw: img.naturalWidth, nh: img.naturalHeight }
    try {
      const canvas = blurredCopy(img, size, aspect)
      setBackdrop({ canvas, url: canvas.toDataURL() })
      setNat(size)
    } catch { setFailed(true) }
  }

  const min = nat ? minZoom({ ...nat, aspect, round }) : 1
  const crop = nat ? { ...nat, aspect, round, ...view } : null
  const rect = crop ? cropRect(crop) : null
  const scale = rect && rect.sw ? frameW / rect.sw : 0

  const move = useCallback((dx, dy) => {
    setView(v => (nat ? { ...v, ...panBy({ ...nat, aspect, round, ...v }, dx, dy, frameW) } : v))
  }, [nat, aspect, round, frameW])

  const zoomTo = useCallback((next) => {
    setView(v => {
      const zoom = clampZoom(next(v.zoom), min)
      return nat ? { zoom, ...clampCenter({ ...nat, aspect, round, ...v, zoom }) } : v
    })
  }, [nat, aspect, round, min])

  const onPointerDown = (e) => {
    if (!nat || busy) return
    e.currentTarget.setPointerCapture?.(e.pointerId)
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    pinch.current = null
  }
  const onPointerMove = (e) => {
    const prev = pointers.current.get(e.pointerId)
    if (!prev) return
    const now = { x: e.clientX, y: e.clientY }
    pointers.current.set(e.pointerId, now)
    const pts = [...pointers.current.values()]
    if (pts.length >= 2) {
      const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y)
      if (pinch.current && dist > 0) {
        const ratio = dist / pinch.current
        zoomTo(z => z * ratio)
      }
      pinch.current = dist
      return
    }
    move(now.x - prev.x, now.y - prev.y)
  }
  const onPointerEnd = (e) => {
    pointers.current.delete(e.pointerId)
    pinch.current = null
  }

  // React attaches wheel listeners as passive, so preventDefault (keep the
  // dialog from scrolling while zooming) needs a native listener.
  useEffect(() => {
    const node = frameRef.current
    if (!node) return
    const onWheel = (e) => {
      e.preventDefault()
      if (!e.deltaY) return                       // sideways trackpad swipe
      // Proportional, so a trackpad flick and a mouse notch both feel right.
      zoomTo(z => z * Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * 0.002))
    }
    node.addEventListener('wheel', onWheel, { passive: false })
    return () => node.removeEventListener('wheel', onWheel)
  }, [zoomTo])

  const onKeyDown = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return   // leave browser zoom alone
    const step = e.shiftKey ? 40 : 12
    const keys = {
      ArrowLeft: () => move(step, 0), ArrowRight: () => move(-step, 0),
      ArrowUp: () => move(0, step), ArrowDown: () => move(0, -step),
      '+': () => zoomTo(z => z + 0.1), '=': () => zoomTo(z => z + 0.1),
      '-': () => zoomTo(z => z - 0.1),
    }
    const run = keys[e.key]
    if (!run) return
    e.preventDefault()
    run()
  }

  const confirm = () => {
    if (!rect || !rect.sw || busy) return
    const { w, h } = outputSize(rect, maxWidth)
    const canvas = document.createElement('canvas')
    canvas.width = w; canvas.height = h
    const ctx = canvas.getContext('2d')
    if (!ctx) { setFailed(true); return }
    setBusy(true)
    const k = w / rect.sw
    // Whole pixels, so the picture has no soft edge against the blurred copy.
    const box = [-rect.sx, -rect.sy, nat.nw, nat.nh].map(v => Math.round(v * k))
    ctx.imageSmoothingQuality = 'high'
    try {
      ctx.drawImage(backdrop.canvas, 0, 0, w, h)
      // JPEG has no alpha: a transparent PNG sits on white.
      ctx.fillStyle = '#fff'
      ctx.fillRect(...box)
      ctx.drawImage(imgRef.current, ...box)
    } catch {
      setBusy(false); setFailed(true); return
    }
    canvas.toBlob((blob) => {
      setBusy(false)
      if (!blob) { setFailed(true); return }
      onConfirm(new File([blob], croppedName(file.name), { type: 'image/jpeg' }))
    }, 'image/jpeg', 0.9)
  }

  const ready = !!nat && !failed

  return createPortal(
    <Modal onClose={busy ? undefined : onCancel} title={t('crop.title')} dismissOnBackdrop={false} className="crop-dialog">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}>{t('crop.title')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onCancel} disabled={busy} />
          </div>
          <div className="modal-body">
            <div
              ref={frameRef}
              className={`crop-frame${round ? ' crop-frame--round' : ''}${ready ? '' : ' crop-frame--idle'}`}
              style={{
                aspectRatio: String(aspect), maxWidth: `calc(60vh * ${aspect})`,
                backgroundImage: ready ? `url(${backdrop.url})` : undefined,
              }}
              tabIndex={ready ? 0 : -1}
              role="group"
              aria-label={t('crop.frameAria')}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerEnd}
              onPointerCancel={onPointerEnd}
              onKeyDown={onKeyDown}
            >
              {src && !failed && (
                <img
                  ref={imgRef}
                  src={src}
                  alt=""
                  draggable={false}
                  onLoad={onLoad}
                  onError={() => setFailed(true)}
                  style={ready && scale ? {
                    width: nat.nw * scale,
                    height: nat.nh * scale,
                    transform: `translate3d(${-rect.sx * scale}px, ${-rect.sy * scale}px, 0)`,
                  } : { visibility: 'hidden' }}
                />
              )}
              {round && ready && <span className="crop-frame__ring" aria-hidden="true" />}
            </div>
            {failed
              ? <p className="crop-error" role="alert">{t('crop.failed')}</p>
              : (
                <>
                  <label className="crop-zoom">
                    <span>{t('crop.zoom')}</span>
                    <input
                      type="range" min={Math.log(min)} max={Math.log(MAX_ZOOM)} step="any"
                      value={Math.log(view.zoom)} aria-valuetext={`${Math.round(view.zoom * 100)}%`}
                      disabled={!ready || busy}
                      onChange={(e) => zoomTo(() => Math.exp(Number(e.target.value)))}
                    />
                  </label>
                  <p className="crop-hint">{t('crop.hint')}</p>
                </>
              )}
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={onCancel} disabled={busy}>{t('common.cancel')}</button>
            <button type="button" className="btn btn-primary" onClick={confirm} disabled={!ready || busy}>{t('crop.confirm')}</button>
          </div>
        </>
      )}
    </Modal>,
    document.body,
  )
}
