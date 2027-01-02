import React, { useEffect, useRef, useState } from 'react'
import { photoFit, FRAME_ASPECT, MAX_CROPPED } from '../lib/photoFit'

/**
 * A photo inside a fixed-shape frame. The frame (the parent element) owns
 * size and clipping and must be positioned with `overflow: hidden`; this
 * decides how the photo sits in it once the browser knows its real size: near
 * the frame's shape it fills (cover); too far from it, the photo is shown
 * whole over a blurred copy of itself, so nothing is cut and no blank bars
 * show. Read at load time, so photos uploaded before this existed get it too.
 *
 *   frame       the frame's width / height. Default 4:5, the listing card
 *               (`.market-card__img`).
 *   maxCropped  the share of the photo that filling may hide before it is
 *               shown whole instead. Default a third.
 *
 * Group and place covers pass COVER_ASPECT / COVER_MAX_CROPPED (16:9, a tenth).
 * Every other <img> prop passes through to the photo itself.
 */
export default function FramedPhoto({
  src, alt = '', className = '', onLoad, frame = FRAME_ASPECT, maxCropped = MAX_CROPPED, ...img
}) {
  const [fit, setFit] = useState('cover')
  const [square, setSquare] = useState(false)     // for a frame that shows a square photo as a circle
  const ref = useRef(null)
  const measure = (node) => {
    if (!node?.naturalWidth) return
    setFit(photoFit(node.naturalWidth, node.naturalHeight, frame, maxCropped))
    setSquare(node.naturalWidth === node.naturalHeight)
  }
  // A cached photo can be complete before React attaches onLoad.
  useEffect(() => {
    setFit('cover')
    setSquare(false)
    if (ref.current?.complete) measure(ref.current)
  }, [src, frame, maxCropped])

  return (
    <>
      {fit === 'fit' && <img className="framed-photo__bg" src={src} alt="" aria-hidden="true" />}
      <img
        {...img}
        ref={ref}
        src={src}
        alt={alt}
        className={`framed-photo${fit === 'fit' ? ' framed-photo--fit' : ''}${square ? ' framed-photo--square' : ''}${className ? ` ${className}` : ''}`}
        onLoad={(e) => { measure(e.currentTarget); onLoad?.(e) }}
      />
    </>
  )
}
