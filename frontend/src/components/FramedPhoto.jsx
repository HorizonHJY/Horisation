import React, { useEffect, useRef, useState } from 'react'
import { photoFit } from '../lib/photoFit'

/**
 * A listing photo inside a fixed 4:5 frame (`.market-card__img`,
 * `.market-rail__thumb`). The frame owns size and clipping; this decides how
 * the photo sits in it once the browser knows its real size: near the frame's
 * shape it fills (cover); a landscape shot or a very long screenshot is shown
 * whole over a blurred copy of itself, so nothing is cut and no blank bars
 * show. Read at load time, so photos uploaded before this existed get it too.
 *
 * Every other <img> prop passes through to the photo itself.
 */
export default function FramedPhoto({ src, alt = '', className = '', onLoad, ...img }) {
  const [fit, setFit] = useState('cover')
  const ref = useRef(null)
  const measure = (node) => {
    if (node?.naturalWidth) setFit(photoFit(node.naturalWidth, node.naturalHeight))
  }
  // A cached photo can be complete before React attaches onLoad.
  useEffect(() => {
    setFit('cover')
    if (ref.current?.complete) measure(ref.current)
  }, [src])

  return (
    <>
      {fit === 'fit' && <img className="framed-photo__bg" src={src} alt="" aria-hidden="true" />}
      <img
        {...img}
        ref={ref}
        src={src}
        alt={alt}
        className={`framed-photo${fit === 'fit' ? ' framed-photo--fit' : ''}${className ? ` ${className}` : ''}`}
        onLoad={(e) => { measure(e.currentTarget); onLoad?.(e) }}
      />
    </>
  )
}
