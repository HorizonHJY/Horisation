import React, { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { sceneArt } from '../lib/weatherScene'
import './ArchScene.css'

const src = (name) => `/weather/${name}.webp`
const Img = ({ name, className }) => <img className={className} src={src(name)} alt="" draggable="false" />
const times = (n, draw) => Array.from({ length: n }, (_, i) => draw(i))
const FOGGY = /^(fog|haze|rain-heavy|snow-heavy)/

/** The Gateway Arch over the Mississippi, one ink-and-watercolour picture for
 *  every weather. The paintings are still layers in public/weather/
 *  (`<size>-<layer>-<light>`); everything that moves is CSS transform/opacity.
 *  `sceneArt` picks the layers, ArchScene.css keys the rest on `data-scene`. */
export default function ArchScene({ scene }) {
  const box = useRef(null)
  const [size, setSize] = useState(null)
  const [shown, setShown] = useState(null)
  const id = size + scene

  useLayoutEffect(() => {
    const fit = () => setSize(box.current.clientWidth < 420 ? 'tall' : 'wide')
    fit()
    const ro = new ResizeObserver(fit)
    ro.observe(box.current)
    return () => ro.disconnect()
  }, [])

  // All layers at once or none: until then the card is plain paper.
  useEffect(() => {
    let live = true
    Promise.all([...box.current.querySelectorAll('img')].map((img) => img.decode()))
      .then(() => live && setShown(id), () => {})
    return () => { live = false }
  }, [id])

  return (
    <div ref={box} className={`wx${shown === id ? ' is-shown' : ''}`} data-scene={scene} aria-hidden="true">
      {size && <Stage key={id} size={size} scene={scene} />}
      <i className="wx-paper" style={size && { '--fade': `url(${src(size + '-paper')})` }} />
      <i className="wx-grain" />
    </div>
  )
}

function Stage({ size, scene }) {
  const { light, ground, clouds, fair, fall } = sceneArt(scene)
  const night = light === 'night'
  const foggy = FOGGY.test(scene)
  const windy = scene.startsWith('windy')
  return (
    <div className={`wx-stage wx-stage--${size}`}>
      <Img name={`${size}-sky-${light}`} className="wx-full" />
      {fair && night && <Img name={`${size}-stars`} className="wx-full wx-stars" />}
      {fair && night && <i className="wx-meteor" />}
      {fair && <span className="wx-sun"><i /><Img name={night ? 'moon' : 'sun'} /></span>}
      {clouds && ['back', 'front'].map((c) => (
        <div key={c} className={`wx-clouds wx-clouds--${c}`}>
          {times(2, (i) => <Img key={i} name={`${size}-${c}-${clouds}`} />)}
        </div>
      ))}
      {scene.startsWith('thunder') && <Img name="bolt" className="wx-bolt" />}
      {fair && !night && times(3, (i) => <div key={i} className="wx-bird"><Img name="bird" /></div>)}
      <Img name={`${size}-ground-${ground}`} className="wx-full" />
      {fair && <span className="wx-gleam" style={{ '--arch': `url(${src(size + '-arch')})` }}><i /></span>}
      <Img name={`${size}-refl-${light}`} className="wx-refl" />
      {times(2, (i) => <Img key={i} name={`${size}-shine-${light}`} className="wx-shine" />)}
      {(!fair || foggy) && <i className="wx-veil" />}
      {foggy && times(2, (i) => <i key={i} className="wx-mist" />)}
      {fall.some((f) => /rain|hail/.test(f)) && <div className="wx-rings">{times(10, (i) => <i key={i} />)}</div>}
      <div className="wx-boat">
        <div>{times(3, (i) => <Img key={i} name="puff" className="wx-puff" />)}<Img name={`boat-${ground}`} /></div>
      </div>
      <Img name={`${size}-reeds-${ground}`} className="wx-reeds" />
      {windy && times(3, (i) => <div key={i} className="wx-gust"><Img name="gust" /></div>)}
      {windy && times(5, (i) => <div key={i} className="wx-leaf"><Img name="leaf" /></div>)}
      {fall.map((f, i) => (
        <div key={i} className={`wx-fall wx-fall--${f}`}><i style={{ backgroundImage: `url(${src(f)})` }} /></div>
      ))}
    </div>
  )
}
