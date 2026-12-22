/*
From Uiverse.io by zanina-yassine - https://uiverse.io/zanina-yassine/neat-starfish-50
MIT License, Copyright (c) zanina-yassine (Yassine Zanina)

From Uiverse.io by sahilxkhadka - https://uiverse.io/sahilxkhadka/rotten-sloth-50
MIT License, Copyright (c) sahilxkhadka (Sahil Khadka)
*/
import React, { useId } from 'react'
const W = 'cw',
  G = 'cg'
function box(left, top, width, height = width, delay = 0) {
  return { left, top, width, height, animationDelay: delay + 's' }
}
function sun(x, y, s, hazy) {
  return (
    <span style={{ opacity: hazy ? 0.55 : 1 }}>
      <span className="awc-sun awc-sh" style={box(x, y, s)} />
      <span className="awc-sun" style={box(x, y, s)} />
    </span>
  )
}
function stars() {
  return [
    [10, 20],
    [60, 8],
    [25, 70],
    [100, 90],
    [118, 30],
  ].map(([left, top], i) => <span key={i} className="awc-star" style={box(left, top, 4, 4, i * 0.5)} />)
}
function rain(n, len, sp) {
  return Array.from({ length: n }, (_, i) => (
    <span
      key={i}
      className="awc-drop"
      style={{
        ...box(8 + ((i * 23) % 120), i % 2 ? 92 : 98, 3, len, -((i * 0.17) % sp)),
        animationDuration: sp + 's',
      }}
    />
  ))
}
function hail(n) {
  return Array.from({ length: n }, (_, i) => (
    <span
      key={i}
      className="awc-hail"
      style={box(12 + ((i * 29) % 115), i % 2 ? 92 : 98, 7, 7, -((i * 0.13) % 0.7))}
    />
  ))
}
function fog() {
  return [
    [0, 40, 120],
    [20, 60, 110],
    [5, 80, 130],
    [30, 100, 95],
  ].map(([x, y, w], i) => <span key={i} className="awc-fog" style={box(x, y, w, 6, -i * 1.3)} />)
}
export default function WeatherScene({ scene }) {
  const uid = useId().replace(/:/g, '')
  function icon(id, cls, style, key) {
    return (
      <svg key={key} className={cls} style={{ position: 'absolute', ...style }}>
        <use href={'#' + uid + '-' + id} />
      </svg>
    )
  }
  const cloud = (id, cls, x, y, w) => icon(id, cls, box(x, y, w, w * 0.7))
  const moon = (x, y, s) => icon('mn', '', box(x, y, s))
  const bolts = () =>
    [
      [22, 90, 22, 35],
      [66, 94, 17, 27, 0.9],
      [105, 88, 15, 24, 1.7],
    ].map((args, i) => icon('bt', 'awc-bolt', box(...args), i))
  const wind = () => (
    <>
      {icon('wd', 'awc-wind', box(10, 70, 90, 30))}
      {icon('wd', 'awc-wind', box(40, 110, 70, 24, 0.8))}
    </>
  )
  function snow(n) {
    return Array.from({ length: n }, (_, i) => {
      const d = 3 + ((i * 13) % 20) / 10
      return icon(
        'fk',
        'awc-flk',
        {
          ...box(6 + ((i * 31) % 125), i % 2 ? 92 : 100, 10, 10, -((i * 0.53) % d)),
          animationDuration: d + 's',
        },
        i,
      )
    })
  }
  function renderScene() {
    switch (scene) {
      case 'clear':
        return <>{sun(40, 15, 80)}</>
      case 'clear-night':
        return (
          <>
            {stars()}
            {moon(55, 15, 70)}
          </>
        )
      case 'partly-cloudy':
        return (
          <>
            {sun(55, 10, 64)}
            {cloud(W, 'awc-f', 0, 50, 110)}
          </>
        )
      case 'partly-cloudy-night':
        return (
          <>
            {stars()}
            {moon(70, 10, 52)}
            {cloud(W, 'awc-f', 0, 55, 105)}
          </>
        )
      case 'overcast':
        return (
          <>
            {cloud(W, 'awc-b', 60, 10, 75)}
            {cloud(W, 'awc-f', 0, 50, 115)}
          </>
        )
      case 'fog':
        return (
          <>
            {cloud(W, 'awc-b', 40, 0, 80)}
            {fog()}
          </>
        )
      case 'haze':
        return (
          <>
            {sun(45, 15, 70, true)}
            {fog()}
          </>
        )
      case 'windy':
        return (
          <>
            {cloud(W, 'awc-b', 55, 0, 80)}
            {wind()}
          </>
        )
      case 'rain-light':
        return (
          <>
            {cloud(W, 'awc-b', 60, 5, 70)}
            {cloud(W, 'awc-f', 0, 40, 115)}
            {rain(3, 10, 1.1)}
          </>
        )
      case 'rain-moderate':
        return (
          <>
            {cloud(W, 'awc-b', 60, 5, 70)}
            {cloud(W, 'awc-f', 0, 40, 115)}
            {rain(6, 13, 0.9)}
          </>
        )
      case 'rain-heavy':
        return (
          <>
            {cloud(G, 'awc-b', 60, 5, 70)}
            {cloud(G, 'awc-f', 0, 40, 115)}
            {rain(12, 17, 0.6)}
          </>
        )
      case 'thunderstorm':
        return (
          <>
            {cloud(G, 'awc-b', 60, 5, 70)}
            {bolts()}
            {cloud(G, 'awc-f', 0, 40, 115)}
            {rain(4, 14, 0.8)}
          </>
        )
      case 'sleet':
        return (
          <>
            {cloud(W, 'awc-b', 60, 5, 70)}
            {cloud(W, 'awc-f', 0, 40, 115)}
            {rain(4, 11, 1)}
            {snow(3)}
          </>
        )
      case 'hail':
        return (
          <>
            {cloud(G, 'awc-b', 60, 5, 70)}
            {cloud(G, 'awc-f', 0, 40, 115)}
            {hail(7)}
          </>
        )
      case 'snow-light':
        return (
          <>
            {cloud(W, 'awc-b', 60, 5, 70)}
            {snow(4)}
            {cloud(W, 'awc-f', 0, 40, 115)}
          </>
        )
      case 'snow-moderate':
        return (
          <>
            {cloud(W, 'awc-b', 60, 5, 70)}
            {snow(9)}
            {cloud(W, 'awc-f', 0, 40, 115)}
          </>
        )
      case 'snow-heavy':
        return (
          <>
            {cloud(W, 'awc-b', 60, 5, 70)}
            {snow(18)}
            {cloud(W, 'awc-f', 0, 40, 115)}
          </>
        )
    }
  }
  return (
    <div className="awc-icon" aria-hidden="true">
      <svg width="0" height="0" style={{ position: 'absolute' }}>
        <defs>
          <symbol id={'' + uid + '-cw'} viewBox="8 1 47 33">
            <path
              fill="#ffffff"
              d="M18.2 32.5c-.8 0-1.6-.1-2.4-.4c-3.1-1-5.3-3.9-5.3-7.2c0-2.2 1-4.3 2.6-5.7c.4-.4.9-.7 1.4-1l.5-1.8c1.3-4.4 5.4-7.5 10-7.5c.5 0 .9 0 1.5.1c.4.1.8.1 1.2.3l.2-.4c1.9-3.3 5.4-5.4 9.2-5.4C43 3.5 47.7 8.2 47.7 14v1c.4.2.9.4 1.3.6c2.8 1.6 4.5 4.6 4.5 7.8c0 4.2-2.9 7.8-7 8.8c-.7.2-1.4.2-2 .2H18.2z"
            />
            <path
              fill="#b6c1d1"
              d="M37.1 5c5 0 9 4 9 8.9v.7c-2.1.2-4 1-5.4 2.3c1.1-.6 2.4-1 3.7-1c.5 0 1 .1 1.5.1c.8.2 1.6.5 2.3.9c2.3 1.3 3.8 3.7 3.8 6.5c0 3.6-2.5 6.5-5.8 7.3c-.7.2-1.2.3-1.8.3H18.2c-.7 0-1.3-.1-1.9-.3c-2.4-.8-4.2-3.1-4.2-5.8c0-1.8.8-3.5 2.1-4.6c.6-.5 1.3-.9 2-1.2c.6-.2 1.3-.3 2-.3c2 0 3.7.9 4.9 2.4h.1c-1.3-2.4-3.7-4.1-6.6-4.3c1.1-3.7 4.5-6.4 8.5-6.4c.4 0 .9 0 1.3.1c.8.1 1.6.3 2.3.7c2.7 1.2 4.7 3.7 5.1 6.8V18c0-3.4-1.8-6.5-4.5-8.3C30.8 6.9 33.8 5 37.1 5m0-3C33 2 29.2 4.1 27 7.6h-.3c-.6-.1-1.2-.1-1.7-.1c-5.3 0-10 3.5-11.4 8.6l-.3 1.2c-.4.2-.7.5-1.1.8c-2 1.7-3.1 4.2-3.1 6.9c0 4 2.5 7.4 6.3 8.7c.9.3 1.9.5 2.9.5h26.2c.8 0 1.6-.1 2.4-.3c4.8-1.1 8.2-5.3 8.2-10.3c0-3.8-2-7.3-5.3-9.1c-.2-.1-.3-.2-.5-.3v-.1C49.2 7.4 43.8 2 37.1 2z"
            />
          </symbol>
          <symbol id={'' + uid + '-cg'} viewBox="8 1 47 33">
            <path
              fill="#dfe4ec"
              d="M18.2 32.5c-.8 0-1.6-.1-2.4-.4c-3.1-1-5.3-3.9-5.3-7.2c0-2.2 1-4.3 2.6-5.7c.4-.4.9-.7 1.4-1l.5-1.8c1.3-4.4 5.4-7.5 10-7.5c.5 0 .9 0 1.5.1c.4.1.8.1 1.2.3l.2-.4c1.9-3.3 5.4-5.4 9.2-5.4C43 3.5 47.7 8.2 47.7 14v1c.4.2.9.4 1.3.6c2.8 1.6 4.5 4.6 4.5 7.8c0 4.2-2.9 7.8-7 8.8c-.7.2-1.4.2-2 .2H18.2z"
            />
            <path
              fill="#8e9bb0"
              d="M37.1 5c5 0 9 4 9 8.9v.7c-2.1.2-4 1-5.4 2.3c1.1-.6 2.4-1 3.7-1c.5 0 1 .1 1.5.1c.8.2 1.6.5 2.3.9c2.3 1.3 3.8 3.7 3.8 6.5c0 3.6-2.5 6.5-5.8 7.3c-.7.2-1.2.3-1.8.3H18.2c-.7 0-1.3-.1-1.9-.3c-2.4-.8-4.2-3.1-4.2-5.8c0-1.8.8-3.5 2.1-4.6c.6-.5 1.3-.9 2-1.2c.6-.2 1.3-.3 2-.3c2 0 3.7.9 4.9 2.4h.1c-1.3-2.4-3.7-4.1-6.6-4.3c1.1-3.7 4.5-6.4 8.5-6.4c.4 0 .9 0 1.3.1c.8.1 1.6.3 2.3.7c2.7 1.2 4.7 3.7 5.1 6.8V18c0-3.4-1.8-6.5-4.5-8.3C30.8 6.9 33.8 5 37.1 5m0-3C33 2 29.2 4.1 27 7.6h-.3c-.6-.1-1.2-.1-1.7-.1c-5.3 0-10 3.5-11.4 8.6l-.3 1.2c-.4.2-.7.5-1.1.8c-2 1.7-3.1 4.2-3.1 6.9c0 4 2.5 7.4 6.3 8.7c.9.3 1.9.5 2.9.5h26.2c.8 0 1.6-.1 2.4-.3c4.8-1.1 8.2-5.3 8.2-10.3c0-3.8-2-7.3-5.3-9.1c-.2-.1-.3-.2-.5-.3v-.1C49.2 7.4 43.8 2 37.1 2z"
            />
          </symbol>
          <symbol id={'' + uid + '-bt'} viewBox="0 0 20 32">
            <path
              fill="#ffce31"
              stroke="#f2a900"
              strokeWidth="0.8"
              strokeLinejoin="round"
              d="M8 0L0 18h8l-3 14L20 11h-9l3-11z"
            />
          </symbol>
          <symbol id={'' + uid + '-fk'} viewBox="-12 -12 24 24">
            <g stroke="#8fb3dc" strokeWidth="1.6" strokeLinecap="round" fill="none">
              <path id={'' + uid + '-arm'} d="M0 0V-10M0 -6.5L-3 -9M0 -6.5L3 -9" />
              <use href={'#' + uid + '-arm'} transform="rotate(60)" />
              <use href={'#' + uid + '-arm'} transform="rotate(120)" />
              <use href={'#' + uid + '-arm'} transform="rotate(180)" />
              <use href={'#' + uid + '-arm'} transform="rotate(240)" />
              <use href={'#' + uid + '-arm'} transform="rotate(300)" />
            </g>
          </symbol>
          <symbol id={'' + uid + '-mn'} viewBox="0 0 40 40">
            <path
              fill="#f6e7a1"
              stroke="#e3c96a"
              strokeWidth="1"
              d="M26 4a16 16 0 1 0 10 26A13 13 0 1 1 26 4z"
            />
          </symbol>
          <symbol id={'' + uid + '-wd'} viewBox="0 0 60 20">
            <path
              d="M2 6h34a5 5 0 1 0-5-5M2 14h44a5 5 0 1 1-5 5"
              fill="none"
              stroke="#9fb3c8"
              strokeWidth="2.4"
              strokeLinecap="round"
            />
          </symbol>
        </defs>
      </svg>
      {renderScene()}
    </div>
  )
}
