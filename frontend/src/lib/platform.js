/** Runtime shell flag; role/permission gates remain separate. */
export function isNativeApp() {
  return typeof window !== 'undefined' && window.Capacitor?.isNativePlatform?.() === true
}
