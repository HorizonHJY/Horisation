/** Google Maps search for a typed address; no API key. */
export function mapsUrl(address) {
  return 'https://www.google.com/maps/search/?api=1&query=' + encodeURIComponent(address)
}
