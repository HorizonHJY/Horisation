// How a listing photo sits in the 4:5 card frame (components/FramedPhoto.jsx).
//
// Filling the frame (`object-fit: cover`) is right while the photo's shape is
// near the frame's. Once filling would cut away more than a third of the
// picture — a landscape shot, or a very long screenshot — the whole photo is
// shown instead, over a blurred copy of itself.

export const FRAME_ASPECT = 4 / 5
export const MAX_CROPPED = 1 / 3

/** Share of the picture `cover` would hide in a frame of `frame` (w / h). */
export function croppedShare(nw, nh, frame = FRAME_ASPECT) {
  if (!(nw > 0) || !(nh > 0) || !(frame > 0)) return 0
  const ratio = nw / nh
  return ratio > frame ? 1 - frame / ratio : 1 - ratio / frame
}

/** 'cover' or 'fit'. Unknown size (not loaded yet) is 'cover'. */
export function photoFit(nw, nh, frame = FRAME_ASPECT) {
  return croppedShare(nw, nh, frame) > MAX_CROPPED + 1e-9 ? 'fit' : 'cover'
}
