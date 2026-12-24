// How a photo sits in a fixed-shape frame (components/FramedPhoto.jsx).
//
// Filling the frame (`object-fit: cover`) is right while the photo's shape is
// near the frame's. Once filling would cut away more than the frame allows,
// the whole photo is shown instead, over a blurred copy of itself.
//
// Defaults are the listing card: a 4:5 frame that may hide a third (a
// landscape shot or a very long screenshot is shown whole). Group and place
// covers pass their own: a 16:9 frame that may hide a tenth, so a 4:3, square
// or portrait cover is whole and one cut by the upload crop still fills.

export const FRAME_ASPECT = 4 / 5
export const MAX_CROPPED = 1 / 3

/** Share of the picture `cover` would hide in a frame of `frame` (w / h). */
export function croppedShare(nw, nh, frame = FRAME_ASPECT) {
  if (!(nw > 0) || !(nh > 0) || !(frame > 0)) return 0
  const ratio = nw / nh
  return ratio > frame ? 1 - frame / ratio : 1 - ratio / frame
}

export const COVER_ASPECT = 16 / 9
export const COVER_MAX_CROPPED = 0.1

/** 'cover' or 'fit'. Unknown size (not loaded yet) is 'cover'. */
export function photoFit(nw, nh, frame = FRAME_ASPECT, maxCropped = MAX_CROPPED) {
  return croppedShare(nw, nh, frame) > maxCropped + 1e-9 ? 'fit' : 'cover'
}
