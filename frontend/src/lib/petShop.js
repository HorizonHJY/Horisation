import door from '../assets/pet-shop/door.webp'
import phone from '../assets/pet-shop/phone.webp'
import wide from '../assets/pet-shop/wide.webp'

/**
 * Where things are in the pictures of the pet shop. The shop is three still images with nothing
 * live painted in: components/PetShop.jsx lays the cats, the doors and every word on top.
 *
 * A new shop front = new files under the same names in assets/pet-shop (transparent background,
 * empty cabinets without doors, blank sign and plates) and the numbers below:
 *   phone.webp  354 x 568 units, drawn at 3x (1062 x 1704)
 *   wide.webp  1040 x 648 units, drawn at 2x (2080 x 1296)
 *   door.webp   one closed glass door with its hinge on the left, stretched over any cabinet (640 x 525)
 * cells: the top left corner of each cabinet, in the order of LOOKS in cat3d.js; cell: their size.
 * plate: a name plate, centred that far under its cabinet. sign: the board that carries the shop's name.
 */
export const DOOR = door
export const SHOPS = {
  phone: {
    src: phone, w: 354, h: 568,
    cell: { w: 146, h: 116 }, cells: [[26, 96], [182, 96], [26, 237], [182, 237], [26, 378], [182, 378]],
    plate: { w: 84, h: 19, gap: 3 }, sign: { x: 20, y: 8, w: 314, h: 40 },
  },
  wide: {
    src: wide, w: 1040, h: 648,
    cell: { w: 200, h: 164 }, cells: [[206, 142], [420, 142], [634, 142], [206, 342], [420, 342], [634, 342]],
    plate: { w: 112, h: 25, gap: 5.5 }, sign: { x: 194, y: 12, w: 652, h: 58 },
  },
}
