import door from '../assets/pet-shop/door.webp'
import phoneDoor from '../assets/pet-shop/door-phone.webp'
import phone from '../assets/pet-shop/phone.webp'
import wide from '../assets/pet-shop/wide.webp'

/**
 * Where things are in the pictures of the pet shop. The shop is still images with nothing
 * live painted in: components/PetShop.jsx lays the cats, the doors and every word on top.
 *
 * A new shop front = new files under the same names in assets/pet-shop (transparent background,
 * empty cabinets without doors, blank sign and plates) and the numbers below:
 *   phone.webp  354 x 568 units, drawn at 3x (1062 x 1704)
 *   wide.webp  1040 x 784 units, drawn at 2x (2080 x 1568)
 *   door.webp, door-phone.webp   one closed glass door with its hinge on the left, in the shape of that shop's cabinets
 * cells: the top left corner of each cabinet, in the order of LOOKS in cat3d.js; cell: their size.
 * plate: a name plate, centred that far under its cabinet. sign: the board that carries the shop's name.
 */
const grid = (xs, ys) => ys.flatMap(y => xs.map(x => [x, y]))
export const SHOPS = {
  phone: {
    src: phone, door: phoneDoor, w: 354, h: 568,
    cell: { w: 98, h: 116 }, cells: grid([24, 128, 232], [96, 237, 378]),
    plate: { w: 84, h: 19, gap: 3 }, sign: { x: 20, y: 8, w: 314, h: 40 },
  },
  wide: {
    src: wide, door, w: 1040, h: 784,
    cell: { w: 200, h: 148 }, cells: grid([206, 420, 634], [142, 324, 506]),
    plate: { w: 112, h: 25, gap: 4.5 }, sign: { x: 194, y: 12, w: 652, h: 58 },
  },
}
