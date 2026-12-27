#!/bin/sh
# PNG twins of the built-in avatars, for preview cards (which cannot draw SVG).
# Run after adding or changing one. Needs rsvg-convert (librsvg).
# The corners outside the circle take the circle's own colour: a card crops to a square.
cd "$(dirname "$0")/../frontend/public/avatars" || exit 1
for svg in *.svg; do
  bg=$(grep -om1 'fill="#[0-9a-fA-F]*"' "$svg" | cut -d'"' -f2)
  rsvg-convert -w 512 -h 512 -b "$bg" "$svg" -o "${svg%.svg}.png"
done
