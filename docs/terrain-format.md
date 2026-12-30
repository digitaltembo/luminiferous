# The terrain format

A folder, or a zip archive of it, written by `@luminiferous/terrain` and shown by `@luminiferous/view`. Its types and codecs are exported from `@luminiferous/view/terrain`, which does not need three.js.

```
terrain.json                    everything but the tiles and photos
heights/{z}/{x}/{y}.bin         ground heights
imagery/{z}/{x}/{y}.webp        aerial pictures, 512 × 512 (optional; extension: imageType)
buildings.json                  buildings (optional)
photos/001.jpg, 001-small.jpg   photos and thumbnails, upright
index.html, favicon.ico, _headers   the page (optional)
```

## terrain.json

| Field | Meaning |
|---|---|
| `format`, `version` | `"luminiferous-terrain"`, `1` |
| `title` | Shown on the page |
| `origin` | `{ lon, lat }` where the flat frame touches the Earth |
| `imageType` | Extension of the aerial pictures |
| `tiles` | `[z, x, y, lowest, highest, picture]` for each tile, coarsest first. `picture` is the zoom of the picture to use: the tile's own or an ancestor's, −1 for none; the viewer then draws a shaded map. A tile has all four children or none, and all tiles without a parent have the same zoom |
| `hikes` | `{ title, date, route }` for each hike; `date` (YYYY-MM-DD) if known, `route` a line as below |
| `photos` | See below, in the order taken, one hike after the other |
| `trails` | Lines as flat arrays of longitude, latitude, height |
| `water` | Optional. `areas`: lakes, each a list of closed rings, where those inside others are islands. `rivers`: lines. Both as flat arrays of longitude and latitude. Coloured where there are no aerial pictures |
| `streets` | Optional. `main` and `side`, each a list of lines like `trails` |
| `buildings` | Optional. Path of a file with a list of `{ ground, height, rings }`: the lowest ground at the walls in metres above sea level, the height from there to the roof, and flat arrays of longitude and latitude for the outline and any courtyards |
| `places` | `{ name, kind, lon, lat, height, rank }`; rank 0 is the most important |
| `attribution` | `{ text, url }`, to be shown with the map |

Tiles are Web Mercator (XYZ, y from the north). Heights are metres above sea level, angles are degrees.

Each photo has `name`, `hike` (index into `hikes`), `image`, `thumbnail`, `lon`, `lat`, `height` (of the camera), `time` if known, and:

- `orientation`: `heading` clockwise from north, `pitch` up, `roll` clockwise as seen by the photographer.
- `lens`: `projection` and `aspect` (width / height). For `perspective`, `focal` is the focal length over the picture's width. For `equirectangular`, `width` and `height` are the angles covered and `top` is the angle of the upper edge above the horizon.
- `directionFrom`: `terrain` when matched to the landscape, `manual` when corrected by hand, else `compass` or `none`.
- `closeUp`: true for something right in front of the camera. It is shown as a card instead of over the terrain.
- `caption`: words to show with the photo, as plain text.
- `moved`: true when the recorded position did not fit and another was found.

## Height tiles

129 × 129 heights at the corners of 128 × 128 quads, row by row from the north-west, as raw deflate data:

1. The unit in metres, float32 little-endian.
2. For each height, its difference in units from `west + north − northwest` (only the neighbour that exists in the first row and column, 0 for the first), zigzag-coded as uint16: first the low bytes of all, then the high bytes.

## Local frame

The viewer works in metres around `origin`: +X east, +Y up, +Z south. Points keep their true distance and bearing from the origin and sink by `distance² / 2R`, with `R` = 6371 km / 0.87 to allow for refraction, so horizons look as they do outdoors.
