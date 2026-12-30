# @luminiferous/terrain

Turns the photos of one or more hikes into a 3D map of the terrain with every photo standing where, and pointing how, it was taken. The result is a folder of static files that any web host can serve.

```sh
npx @luminiferous/terrain ~/Pictures/hike --out hike --title "Brienzer Rothorn"
npx serve hike                          # look at it
npx wrangler pages deploy hike          # put it on Cloudflare Pages
```

It also runs entirely in the browser: see [From code](#from-code), or "Map a hike" in the demo.

`--zip` also writes the folder as one file, which `@luminiferous/view` opens directly. `--help` lists the other options.

Photos must be JPEGs with GPS data. Many apps strip that when sharing, so use the original files; HEIC photos from iPhones need converting first.

### Several hikes

Each day becomes a hike with its own route in its own colour, which can be hidden or flown to. Photos in different folders become different hikes, named after the folders:

```sh
npx @luminiferous/terrain day1 day2 day3 --out alps
npx @luminiferous/terrain day4 --with alps --out alps-and-more    # add to an earlier export, without matching its photos again
```

### Towns and other trips

```sh
npx @luminiferous/terrain city-walk --out town --streets --buildings
```

`--streets` draws streets, which routes then follow like trails. `--buildings` adds those within 400 m of the way, as plain blocks. Where OpenStreetMap does not say how high one is, it is guessed from its kind and its neighbours.

Photos of things right in front of the camera, such as a statue or a meal, stand on the map as upright cards. They are recognised by the focus distance that many cameras record, unless the landscape in them can be matched. In "Edit photos", tick or untick "Close-up" to change that.

Without mountains in view there is little to match, so most photos in towns point where the phone's compass says.

### Size and detail

By default the terrain extends 30 km from the photos and is drawn as a shaded map with contour lines. For 15 photos that is about 18 MB, of which 13 MB are the photos.

| Option | Effect |
|---|---|
| `--pictures` | Aerial pictures on the terrain. 40 MB more in the same example |
| `--radius 10` | Terrain up to 10 km away |
| `--max-zoom 15` | Coarser near the photos. Each step is a factor of two; 16 is the default, 17 the finest there is |
| `--detail=46.787,8.047,1.5,17` | Zoom 17 within 1.5 km of a place. A low zoom makes an area coarser instead. Can be repeated |
| `--photo-size 2048` | Smaller photos |

Downloaded map data is kept in `~/.cache/luminiferous-terrain` (in browsers, in the page's cache storage) and used again by later builds.

### Correcting photos

Photos drawn in yellow could not be matched to the terrain. Exported sites only show. To correct one, open its zip in the demo with "View a file" and press "Edit photos". Drag a photo over the terrain until it fits (with Ctrl, or Cmd on a Mac, dragging looks around instead), or place it on the map, and save the site again. Building again from the photos starts afresh, but `--with` keeps corrections and captions.

### Captions

While editing in the demo, write a caption for the photo you are at in the "Edit photos" panel. The exported page shows it under the title. In `terrain.json` it is the `caption` of a photo.

### Heights and distances

Right-click the terrain, or hold a finger on it, to see how high it is there and how far away.

### Sharing a view

The address of an exported site follows what is on view, so copy it to share exactly that: `#64` is the 64th photo, `#64,302h,-7p,40f` turned to another direction, `#46.71728,8.17546,893,302h,-7p,1200d` a place in the air, and `x2.t` at the end hides the second hike and the trails.

### Adding aerial pictures later

In the demo, choose "Add satellite photography" from the menu while a map is open, or use `--with alps --pictures --out alps` on the command line. From code, use `addPictures` and `removePictures`.

**The published site shows where you were and when.** Photos are re-encoded without their metadata, but positions and times are in `terrain.json`.

## What it does

1. Reads position, time, lens and compass direction from each photo, and the shape of Google-style panoramas.
2. Computes the skyline and ridges visible from there and finds the direction in which they fall on edges in the picture. This corrects compass, tilt and focal length, and moves the photo by up to 30 m where that fits better.
3. Photos whose position cannot be right are tried along the trails between the photos before and after.
   Moving one by more than 300 m also takes an altitude that fits.
4. Fetches map tiles, fine around the photos and coarser further out.
5. Adds water, trails, peaks, lakes and villages, and the likely way walked.

Matching needs a visible horizon. In a forest or in fog the compass direction is used, corrected by what the other photos show, and the camera is drawn in yellow.

## From code

```ts
import { buildTerrain, buildTerrainInWorker, toZip } from '@luminiferous/terrain';

// In a browser; the photos are not uploaded
const { manifest, files } = await buildTerrainInWorker(fileInput.files, { title: 'My hike', onProgress: console.log });
const zip = toZip(files);

// Show it right away
import { TerrainLayer, Viewer } from '@luminiferous/view';
const viewer = await Viewer.create(document.querySelector('#stage'));
viewer.add(new TerrainLayer(manifest, async (path) => new Blob([files.get(path)])));

// Add a hike to an open map
import { mergeTerrains, readTerrain } from '@luminiferous/terrain';
const more = await buildTerrainInWorker(otherFiles, { coarsestZoom: manifest.tiles[0][0] });
const both = mergeTerrains([await readTerrain(layer.manifest, layer.read), more]);

// In Node
import { sharpCodec } from '@luminiferous/terrain/node';
const result = await buildTerrain([{ name, bytes }], sharpCodec);
```

The options `streets`, `buildings`, `radius`, `maxZoom`, `areas` and `pictures` control size and detail like those of the command line.

`files` maps paths to contents, as described in [the terrain format](../../docs/terrain-format.md). The page that shows them is in `@luminiferous/terrain/site/`; the command-line tool adds it for you.

That page is a single `index.html`, which loads the latest `@luminiferous/view` from [jsDelivr](https://www.jsdelivr.com), so maps get improvements without being exported again. It needs an internet connection. To stay on one version, change `view@latest` in it to, for example, `view@0.1.0`; to do without the CDN, host the package's `cdn` folder yourself and put its address there.

## Data sources and credits

- **Terrain heights and aerial pictures:** © [Mapterhorn](https://mapterhorn.com/attribution), which combines open data from many national surveys and satellites. Its attribution page names them all. Detail varies by place.
- **Trails, streets, buildings, water and names:** © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), under the [ODbL](https://opendatacommons.org/licenses/odbl/), fetched through the public [Overpass API](https://overpass-api.de).

These servers see which area you ask for, but not your photos. With `--buildings`, Overpass is also sent the places where they were taken, to within about 10 m. Mapterhorn and OpenStreetMap must be credited wherever a map is shown, which the exported page does; keep that if you make your own. Choose other sources with the `heights`, `pictures`, `attribution` and `overpass` options.

## License

MIT for the code. The map data in an exported hike keeps its own licenses; OpenStreetMap data is under the ODbL.
