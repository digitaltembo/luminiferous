# Luminiferous

Photogrammetry and 3D photo viewing in the browser, in TypeScript. In the spirit of Photosynth: drop in overlapping photos, get a scene you can walk through. Photos never leave the computer.

| Package | What it does | Runtime dependencies |
|---|---|---|
| [`@luminiferous/build`](packages/build) | Photos → camera poses, sparse and dense point clouds | none |
| [`@luminiferous/terrain`](packages/terrain) | Geotagged hike photos → a 3D terrain map with each photo in place, as a static website | `sharp` (Node only), `view` |
| [`@luminiferous/view`](packages/view) | Shows point clouds, photo scenes, terrain, panoramas, photospheres, Gaussian splats | `three` |

`build` and `view` are independent and meet at the [`.lum` file format](docs/lum-format.md), or in memory. `terrain` writes the [terrain format](docs/terrain-format.md).

```ts
import { reconstruct, toLum } from '@luminiferous/build';
import { PhotoSceneLayer, Viewer } from '@luminiferous/view';

const { reconstructions } = await reconstruct(fileInput.files, { onProgress: console.log });
const viewer = await Viewer.create(document.querySelector('#stage'));
viewer.add(PhotoSceneLayer.fromReconstruction(reconstructions[0]));
const file = toLum(reconstructions[0]); // save it; viewer.load(file) opens it later
```

## From a CDN, without installing

The packages ship self-contained bundles:

```html
<div id="stage" style="height: 100vh"></div>
<input type="file" id="photos" multiple accept="image/*">
<script type="module">
  import { reconstruct } from 'https://cdn.jsdelivr.net/npm/@luminiferous/build@0.1/cdn/index.js';
  import { PhotoSceneLayer, Viewer } from 'https://cdn.jsdelivr.net/npm/@luminiferous/view@0.1/cdn/index.js';

  const viewer = await Viewer.create(document.querySelector('#stage'));
  document.querySelector('#photos').onchange = async (event) => {
    const { reconstructions } = await reconstruct(event.target.files);
    if (reconstructions.length) viewer.add(PhotoSceneLayer.fromReconstruction(reconstructions[0]));
  };
</script>
```

unpkg works the same way: `https://unpkg.com/@luminiferous/view@0.1/cdn/index.js`. Use the full path: the worker is looked up next to it.

## License

[MIT](LICENSE). The CDN bundle of `@luminiferous/view` includes three.js and other libraries; their notices are in `cdn/LICENSES.txt`.

## Develop

```sh
npm install
npm run dev      # demo app
npm test         # unit tests, plus end-to-end runs on a synthetic room and synthetic mountains
npm run bench -- <image folder> [--truth <Middlebury _par.txt or Strecha camera folder>] [--dense] [--cpu] [--out <folder>]
```

### Release

```sh
npm run release -- patch   # or minor, major, 1.2.3: sets all versions, commits and tags
git push --follow-tags     # GitHub Actions tests and publishes to npm
```

Every push to `main` also publishes the demo to <https://luminiferous.nhawk.in>.

The benchmark needs `ffmpeg`. Tests and benchmark run the real shaders in Node through Dawn.

## Accuracy

Camera poses against published ground truth, using sparse reconstruction at 1600 px (temple: 640 px) and **no** calibration or EXIF. Centre error is the RMS after similarity alignment, relative to the extent of the camera path.

| Photo set | Photos placed | Centre error | Focal length (true) |
|---|---|---|---|
| fountain-P11 | 11/11 | 0.04 % | 1438.5 (1437.2) |
| Herz-Jesus-P25 | 25/25 | 0.06 % | 1433.0 (1437.2) |
| entry-P10 | 10/10 | 0.08 % | 1441.3 (1437.2) |
| castle-P19 | 19/19 | 0.52 % | 1433.0 (1437.2) |
| Middlebury templeRing | 47/47 | 0.10 % | 1565 (1520–1526) |

Data: [Strecha et al. 2008](https://github.com/openMVG/SfM_quality_evaluation), [Middlebury multi-view](https://vision.middlebury.edu/mview/data/).
