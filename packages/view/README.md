# @luminiferous/view

One viewer for many kinds of 3D photo. Renders with WebGPU and falls back to WebGL 2.

```ts
import { Viewer } from '@luminiferous/view';

const viewer = await Viewer.create(container);
await viewer.load('scene.lum');                       // or a File, Blob, ArrayBuffer…
await viewer.load([camerasBin, imagesBin, pointsBin, ...photos]); // formats made of several files
```

| Content | Formats |
|---|---|
| Photo scenes | `.lum`, COLMAP sparse models (binary or text, with or without the photos) |
| Hikes | Terrain folders from `@luminiferous/terrain`: the address of `terrain.json`, or a `.zip` |
| Point clouds | `.ply` (ASCII, binary) |
| Gaussian splats | `.ply`, `.splat`, `.ksplat`, `.spz` (three.js' renderer) |
| Photospheres | Equirectangular images, full or partial (Google Photo Sphere metadata) |
| Panoramas | Cylindrical and flat images; cube maps (six files named `px`…`nz`) |

Formats are detected from content. Force one with `{ format: 'ply' }`, or steer panoramas with `{ projection, horizontalFov }`.

In a photo scene, click a camera to step into its photo, use the arrow keys to walk to neighbouring photos, and drag to leave. From code: `layer.goTo(index)`, `layer.step('left')`, `layer.leave()`.

On a hike, click a camera to stand where the photo was taken, drag to look around, and use the left and right arrow keys to go through the photos in order. `Escape` steps back. `layer.photoOpacity` blends the photo with the terrain, and `layer.probe(x, y)` tells the place, height and distance under a point of the page. Show the credits in `layer.manifest.attribution` with it.

## Links to a view

```ts
viewer.followAddress(); // after loading: the page's address now follows the view, and opens it
viewer.link;            // '64', or '46.71728,8.17546,893,302h,-7p,1200d'
await viewer.openLink('64');
```

The camera, hidden cameras, trails, names, buildings and hikes, and the strength of a photo are included. `src/link.ts` describes the format. Links to photos go by number, so they change if photos are added before them.

## Large point clouds

Clouds are split into blocks. Blocks out of view are skipped, and distant ones are thinned to what it takes to cover their pixels, which looks the same. While the camera moves, at most 800,000 points are drawn, fewer if the GPU falls behind; everything returns as soon as it stops.

## From a CDN

```js
import { Viewer } from 'https://cdn.jsdelivr.net/npm/@luminiferous/view@0.1/cdn/index.js';
```

That bundle includes its own copy of three.js. If your page uses three.js itself, for example to add a format, share one copy with an import map instead:

```html
<script type="importmap">
{ "imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@0.188/build/three.module.js",
  "three/webgpu": "https://cdn.jsdelivr.net/npm/three@0.188/build/three.webgpu.js",
  "three/tsl": "https://cdn.jsdelivr.net/npm/three@0.188/build/three.tsl.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.188/examples/jsm/",
  "@luminiferous/view": "https://cdn.jsdelivr.net/npm/@luminiferous/view@0.1/dist/index.js"
} }
</script>
```

## Adding a format

A `Format` recognises files and returns a `Layer`; a `Layer` wraps any three.js object. For example, glTF meshes:

```ts
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

viewer.registerFormat({
  id: 'glb',
  matches: (files) => files.length === 1 && files[0].name.endsWith('.glb'),
  async load([file]) {
    const { scene } = await new GLTFLoader().parseAsync(file.bytes.buffer, '');
    return { kind: 'mesh', object: scene, navigation: 'orbit', dispose() {} };
  },
});
```

(Add a light to `viewer.scene` for lit materials.)

## License

MIT. The CDN bundle also contains the libraries listed in `cdn/LICENSES.txt`.
