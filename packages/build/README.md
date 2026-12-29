# @luminiferous/build

Turns overlapping photos into camera poses and point clouds, in the browser, without dependencies.

```ts
import { reconstruct, toColmap, toLum, toPly } from '@luminiferous/build';

const result = await reconstruct(files, {
  onProgress: ({ stage, done, total }) => {},
  onModel: (partial) => {},          // sparse model as it grows, for live previews
  signal: abortController.signal,
});
result.reconstructions; // one per connected group of photos, largest first
result.unregistered;    // indices of photos that did not fit anywhere
```

Output: `toLum` (scene with photos), `toPly` (points), `toColmap` (text model, e.g. for training Gaussian splats elsewhere).

## Stages

| Stage | Method | Runs on |
|---|---|---|
| Features | SIFT with RootSIFT descriptors | WebGPU, or workers |
| Matching | Exhaustive on WebGPU; cascade hashing on the CPU | WebGPU, or workers |
| Verification | 7-point RANSAC | workers |
| Mapping | Incremental structure from motion with bundle adjustment | worker |
| Stereo | PatchMatch with plane hypotheses | WebGPU, or workers |
| Fusion | Cross-view consistency check | worker |
| De-noising (optional) | Small-patch removal | WebGPU for the neighbour search, worker for the rest |

Verification and mapping stay on the CPU because they need 64-bit floats, which WebGPU lacks. Without WebGPU everything still works; dense stereo then defaults to a lower resolution.

## Removing noise

`findNoise` marks stray points: floating specks and slivers that do not belong to a surface. It only returns a mask, so you can toggle or discard it.

```ts
import { findNoise, removePoints } from '@luminiferous/build';

const mask = await findNoise(scene.dense);       // 1 = noise; about 2 s for 1.7 million points
layer.clouds[0].setNoise(mask);                  // in @luminiferous/view …
layer.clouds[0].hideNoise = true;                // … hide or show at will
viewer.requestRender();
scene.dense = removePoints(scene.dense, mask);   // or drop them for good
```

Points are joined into smooth patches, and patches smaller than `minPatch` points are noise; raise it to remove more. Any dense cloud works, including opened `.ply` files, though results are best when it has normals. Larger wrong surfaces, such as a halo around an object on a plain background, are not caught.

## Useful options

- `focal` – focal length in pixels. EXIF is used when present; otherwise it is estimated.
- `pairs` – `'auto'` compares everything for up to 60 photos and pre-screens beyond that; `{ sequential: 10 }` suits video frames.
- `dense` – `false` for the sparse cloud only, or `{ maxSize, sources, minConsistent, … }`.
- `gpu: false`, `workers: 0` – force the CPU, or run on the calling thread.

## From a CDN

```js
import { reconstruct } from 'https://cdn.jsdelivr.net/npm/@luminiferous/build@0.1/cdn/index.js';
```

This is one minified file plus its worker. Browsers do not start workers from another origin, so the library starts a small local one that imports the real script. If your page has a Content Security Policy, allow `worker-src blob:` and the CDN in `script-src`.

## Bundlers

Workers load from `new URL('./worker.js', import.meta.url)`, which Vite, webpack 5 and Parcel are designed to follow (tested with Vite). With Vite's dev server, add `optimizeDeps: { exclude: ['@luminiferous/build'] }`. Elsewhere, pass `createWorker: () => new Worker(yourUrl, { type: 'module' })` using the `@luminiferous/build/worker` entry.

## Limits

- Photos need texture, sharpness and roughly 60 % overlap. Blank walls, glass, water and moving things leave holes.
- Lenses are modelled as pinhole plus two radial terms. Fisheye pictures will not work.
- Bundle adjustment solves a dense system, so time grows steeply past a couple of hundred photos.
- Scale is arbitrary, as in any reconstruction from photos alone.
- The result is a point cloud. Meshing and splat training are not included.

## License

MIT
