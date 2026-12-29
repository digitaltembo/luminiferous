import { scaleCamera } from './camera.ts';
import { withEngine, type EngineOptions } from './engine.ts';
import type { Gpu } from './gpu.ts';
import { decodePhoto } from './image.ts';
import { descriptorMean, GpuMatcher, type Hashes } from './match.ts';
import { selectSources, stereoJob, undistort, type DepthMap, type StereoImage } from './mvs.ts';
import { patchMatchGpu } from './mvs-gpu.ts';
import type { Runner } from './runner.ts';
import { siftGpu } from './sift-gpu.ts';
import { toGray } from './sift.ts';
import type { SfmPhoto } from './sfm.ts';
import type { SfmEvent, VerifyJob } from './tasks.ts';
import type { DecodedPhoto, Features, PairMatches, PointCloud, Reconstruction } from './types.ts';

export type Stage = 'features' | 'matching' | 'mapping' | 'stereo' | 'fusion';
export interface Progress { stage: Stage; done: number; total: number }

export interface DenseOptions {
  /** Longer side of the depth maps. Default 1000 on the GPU, 480 on the CPU. */
  maxSize?: number;
  /** Partner views per photo. Default 8 on the GPU, 4 on the CPU. */
  sources?: number;
  iterations?: number;
  /** Other views that must confirm a point. Default 2. */
  minConsistent?: number;
  /** Highest accepted matching cost (1 − correlation). Default 0.35. */
  maxCost?: number;
  maxPoints?: number;
}

export interface ReconstructOptions extends EngineOptions {
  /** Longer side of the images used for feature detection. Default 1600. */
  maxSize?: number;
  maxFeatures?: number;
  /** Lowe ratio-test threshold. Default 0.8. */
  matchRatio?: number;
  /**
   * Which photos to compare. `'auto'` compares all pairs for up to 60 photos and pre-screens beyond that;
   * `{ sequential: n }` compares each photo with the next n (video, walk-throughs).
   */
  pairs?: 'auto' | 'exhaustive' | { sequential: number } | [number, number][];
  /** Build a dense cloud after the sparse one. Default true. */
  dense?: boolean | DenseOptions;
  /** Focal length in pixels at original resolution, if known; overrides EXIF. */
  focal?: number;
  refineIntrinsics?: boolean;
  onProgress?(p: Progress): void;
  /** Partial sparse models while mapping, for live previews. */
  onModel?(partial: Reconstruction): void;
}

export interface ReconstructResult {
  /** One per connected group of photos, largest first. */
  reconstructions: Reconstruction[];
  /** Indices of photos that could not be placed in any reconstruction. */
  unregistered: number[];
  /** Whether WebGPU was used. */
  gpu: boolean;
  timings: Record<Stage, number>;
}

/** Run `fn` over items with bounded concurrency, preserving order. */
async function mapLimit<T, R>(items: T[], limit: number, fn: (item: T, i: number) => Promise<R>): Promise<R[]> {
  const out = new Array<R>(items.length);
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) { const i = next++; out[i] = await fn(items[i], i); }
  }));
  return out;
}

/** Turn a set of overlapping photos (an array, or the `FileList` of a file input) into camera poses and point clouds. */
export async function reconstruct(source: ArrayLike<Blob | DecodedPhoto>, options: ReconstructOptions = {}): Promise<ReconstructResult> {
  const input = Array.from(source);
  if (input.length < 2) throw new Error('At least two photos are needed.');
  return withEngine(options, (gpu, runner) => run(input, options, gpu, runner));
}

async function run(input: (Blob | DecodedPhoto)[], opt: ReconstructOptions, gpu: Gpu | null, runner: Runner): Promise<ReconstructResult> {
  const timings: Record<Stage, number> = { features: 0, matching: 0, mapping: 0, stereo: 0, fusion: 0 };
  const timed = async <T>(stage: Stage, fn: (tick: (amount?: number) => void) => Promise<T>, total: number): Promise<T> => {
    const startTime = performance.now();
    let done = 0;
    opt.onProgress?.({ stage, done, total });
    const result = await fn((amount = 1) => { opt.signal?.throwIfAborted(); done += amount; opt.onProgress?.({ stage, done, total }); });
    timings[stage] += performance.now() - startTime;
    return result;
  };
  const dense: DenseOptions | null = opt.dense === false ? null : typeof opt.dense === 'object' ? opt.dense : {};
  const denseSize = dense?.maxSize ?? (gpu ? 1000 : 480);

  // 1. Decode and detect features. Full-size pixels are dropped as soon as each photo is done.
  const small: ({ width: number; height: number; rgba: ArrayLike<number> } | null)[] = [];
  const pictures: DecodedPhoto['image'][] = [];
  const loaded = await timed('features', (tick) => mapLimit(input, gpu ? 2 : runner.concurrency, async (item, i) => {
    const photo = item instanceof Blob ? await decodePhoto(item, { maxSize: opt.maxSize, focal: opt.focal }) : item;
    const { width, height } = photo;
    const gray = toGray(photo.rgba, width * height);
    const siftOptions = { maxFeatures: opt.maxFeatures ?? 8192 };
    const raw = gpu ? await siftGpu(gpu, gray, width, height, siftOptions) : await runner.run('sift', { gray, width, height, options: siftOptions });
    const colors = new Uint8Array(raw.count * 3);
    for (let k = 0; k < raw.count; k++) {
      const x = Math.min(width - 1, Math.floor(raw.keypoints[k * 4])), y = Math.min(height - 1, Math.floor(raw.keypoints[k * 4 + 1])), offset = (y * width + x) * 4;
      for (let c = 0; c < 3; c++) colors[k * 3 + c] = photo.rgba[offset + c];
    }
    if (dense) small[i] = shrink(photo, denseSize);
    pictures[i] = photo.image;
    tick();
    return {
      photo: { name: photo.name, width, height, focal: item instanceof Blob ? photo.focal : photo.focal ?? opt.focal, cameraKey: photo.cameraKey, keypoints: raw.keypoints, colors } satisfies SfmPhoto,
      features: { ...raw, colors } satisfies Features,
    };
  }), input.length);
  const photos = loaded.map((entry) => entry.photo), features = loaded.map((entry) => entry.features);

  // 2. Match descriptors and keep the matches that fit an epipolar geometry.
  const pairs = await matchAll(photos, features, opt, gpu, runner, timed);

  // 3. Poses and sparse points.
  const reconstructions = await timed('mapping', async (tick) => {
    let last = 0;
    const models = await runner.run('sfm', { photos, pairs, options: { refineIntrinsics: opt.refineIntrinsics } }, (event: SfmEvent) => {
      if ('model' in event) opt.onModel?.(event.model); else { tick(event.done - last); last = event.done; }
    });
    tick(photos.length - last);
    return models;
  }, photos.length);
  for (const rec of reconstructions) for (const photo of rec.photos) photo.image = pictures[photo.index];

  // 4. Dense clouds.
  if (dense) for (const rec of reconstructions) rec.dense = await densify(rec, small, dense, gpu, runner, timed);

  const placed = new Set(reconstructions.flatMap((rec) => rec.photos.map((photo) => photo.index)));
  return { reconstructions, unregistered: input.map((_, i) => i).filter((i) => !placed.has(i)), gpu: gpu !== null, timings };
}

type Timed = <T>(stage: Stage, fn: (tick: (n?: number) => void) => Promise<T>, total: number) => Promise<T>;

function candidatePairs(count: number, opt: ReconstructOptions): [number, number][] {
  const mode = opt.pairs ?? 'auto';
  if (Array.isArray(mode)) return mode;
  const reach = typeof mode === 'object' ? mode.sequential : count;
  const out: [number, number][] = [];
  for (let a = 0; a < count; a++) for (let b = a + 1; b < Math.min(count, a + reach + 1); b++) out.push([a, b]);
  return out;
}

async function matchAll(photos: SfmPhoto[], features: Features[], opt: ReconstructOptions, gpu: Gpu | null, runner: Runner, timed: Timed): Promise<PairMatches[]> {
  let pairs = candidatePairs(photos.length, opt);
  const ratio = opt.matchRatio ?? 0.8;
  const matcher = gpu && new GpuMatcher(gpu, ratio);
  let hashes: Hashes[] = [];
  if (matcher) features.forEach((feature, i) => matcher.add(i, feature.descriptors, feature.count));
  else {
    const mean = descriptorMean(features);
    hashes = await mapLimit(features, runner.concurrency, (feature) => runner.run('hash', { descriptors: feature.descriptors, count: feature.count, mean }));
  }
  const matchBatch = (batch: [number, number][], limit = Infinity): Promise<Uint32Array[]> => {
    if (matcher) return matcher.match(batch, limit);
    const cut = (photo: number) => {
      const kept = Math.min(limit, features[photo].count), allHashes = hashes[photo];
      if (kept === allHashes.count) return { descriptors: features[photo].descriptors, hashes: allHashes };
      const buckets = new Uint8Array(kept * (allHashes.buckets.length / allHashes.count));
      for (let table = 0; table * kept < buckets.length; table++) buckets.set(allHashes.buckets.subarray(table * allHashes.count, table * allHashes.count + kept), table * kept);
      return { descriptors: features[photo].descriptors.slice(0, kept * 128), hashes: { count: kept, codes: allHashes.codes.slice(0, kept * 4), buckets } };
    };
    return runner.run('match', { query: cut(batch[0][0]), candidates: batch.map(([, b]) => cut(b)), ratio }); // batches share their first photo
  };
  const batches = (list: [number, number][], size: number) => {
    const out: [number, number][][] = [];
    for (const pair of list) {
      const last = out[out.length - 1];
      if (last && last.length < size && (gpu || last[0][0] === pair[0])) last.push(pair); else out.push([pair]);
    }
    return out;
  };
  try {
    if ((opt.pairs ?? 'auto') === 'auto' && photos.length > 60) {
      // Pre-screen with the few largest-scale features, and keep each photo's most similar partners.
      const all = pairs, score = new Map<number, [number, number][]>();
      await timed('matching', (tick) => mapLimit(batches(all, gpu ? 128 : 16), gpu ? 2 : runner.concurrency, async (batch) => {
        (await matchBatch(batch, 600)).forEach((found, index) => {
          const count = found.length / 2;
          if (count < 4) return;
          for (const photo of batch[index]) score.set(photo, [...(score.get(photo) ?? []), [count, batch[index][0] * photos.length + batch[index][1]]]);
        });
        tick(batch.length);
      }), all.length);
      const keep = new Set([...score.values()].flatMap((partners) => partners.sort((a, b) => b[0] - a[0]).slice(0, 40).map((partner) => partner[1])));
      pairs = all.filter(([a, b]) => keep.has(a * photos.length + b));
    }
    return await timed('matching', async (tick) => {
      const results = await mapLimit(batches(pairs, 8), gpu ? Math.max(2, runner.concurrency) : runner.concurrency, async (batch) => {
        const found = await matchBatch(batch);
        const jobs: VerifyJob[] = batch.map(([a, b], pairIndex) => {
          const pick = (photo: number, side: number) => {
            const xy = new Float32Array(found[pairIndex].length);
            for (let index = 0; index < found[pairIndex].length / 2; index++) xy.set(photos[photo].keypoints.subarray(found[pairIndex][index * 2 + side] * 4, found[pairIndex][index * 2 + side] * 4 + 2), index * 2);
            return xy;
          };
          return { a, b, xyA: pick(a, 0), xyB: pick(b, 1), matches: found[pairIndex] };
        }).filter((job) => job.matches.length >= 40);
        const verified = jobs.length ? await runner.run('verify', { jobs, threshold: 3, minInliers: 20 }) : [];
        tick(batch.length);
        return verified;
      });
      return results.flat();
    }, pairs.length);
  } finally {
    matcher?.destroy();
  }
}

/** Area-average an RGBA image down to `maxSize`. */
function shrink(photo: DecodedPhoto, maxSize: number): { width: number; height: number; rgba: ArrayLike<number> } {
  const scale = maxSize / Math.max(photo.width, photo.height);
  if (scale >= 1) return { width: photo.width, height: photo.height, rgba: photo.rgba };
  const width = Math.round(photo.width * scale), height = Math.round(photo.height * scale), out = new Uint8Array(width * height * 4);
  // Separable box filter with fractional edges.
  const weights = (targetSize: number, sourceSize: number) => Array.from({ length: targetSize }, (_, i) => {
    const from = (i * sourceSize) / targetSize, to = ((i + 1) * sourceSize) / targetSize, weight: [number, number][] = [];
    for (let k = Math.floor(from); k < Math.min(sourceSize, Math.ceil(to)); k++) weight.push([k, (Math.min(to, k + 1) - Math.max(from, k)) / (to - from)]);
    return weight;
  });
  const columnWeights = weights(width, photo.width), rowWeights = weights(height, photo.height), row = new Float32Array(photo.width * 3);
  for (let y = 0; y < height; y++) {
    row.fill(0);
    for (const [k, weight] of rowWeights[y]) for (let x = 0, offset = k * photo.width * 4; x < photo.width; x++, offset += 4) for (let c = 0; c < 3; c++) row[x * 3 + c] += weight * photo.rgba[offset + c];
    for (let x = 0; x < width; x++) {
      const offset = (y * width + x) * 4;
      for (let c = 0; c < 3; c++) { let value = 0; for (const [k, weight] of columnWeights[x]) value += weight * row[k * 3 + c]; out[offset + c] = value + 0.5; }
      out[offset + 3] = 255;
    }
  }
  return { width, height, rgba: out };
}

async function densify(rec: Reconstruction, small: ({ width: number; height: number; rgba: ArrayLike<number> } | null)[], opt: DenseOptions, gpu: Gpu | null, runner: Runner, timed: Timed): Promise<PointCloud> {
  const cams = rec.photos.map((photo) => { const image = small[photo.index]!; return scaleCamera(rec.cameras[photo.camera], image.width, image.height); });
  const flat = rec.photos.map((photo, i) => { const flattened = undistort(small[photo.index]!.rgba, cams[i]); small[photo.index] = null; return flattened; });
  const pinhole = cams.map((distorted) => ({ ...distorted, k1: 0, k2: 0 }));
  const images: StereoImage[] = flat.map((flattened, i) => ({ width: cams[i].width, height: cams[i].height, gray: flattened.gray }));
  const sources = selectSources(rec, opt.sources ?? (gpu ? 8 : 4));
  const maps = await timed('stereo', (tick) => mapLimit(rec.photos, gpu ? 1 : runner.concurrency, async (_, i): Promise<DepthMap> => {
    const job = stereoJob(rec, i, sources[i], images, pinhole, opt.iterations ?? (gpu ? 6 : 4));
    const { width, height } = images[i];
    const map = !job ? { width, height, depth: new Float32Array(width * height), normal: new Float32Array(width * height * 3), cost: new Float32Array(width * height).fill(2) }
      : gpu ? await patchMatchGpu(gpu, job) : await runner.run('stereo', job);
    tick();
    return map;
  }), rec.photos.length);
  return timed('fusion', async (tick) => {
    const cloud = await runner.run('fuse', {
      views: rec.photos.map((photo, i) => ({ cam: pinhole[i], pose: photo.pose, map: maps[i], rgb: flat[i].rgb, sources: sources[i] })),
      minConsistent: opt.minConsistent ?? 2, maxCost: opt.maxCost ?? 0.35, maxPoints: opt.maxPoints ?? 5e6,
    });
    tick();
    return cloud;
  }, 1);
}
