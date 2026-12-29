/**
 * Dense multi-view stereo by PatchMatch: every pixel searches for the plane (depth + normal) that makes its
 * neighbourhood look alike in several other photos. This file holds the shared set-up and the CPU version;
 * `mvs-gpu.ts` is the WebGPU version.
 */
import { cameraCenter, project } from './camera.ts';
import { mul3, mulVec3, rng, transpose3 } from './math.ts';
import type { Camera, Reconstruction } from './types.ts';

export interface StereoImage {
  width: number;
  height: number;
  /** Undistorted 8-bit luma. */
  gray: Uint8Array;
}

export interface StereoSource extends StereoImage {
  /** Homography pieces: H = A − b·mᵀ, with m the plane in reference pixel coordinates. */
  A: Float64Array;
  b: Float64Array;
}

export interface StereoJob {
  ref: StereoImage & { f: number; cx: number; cy: number };
  sources: StereoSource[];
  minDepth: number;
  maxDepth: number;
  iterations: number;
  seed: number;
}

/** Depth 0 marks pixels without an estimate. */
export interface DepthMap {
  width: number;
  height: number;
  depth: Float32Array;
  /** Camera-frame unit normals. */
  normal: Float32Array;
  /** 1 − NCC of the best views, in [0, 2]. */
  cost: Float32Array;
}

/** Patch half-size and sampling step, and how many of the best-agreeing views score a pixel. */
export const PATCH_RADIUS = 5, PATCH_STEP = 2, BEST_VIEWS = 3;
/** Patches with less luma variance than this carry no signal. */
export const MIN_VARIANCE = 1.5e-4;

/** Resample to a distortion-free pinhole image of the same camera. `cam` must describe the RGBA buffer. */
export function undistort(rgba: ArrayLike<number>, cam: Camera): { gray: Uint8Array; rgb: Uint8Array } {
  const { width: w, height: h, f, cx, cy, k1, k2 } = cam;
  const gray = new Uint8Array(w * h), rgb = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const nx = (x + 0.5 - cx) / f, ny = (y + 0.5 - cy) / f, r2 = nx * nx + ny * ny, distortion = 1 + r2 * (k1 + r2 * k2);
    const u = f * distortion * nx + cx - 0.5, v = f * distortion * ny + cy - 0.5;
    const pixel = y * w + x;
    if (!(u >= 0 && v >= 0 && u <= w - 1 && v <= h - 1)) continue;
    const x0 = Math.min(w - 2, Math.floor(u)), y0 = Math.min(h - 2, Math.floor(v)), fracX = u - x0, fracY = v - y0;
    const above = (y0 * w + x0) * 4, below = above + w * 4;
    for (let channel = 0; channel < 3; channel++) rgb[pixel * 3 + channel] = (1 - fracY) * ((1 - fracX) * rgba[above + channel] + fracX * rgba[above + 4 + channel]) + fracY * ((1 - fracX) * rgba[below + channel] + fracX * rgba[below + 4 + channel]) + 0.5;
    gray[pixel] = 0.299 * rgb[pixel * 3] + 0.587 * rgb[pixel * 3 + 1] + 0.114 * rgb[pixel * 3 + 2] + 0.5;
  }
  return { gray, rgb };
}

/** Best partner views for each photo: many shared points, seen from a usefully different angle. */
export function selectSources(rec: Reconstruction, count: number): number[][] {
  const photoCount = rec.photos.length, score = Array.from({ length: photoCount }, () => new Float64Array(photoCount));
  const centers = rec.photos.map((photo) => cameraCenter(photo.pose));
  const { offsets, photos } = rec.tracks, xyz = rec.sparse.positions;
  for (let point = 0; point < rec.sparse.count; point++) {
    const dirs: [number, number, number, number][] = [];
    for (let obs = offsets[point]; obs < offsets[point + 1]; obs++) {
      const center = centers[photos[obs]], toPoint = [xyz[point * 3] - center[0], xyz[point * 3 + 1] - center[1], xyz[point * 3 + 2] - center[2]], distance = Math.hypot(...toPoint);
      dirs.push([photos[obs], toPoint[0] / distance, toPoint[1] / distance, toPoint[2] / distance]);
    }
    for (let a = 0; a < dirs.length; a++) for (let b = a + 1; b < dirs.length; b++) {
      const A = dirs[a], B = dirs[b];
      const angle = (Math.acos(Math.min(1, A[1] * B[1] + A[2] * B[2] + A[3] * B[3])) * 180) / Math.PI;
      // Peaks around 8°: enough parallax for depth, little enough distortion for matching.
      const weight = angle < 1 ? 0 : Math.exp(-((angle - 8) ** 2) / (2 * (angle < 8 ? 4 : 10) ** 2));
      score[A[0]][B[0]] += weight;
      score[B[0]][A[0]] += weight;
    }
  }
  return score.map((row) => [...row.keys()].filter((j) => row[j] > 2).sort((a, b) => row[b] - row[a]).slice(0, count));
}

/** `images[i]` and `cams[i]` are the undistorted image and matching pinhole camera of photo i. */
export function stereoJob(rec: Reconstruction, photo: number, sources: number[], images: StereoImage[], cams: Camera[], iterations: number): StereoJob | null {
  const depths: number[] = [], scratch = [0, 0];
  const pose = rec.photos[photo].pose, { offsets, photos } = rec.tracks;
  for (let point = 0; point < rec.sparse.count; point++) for (let obs = offsets[point]; obs < offsets[point + 1]; obs++) if (photos[obs] === photo) {
    const depth = project(cams[photo], pose, rec.sparse.positions, point * 3, scratch);
    if (depth > 0) depths.push(depth);
  }
  if (depths.length < 5 || !sources.length) return null;
  depths.sort((a, b) => a - b);
  const refCam = cams[photo], Kinv = [1 / refCam.f, 0, -refCam.cx / refCam.f, 0, 1 / refCam.f, -refCam.cy / refCam.f, 0, 0, 1];
  return {
    ref: { ...images[photo], f: refCam.f, cx: refCam.cx, cy: refCam.cy },
    sources: sources.map((source) => {
      const sourceCam = cams[source], K = [sourceCam.f, 0, sourceCam.cx, 0, sourceCam.f, sourceCam.cy, 0, 0, 1], sourcePose = rec.photos[source].pose;
      const R = mul3(sourcePose.R, transpose3(pose.R)), rotated = mulVec3(R, pose.t);
      return { ...images[source], A: mul3(mul3(K, R), Kinv), b: mulVec3(K, [sourcePose.t[0] - rotated[0], sourcePose.t[1] - rotated[1], sourcePose.t[2] - rotated[2]]) };
    }),
    minDepth: depths[Math.floor(0.01 * depths.length)] * 0.75,
    maxDepth: depths[Math.floor(0.99 * depths.length)] * 1.35,
    iterations,
    seed: photo + 1,
  };
}

export function patchMatchCpu(job: StereoJob): DepthMap {
  const { ref, sources, minDepth, maxDepth } = job;
  const { width: w, height: h, f, cx, cy } = ref;
  const depth = new Float32Array(w * h), normal = new Float32Array(w * h * 3), cost = new Float32Array(w * h).fill(2);
  const rand = rng(job.seed);
  const side = Math.floor((2 * PATCH_RADIUS) / PATCH_STEP) + 1, N = side * side;
  const patch = new Float32Array(N), best = new Float64Array(sources.length);
  const off = Float64Array.from({ length: side }, (_, i) => i * PATCH_STEP - PATCH_RADIUS);
  let px = 0, py = 0, mean = 0, vari = 0;
  const loadPatch = (x: number, y: number) => {
    px = x; py = y;
    let s = 0, s2 = 0, k = 0;
    for (let j = 0; j < side; j++) for (let i = 0; i < side; i++) {
      const v = ref.gray[Math.min(h - 1, Math.max(0, y + off[j])) * w + Math.min(w - 1, Math.max(0, x + off[i]))] / 255;
      patch[k++] = v; s += v; s2 += v * v;
    }
    mean = s / N; vari = s2 / N - mean * mean;
  };
  const evaluate = (depthHere: number, nx: number, ny: number, nz: number): number => {
    // Plane n·X = c through the pixel's ray at depth d; m = K⁻ᵀn / c maps pixels to 1/depth.
    const rx = (px + 0.5 - cx) / f, ry = (py + 0.5 - cy) / f;
    const planeOffset = depthHere * (nx * rx + ny * ry + nz);
    const m0 = nx / f / planeOffset, m1 = ny / f / planeOffset, m2 = (nz - (nx * cx + ny * cy) / f) / planeOffset;
    for (let view = 0; view < sources.length; view++) {
      const { A, b, gray, width: sw, height: sh } = sources[view];
      const h0 = A[0] + b[0] * m0, h1 = A[1] + b[0] * m1, h2 = A[2] + b[0] * m2;
      const h3 = A[3] + b[1] * m0, h4 = A[4] + b[1] * m1, h5 = A[5] + b[1] * m2;
      const h6 = A[6] + b[2] * m0, h7 = A[7] + b[2] * m1, h8 = A[8] + b[2] * m2;
      let sum = 0, sumSquares = 0, sumProduct = 0, sample = 0, ok = true;
      for (let j = 0; j < side && ok; j++) {
        const y = py + 0.5 + off[j];
        for (let i = 0; i < side; i++) {
          const x = px + 0.5 + off[i], z = h6 * x + h7 * y + h8;
          const u = (h0 * x + h1 * y + h2) / z - 0.5, total = (h3 * x + h4 * y + h5) / z - 0.5;
          if (!(z > 0 && u >= 0 && total >= 0 && u < sw - 1 && total < sh - 1)) { ok = false; break; }
          const x0 = u | 0, y0 = total | 0, fracX = u - x0, fracY = total - y0, texel = y0 * sw + x0;
          const value = ((1 - fracY) * ((1 - fracX) * gray[texel] + fracX * gray[texel + 1]) + fracY * ((1 - fracX) * gray[texel + sw] + fracX * gray[texel + sw + 1])) / 255;
          sum += value; sumSquares += value * value; sumProduct += value * patch[sample++];
        }
      }
      if (!ok) { best[view] = 2; continue; }
      const meanSource = sum / N, varianceSource = sumSquares / N - meanSource * meanSource;
      best[view] = varianceSource < 1e-6 ? 2 : 1 - (sumProduct / N - meanSource * mean) / Math.sqrt(varianceSource * vari);
    }
    best.sort();
    const viewsUsed = Math.min(BEST_VIEWS, best.length);
    let total = 0;
    for (let view = 0; view < viewsUsed; view++) total += best[view];
    return total / viewsUsed;
  };
  const iMin = 1 / maxDepth, iMax = 1 / minDepth;
  const n = [0, 0, -1];
  const randomNormal = (x: number, y: number, bx: number, by: number, bz: number, amount: number) => {
    n[0] = bx + (rand() * 2 - 1) * amount; n[1] = by + (rand() * 2 - 1) * amount; n[2] = bz + (rand() * 2 - 1) * amount;
    const length = Math.hypot(n[0], n[1], n[2]);
    n[0] /= length; n[1] /= length; n[2] /= length;
    const rx = (x + 0.5 - cx) / f, ry = (y + 0.5 - cy) / f;
    // Must face the camera, and not edge-on.
    if (n[0] * rx + n[1] * ry + n[2] > -0.15 * Math.hypot(rx, ry, 1)) { n[0] = bx; n[1] = by; n[2] = bz; }
  };
  const attempt = (pixel: number, candidateDepth: number, nx: number, ny: number, nz: number) => {
    if (!(candidateDepth >= minDepth && candidateDepth <= maxDepth)) return;
    const candidateCost = evaluate(candidateDepth, nx, ny, nz);
    if (candidateCost < cost[pixel]) { cost[pixel] = candidateCost; depth[pixel] = candidateDepth; normal[pixel * 3] = nx; normal[pixel * 3 + 1] = ny; normal[pixel * 3 + 2] = nz; }
  };
  const textured = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    loadPatch(x, y);
    const i = y * w + x;
    if (vari < MIN_VARIANCE) continue;
    textured[i] = 1;
    for (let k = 0; k < 2; k++) {
      randomNormal(x, y, 0, 0, -1, 0.7);
      attempt(i, 1 / (iMin + rand() * (iMax - iMin)), n[0], n[1], n[2]);
    }
  }
  for (let it = 0; it < job.iterations; it++) {
    const forward = it % 2 === 0, step = forward ? -1 : 1;
    for (let k = 0; k < w * h; k++) {
      const pixel = forward ? k : w * h - 1 - k;
      if (!textured[pixel]) continue;
      const x = pixel % w, y = (pixel / w) | 0;
      loadPatch(x, y);
      const rx = (x + 0.5 - cx) / f, ry = (y + 0.5 - cy) / f;
      for (const [dx, dy] of [[step, 0], [0, step]]) {
        const X = x + dx, Y = y + dy;
        if (X < 0 || Y < 0 || X >= w || Y >= h) continue;
        const neighbor = Y * w + X;
        if (!depth[neighbor]) continue;
        const a = normal[neighbor * 3], b = normal[neighbor * 3 + 1], c = normal[neighbor * 3 + 2];
        const planeDepth = (depth[neighbor] * (a * ((X + 0.5 - cx) / f) + b * ((Y + 0.5 - cy) / f) + c)) / (a * rx + b * ry + c);
        attempt(pixel, planeDepth, a, b, c);
      }
      const shrink = 0.5 ** (it + 1);
      if (!depth[pixel]) { randomNormal(x, y, 0, 0, -1, 0.7); attempt(pixel, 1 / (iMin + rand() * (iMax - iMin)), n[0], n[1], n[2]); continue; }
      const inverseDepth = 1 / depth[pixel], a = normal[pixel * 3], b = normal[pixel * 3 + 1], c = normal[pixel * 3 + 2];
      attempt(pixel, 1 / (inverseDepth + (rand() * 2 - 1) * shrink * 0.2 * (iMax - iMin)), a, b, c);
      randomNormal(x, y, a, b, c, shrink);
      attempt(pixel, 1 / (1 / depth[pixel] + (rand() * 2 - 1) * shrink * 0.02 * (iMax - iMin)), n[0], n[1], n[2]);
    }
  }
  return { width: w, height: h, depth, normal, cost };
}
