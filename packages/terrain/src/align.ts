/**
 * Finds the exact direction of a photo by laying the computed ridges over the picture: the right orientation is the one
 * where they fall on edges. Compasses in phones are often 10° off, and panoramas have none.
 */
import { projectDirection, rotation, type Lens, type Orientation } from '@luminiferous/view/terrain';
import type { Ridges } from './horizon.ts';
import type { Pixels } from './images.ts';

export interface Alignment extends Orientation {
  /** Focal length over picture width, refined. */
  focal?: number;
  /** Mean edge strength along the ridges, above what random lines would get. */
  score: number;
  /** Best score of any clearly different direction. A trustworthy match beats it by a wide margin. */
  runnerUp: number;
}

export interface AlignOptions {
  /** Compass heading, to prefer nearby solutions. */
  heading?: number;
  /** Look only this many degrees to either side of `heading`. */
  within?: number;
}

/** Strength of horizontal edges, 0–1, less the average of the column so that busy areas do not attract lines. */
interface EdgeMap { width: number; height: number; values: Float32Array }

const WORK_WIDTH = 640, PANORAMA_PIXELS_PER_DEGREE = 9;

/** `reach` is the size in pixels of the regions compared above and below each pixel. */
function edgeMap({ width, height, data }: Pixels, reach: number): EdgeMap {
  const values = new Float32Array(width * height), sums = [0, 1, 2].map(() => new Float32Array(height + 1)), smooth = Math.max(1, Math.round(reach / 3));
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) for (let channel = 0; channel < 3; channel++) {
      let sum = 0, used = 0;
      for (let dx = -smooth; dx <= smooth; dx++) if (x + dx >= 0 && x + dx < width) { sum += data[(y * width + x + dx) * 4 + channel]; used++; }
      sums[channel][y + 1] = sums[channel][y] + sum / used;
    }
    let total = 0;
    for (let y = 1; y < height - 1; y++) {
      const above = Math.min(reach, y), below = Math.min(reach, height - y);
      let brightness = 0, contrast = 0;
      for (const sum of sums) { const change = (sum[y] - sum[y - above]) / above - (sum[y + below] - sum[y]) / below; brightness += change; contrast += Math.abs(change); }
      // Haze makes what is farther away, and so higher up, brighter. Snow against the sky is the exception.
      const strength = contrast * (brightness > 0 ? 1 : 0.6);
      total += values[y * width + x] = strength / (strength + 40);
    }
    for (let y = 0; y < height; y++) values[y * width + x] -= total / height;
  }
  return { width, height, values };
}

/** Sorted by azimuth. */
interface Rays { count: number; x: Float32Array; y: Float32Array; z: Float32Array; azimuth: Float32Array; weight: Float32Array }

function toRays(ridges: Ridges, keep: (index: number) => boolean): Rays {
  const chosen: number[] = [];
  for (let i = 0; i < ridges.count; i++) if (keep(i)) chosen.push(i);
  chosen.sort((a, b) => ridges.azimuth[a] - ridges.azimuth[b]);
  const rays: Rays = { count: chosen.length, x: new Float32Array(chosen.length), y: new Float32Array(chosen.length), z: new Float32Array(chosen.length), azimuth: new Float32Array(chosen.length), weight: new Float32Array(chosen.length) };
  chosen.forEach((i, k) => {
    const level = Math.cos(ridges.elevation[i]);
    rays.x[k] = level * Math.sin(ridges.azimuth[i]); rays.y[k] = Math.sin(ridges.elevation[i]); rays.z[k] = -level * Math.cos(ridges.azimuth[i]);
    rays.azimuth[k] = ridges.azimuth[i];
    rays.weight[k] = ridges.weight[i];
  });
  return rays;
}

const point = new Float64Array(2);

function lowerBound(sorted: Float32Array, value: number): number {
  let low = 0, high = sorted.length;
  while (low < high) { const middle = (low + high) >> 1; if (sorted[middle] < value) low = middle + 1; else high = middle; }
  return low;
}

/** Ridges that should be in the picture but fall above or below it count as misses. */
function scorePose(rays: Rays, edges: EdgeMap, lens: Lens, orientation: Orientation): number {
  const R = rotation(orientation), { width, height, values } = edges;
  // Skip what is certainly outside. Tilted pictures reach further to the sides, hence the margin.
  const reach = lens.projection === 'perspective' ? Math.min(180, (Math.atan(0.5 / lens.focal!) * 180) / Math.PI + 12 + Math.abs(orientation.pitch) / 2) : 180;
  const first = reach === 180 ? 0 : lowerBound(rays.azimuth, (((orientation.heading - reach + 720) % 360) * Math.PI) / 180), end = (reach * Math.PI) / 90;
  let hit = 0, total = 0;
  for (let step = 0; step < rays.count; step++) {
    const i = first + step < rays.count ? first + step : first + step - rays.count;
    if (reach < 180) { const past = rays.azimuth[i] - rays.azimuth[first < rays.count ? first : 0]; if ((past < 0 ? past + 2 * Math.PI : past) > end) break; }
    const x = rays.x[i], y = rays.y[i], z = rays.z[i];
    if (!projectDirection(lens, R[0] * x + R[1] * y + R[2] * z, R[3] * x + R[4] * y + R[5] * z, R[6] * x + R[7] * y + R[8] * z, point)) continue;
    const u = point[0];
    if (u < 0 || u >= 1) continue;
    total += rays.weight[i];
    const v = point[1] * height;
    if (v < 1 || v >= height - 1) continue;
    const row = Math.floor(v - 0.5), part = v - 0.5 - row, at = row * width + Math.floor(u * width);
    hit += rays.weight[i] * ((1 - part) * values[at] + part * values[at + width]);
  }
  return total ? hit / total : -1;
}

export function workSize(lens: Lens): number {
  return lens.projection === 'perspective' ? Math.round(WORK_WIDTH * Math.max(1, 1 / lens.aspect)) : Math.round(lens.width! * PANORAMA_PIXELS_PER_DEGREE);
}

const turn = (a: number, b: number) => Math.abs(((a - b + 540) % 360) - 180);

/** A photo made ready for comparing with the terrain, from many places if need be. */
export interface Subject { lens: Lens; coarse: EdgeMap; fine: EdgeMap[] }

export function prepare(picture: Pixels, lens: Lens): Subject {
  return { lens, coarse: edgeMap(picture, 12), fine: [8, 4, 2].map((reach) => edgeMap(picture, reach)) };
}

type Pose = Orientation & { score: number };

/** Searches all directions, or those near `heading`. */
export function alignToRidges(subject: Subject, ridges: Ridges, { heading, within = 180 }: AlignOptions = {}): Alignment {
  const { lens, coarse } = subject, panorama = lens.projection === 'equirectangular', stride = Math.max(1, Math.round((ridges.count - ridges.skyline) / 900));
  const rays = toRays(ridges, (i) => i >= ridges.skyline && i % stride === 0);
  const found: Pose[] = [], pitches = panorama ? [-6, 6] : [-28, 28], rolls = panorama ? [0] : [-3, 0, 3];
  // The coarse edges are more than a degree wide.
  for (let yaw = 0; yaw < 360; yaw++) {
    if (heading !== undefined && turn(yaw, heading) > within) continue;
    let best: Pose | null = null;
    for (const roll of rolls) for (let pitch = pitches[0]; pitch <= pitches[1]; pitch++) {
      const score = scorePose(rays, coarse, lens, { heading: yaw, pitch, roll }) + preference(yaw, heading);
      if (!best || score > best.score) best = { heading: yaw, pitch, roll, score };
    }
    found.push(best!);
  }
  found.sort((a, b) => b.score - a.score);
  const candidates: Pose[] = [];
  for (const candidate of found) if (candidates.length < 10 && candidates.every((other) => turn(other.heading, candidate.heading) > 3)) candidates.push(candidate);
  const refined = candidates.map((start) => refine(subject, ridges, start, heading)).sort((a, b) => b.score - a.score);
  const [best] = refined, runnerUp = refined.find((other) => turn(other.heading, best.heading) > 3)?.score ?? 0;
  return { ...best, runnerUp };
}

/** The compass only breaks ties: it moves the score by no more than a weak feature would. */
const preference = (candidate: number, heading?: number) => (heading === undefined ? 0 : 0.03 * Math.exp(-((turn(candidate, heading) / 25) ** 2)));

/** Improves an approximate direction and focal length. Starts at a finer level when `from` is higher. */
export function refine({ lens, fine }: Subject, ridges: Ridges, start: Orientation & { focal?: number }, heading?: number, from = 0): Omit<Alignment, 'runnerUp'> {
  const panorama = lens.projection === 'equirectangular', rays = toRays(ridges, (i) => ridges.count < 6000 || i % 2 === 0);
  let state = [start.heading, start.pitch, start.roll, start.focal && lens.focal ? start.focal / lens.focal : 1], score = 0;
  for (let level = from; level < fine.length; level++) {
    // Keep the focal length near what the camera reported.
    const evaluate = (at: number[]) => scorePose(rays, fine[level], panorama ? lens : { ...lens, focal: lens.focal! * at[3] }, { heading: at[0], pitch: at[1], roll: at[2] })
      - 4 * Math.max(0, Math.abs(at[3] - 1) - 0.04) + preference(at[0], heading);
    let steps = [1, 1, 1, panorama ? 0 : 0.02].map((step) => step / 2 ** level);
    score = evaluate(state);
    while (steps[0] > 0.01) {
      let improved = false;
      for (let axis = 0; axis < 4; axis++) for (const sign of [1, -1]) {
        if (!steps[axis]) continue;
        const next = [...state];
        next[axis] += sign * steps[axis];
        const value = evaluate(next);
        if (value > score) { state = next; score = value; improved = true; }
      }
      if (!improved) steps = steps.map((step) => step / 2);
    }
  }
  return { heading: (state[0] + 360) % 360, pitch: state[1], roll: state[2], focal: panorama ? undefined : lens.focal! * state[3], score };
}
