import { describe, expect, it } from 'vitest';
import { create, globals } from 'webgpu';
import { findNoise, removePoints } from '../src/denoise.ts';
import { Gpu } from '../src/gpu.ts';
import { normalize3, rng } from '../src/math.ts';
import { buildTree, NEIGHBORS, nearestNeighbors } from '../src/noise.ts';
import { nearestNeighborsGpu } from '../src/noise-gpu.ts';

Object.assign(globalThis, globals);
const api = create([]) as unknown as GPU;
const hasGpu = (await api.requestAdapter()) !== null;

/** A bumpy floor and a wall, with floating clumps, loose dust, and slivers standing on the floor. The last points are the noise. */
function scene() {
  const random = rng(5), jitter = () => (random() - 0.5) * 0.004, anyDirection = () => [...normalize3([random() - 0.5, random() - 0.5, random() - 0.5])], points: number[][] = [];
  for (let a = 0; a < 120; a++) for (let b = 0; b < 120; b++) {
    const u = a / 100, v = b / 100;
    points.push([u + jitter(), 0.02 * Math.sin(8 * u) + jitter() / 4, v + jitter(), 0, 1, 0]);
    points.push([u + jitter(), v + 0.05, jitter() / 4, 0, 0, 1]);
  }
  const surface = points.length;
  for (let clump = 0; clump < 12; clump++) {
    const center = [random() * 1.2, 0.3 + random() * 0.6, 0.3 + random() * 0.8];
    for (let i = 0; i < 15; i++) points.push([...center.map((value) => value + jitter() * 6), 0, 0, 1]);
  }
  for (let i = 0; i < 100; i++) points.push([random() * 1.2, 0.2 + random(), 0.2 + random(), ...anyDirection()]);
  for (let i = 0; i < 12; i++) points.push([0.6, 0.01 * i, 0.6, 1, 0, 0]);
  const count = points.length;
  return {
    surface, count, positions: Float32Array.from(points.flatMap((point) => point.slice(0, 3))),
    normals: Float32Array.from(points.flatMap((point) => point.slice(3))), colors: Uint8Array.from({ length: count * 3 }, (_, i) => i),
  };
}

const share = (mask: Uint8Array, from: number, to: number) => mask.subarray(from, to).reduce((sum, value) => sum + value, 0) / (to - from);

describe('noise', () => {
  const cloud = scene();
  it('finds exact nearest neighbours', () => {
    const random = rng(9), count = 3000, positions = Float32Array.from({ length: count * 3 }, (_, i) => (i < 300 ? 0.5 : random())); // some coincide
    const tree = buildTree(positions, count), found = nearestNeighbors(tree, 100, 160);
    expect([...tree.order].sort((a, b) => a - b)).toEqual(Array.from({ length: count }, (_, i) => i));
    const distance = (a: number, b: number) => Math.hypot(...[0, 1, 2].map((axis) => tree.points[a * 3 + axis] - tree.points[b * 3 + axis]));
    for (let query = 100; query < 160; query++) {
      const truth = Array.from({ length: count }, (_, i) => i).filter((i) => i !== query).map((i) => distance(query, i)).sort((a, b) => a - b).slice(0, NEIGHBORS);
      expect([...found.subarray((query - 100) * NEIGHBORS, (query - 99) * NEIGHBORS)].map((i) => distance(query, i))).toEqual(truth);
    }
  });
  for (const [label, normals, found] of [['stored', cloud.normals, 0.95], ['estimated', undefined, 0.8]] as const) it(`separates noise from surfaces with ${label} normals`, async () => {
    const mask = await findNoise({ ...cloud, normals }, { gpu: false, workers: 0 });
    expect(share(mask, 0, cloud.surface)).toBeLessThan(0.02);
    expect(share(mask, cloud.surface, cloud.count)).toBeGreaterThan(found);
  });
  it('removes marked points and keeps the rest in order', () => {
    const mask = new Uint8Array(cloud.count).fill(1, 1);
    mask[4] = 0;
    const kept = removePoints(cloud, mask);
    expect(kept.count).toBe(2);
    expect([...kept.colors]).toEqual([0, 1, 2, 12, 13, 14]);
    expect(kept.positions.subarray(3)).toEqual(cloud.positions.subarray(12, 15));
    expect(kept.normals!.length).toBe(6);
  });
  it('copes with tiny and broken clouds', async () => {
    for (const count of [0, 1, 5]) expect((await findNoise({ count, positions: new Float32Array(count * 3).fill(NaN) }, { gpu: false, workers: 0 })).length).toBe(count);
  });
  it.skipIf(!hasGpu)('gives the same answer on the GPU', async () => {
    const gpu = (await Gpu.create(api))!, tree = buildTree(cloud.positions, cloud.count);
    const onGpu = await nearestNeighborsGpu(gpu, tree), onCpu = nearestNeighbors(tree, 0, cloud.count);
    gpu.destroy();
    let same = 0;
    for (let i = 0; i < onCpu.length; i++) if (onCpu[i] === onGpu[i]) same++;
    expect(same / onCpu.length).toBeGreaterThan(0.999);
  });
});
