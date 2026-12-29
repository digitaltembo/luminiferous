import { beforeAll, describe, expect, it } from 'vitest';
import { create, globals } from 'webgpu';
import { cameraCenter } from '../src/camera.ts';
import { Gpu } from '../src/gpu.ts';
import { descriptorMean, GpuMatcher, hashDescriptors, matchHashed } from '../src/match.ts';
import { mul3, transpose3 } from '../src/math.ts';
import { reconstruct, type ReconstructResult } from '../src/pipeline.ts';
import { siftGpu } from '../src/sift-gpu.ts';
import { sift, toGray } from '../src/sift.ts';
import type { Camera } from '../src/types.ts';
import { renderRoom } from './synthetic.ts';

const camera: Camera = { width: 320, height: 240, f: 300, cx: 160, cy: 120, k1: -0.08, k2: 0 };
const { photos, poses } = renderRoom(7, camera);
Object.assign(globalThis, globals);
let api: GPU | null = create([]) as unknown as GPU;
const hasGpu = (await api.requestAdapter()) !== null;
if (!hasGpu) api = null;

/** Checks poses up to the unknowable similarity transform, and the dense cloud against the true walls. */
function check({ reconstructions, unregistered }: ReconstructResult) {
  expect(unregistered).toEqual([]);
  expect(reconstructions.length).toBe(1);
  const [rec] = reconstructions, n = photos.length;
  expect(rec.photos.length).toBe(n);
  expect(rec.meanReprojectionError).toBeLessThan(0.5);
  expect(Math.abs(rec.cameras[0].f - camera.f) / camera.f).toBeLessThan(0.03);
  const centers = rec.photos.map((photo) => cameraCenter(photo.pose)), truth = poses.map(cameraCenter);
  const span = (list: ArrayLike<number>[], a: number, b: number) => Math.hypot(list[a][0] - list[b][0], list[a][1] - list[b][1], list[a][2] - list[b][2]);
  const scale = span(truth, 0, n - 1) / span(centers, 0, n - 1);
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) {
    const relative = mul3(rec.photos[b].pose.R, transpose3(rec.photos[a].pose.R)), expected = mul3(poses[b].R, transpose3(poses[a].R));
    const trace = mul3(relative, transpose3(expected));
    expect((Math.acos(Math.min(1, (trace[0] + trace[4] + trace[8] - 1) / 2)) * 180) / Math.PI).toBeLessThan(0.7);
    expect(Math.abs(span(centers, a, b) * scale - span(truth, a, b))).toBeLessThan(0.03);
  }
  // Express dense points in the first camera, then in the true world: they must lie on a wall (x, y or z = 0).
  const { dense } = rec, { R, t } = rec.photos[0].pose, origin = cameraCenter(poses[0]);
  expect(dense!.count).toBeGreaterThan(3000);
  let onWall = 0;
  for (let i = 0; i < dense!.count; i++) {
    const X = dense!.positions.subarray(i * 3, i * 3 + 3);
    const local = [0, 1, 2].map((row) => (R[row * 3] * X[0] + R[row * 3 + 1] * X[1] + R[row * 3 + 2] * X[2] + t[row]) * scale);
    const world = [0, 1, 2].map((axis) => poses[0].R[axis] * local[0] + poses[0].R[3 + axis] * local[1] + poses[0].R[6 + axis] * local[2] + origin[axis]);
    if (Math.min(...world.map(Math.abs)) < 0.06) onWall++;
  }
  expect(onWall / dense!.count).toBeGreaterThan(0.95);
}

describe('reconstruction of a synthetic room', () => {
  it('recovers cameras and walls on the CPU', async () => {
    const stages = new Set<string>();
    const result = await reconstruct(photos, { gpu: false, workers: 0, dense: { maxSize: 200, minConsistent: 1 }, onProgress: ({ stage }) => stages.add(stage) });
    expect(result.gpu).toBe(false);
    expect([...stages]).toEqual(['features', 'matching', 'mapping', 'stereo', 'fusion']);
    check(result);
  }, 180000);
  it.skipIf(!hasGpu)('recovers cameras and walls on the GPU', async () => {
    const result = await reconstruct(photos, { gpu: api!, workers: 0, dense: { minConsistent: 1 } });
    expect(result.gpu).toBe(true);
    check(result);
  }, 180000);
  it('can be cancelled', async () => {
    const controller = new AbortController();
    const running = reconstruct({ ...photos, length: photos.length }, { gpu: false, workers: 0, dense: false, signal: controller.signal, onProgress: () => controller.abort() });
    await expect(running).rejects.toThrow(/abort/i);
  });
  it('reports photos that do not belong', async () => {
    const stranger = { ...photos[0], name: 'blank.png', rgba: new Uint8Array(photos[0].rgba.length).fill(90) };
    const result = await reconstruct([...photos.slice(0, 5), stranger], { gpu: false, workers: 0, dense: false });
    expect(result.reconstructions[0].photos.length).toBe(5);
    expect(result.unregistered).toEqual([5]);
  }, 180000);
});

describe.skipIf(!hasGpu)('GPU stages agree with the CPU reference', () => {
  let gpu: Gpu;
  const features = photos.slice(0, 2).map((photo) => sift(toGray(photo.rgba, 320 * 240), 320, 240, { maxFeatures: 4000 }));
  beforeAll(async () => { gpu = (await Gpu.create(api!))!; });
  it('SIFT', async () => {
    const onGpu = await siftGpu(gpu, toGray(photos[0].rgba, 320 * 240), 320, 240, { maxFeatures: 4000 });
    expect(Math.abs(onGpu.count - features[0].count)).toBeLessThanOrEqual(features[0].count * 0.01);
    let same = 0;
    for (let i = 0; i < features[0].count; i++) for (let j = 0; j < onGpu.count; j++) {
      if (Math.abs(features[0].keypoints[i * 4] - onGpu.keypoints[j * 4]) < 0.05 && Math.abs(features[0].keypoints[i * 4 + 1] - onGpu.keypoints[j * 4 + 1]) < 0.05) { same++; break; }
    }
    expect(same / features[0].count).toBeGreaterThan(0.98);
  });
  it('matching', async () => {
    const matcher = new GpuMatcher(gpu, 0.8);
    features.forEach((set, i) => matcher.add(i, set.descriptors, set.count));
    const [exact] = await matcher.match([[0, 1]]);
    matcher.destroy();
    const mean = descriptorMean(features), [a, b] = features.map((set) => hashDescriptors(set.descriptors, set.count, mean));
    const hashed = matchHashed(features[0].descriptors, a, features[1].descriptors, b, 0.8);
    const pairs = (list: Uint32Array) => new Set(Array.from({ length: list.length / 2 }, (_, i) => `${list[i * 2]}-${list[i * 2 + 1]}`));
    const truth = pairs(exact), found = [...pairs(hashed)].filter((pair) => truth.has(pair)).length;
    expect(truth.size).toBeGreaterThan(50);
    expect(found / truth.size).toBeGreaterThan(0.85);
  });
});
