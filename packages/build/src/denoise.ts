import { withEngine, type EngineOptions } from './engine.ts';
import { NEIGHBORS } from './noise.ts';
import { nearestNeighborsGpu } from './noise-gpu.ts';
import type { PointCloud } from './types.ts';

export interface NoiseOptions extends EngineOptions {
  /** Smooth patches with fewer points than this count as noise. Higher removes more. Default: 1/3000 of the cloud, between 20 and 500. */
  minPatch?: number;
}

/**
 * Finds stray points in a dense cloud. Returns one byte per point, 1 for noise, and leaves the cloud alone,
 * so the result can be toggled in a viewer or applied with `removePoints`. Not meant for sparse clouds, which have no surfaces.
 */
export function findNoise(cloud: Pick<PointCloud, 'count' | 'positions' | 'normals'>, options: NoiseOptions = {}): Promise<Uint8Array> {
  const { count, positions, normals } = cloud;
  const minPatch = options.minPatch ?? Math.min(500, Math.max(20, count / 3000));
  return withEngine(options, async (gpu, runner) => {
    const tree = await runner.run('tree', { positions, count });
    let neighbors: Uint32Array;
    if (gpu) neighbors = await nearestNeighborsGpu(gpu, tree, options.signal);
    else {
      neighbors = new Uint32Array(count * NEIGHBORS);
      const share = Math.max(1, Math.ceil(count / runner.concurrency));
      await Promise.all(Array.from({ length: Math.ceil(count / share) }, async (_, part) => {
        const first = part * share;
        neighbors.set(await runner.run('nearest', { tree, first, last: Math.min(count, first + share) }), first * NEIGHBORS);
      }));
    }
    return runner.run('patches', { tree, neighbors, normals, minPatch });
  });
}

/** A copy of the cloud without the points marked in `mask`. */
export function removePoints(cloud: PointCloud, mask: Uint8Array): PointCloud {
  let count = 0;
  for (let i = 0; i < cloud.count; i++) if (!mask[i]) count++;
  const positions = new Float32Array(count * 3), colors = new Uint8Array(count * 3), normals = cloud.normals && new Float32Array(count * 3);
  for (let i = 0, to = 0; i < cloud.count; i++) {
    if (mask[i]) continue;
    for (let k = 0; k < 3; k++, to++) { positions[to] = cloud.positions[i * 3 + k]; colors[to] = cloud.colors[i * 3 + k]; if (normals) normals[to] = cloud.normals![i * 3 + k]; }
  }
  return { count, positions, colors, normals };
}
