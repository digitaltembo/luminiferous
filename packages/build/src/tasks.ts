/** CPU work that can run in a worker. Payloads and results must be structured-cloneable. */
import { fuseDepthMaps, type FuseInput } from './fuse.ts';
import { hashDescriptors, matchHashed, type Hashes } from './match.ts';
import { patchMatchCpu, type StereoJob } from './mvs.ts';
import { buildTree, markSmallPatches, nearestNeighbors, type PointTree } from './noise.ts';
import { reconstructSparse, type SfmOptions, type SfmPhoto } from './sfm.ts';
import { sift, type SiftOptions } from './sift.ts';
import { ransacF } from './twoview.ts';
import type { PairMatches, Reconstruction } from './types.ts';

export interface VerifyJob {
  a: number;
  b: number;
  /** xy per match in each photo. */
  xyA: Float32Array;
  xyB: Float32Array;
  matches: Uint32Array;
}

export interface HashedDescriptors {
  descriptors: Uint8Array;
  hashes: Hashes;
}

export const tasks = {
  sift: (input: { gray: Float32Array; width: number; height: number; options: SiftOptions }) => sift(input.gray, input.width, input.height, input.options),
  hash: (input: { descriptors: Uint8Array; count: number; mean: Float32Array }) => hashDescriptors(input.descriptors, input.count, input.mean),
  match: (input: { query: HashedDescriptors; candidates: HashedDescriptors[]; ratio: number }) => input.candidates.map((candidate) => matchHashed(input.query.descriptors, input.query.hashes, candidate.descriptors, candidate.hashes, input.ratio)),
  verify: (input: { jobs: VerifyJob[]; threshold: number; minInliers: number }): PairMatches[] => input.jobs.flatMap((job) => {
    const matchCount = job.matches.length / 2;
    if (matchCount < input.minInliers) return [];
    const corr = new Float64Array(matchCount * 4);
    for (let i = 0; i < matchCount; i++) corr.set([job.xyA[i * 2], job.xyA[i * 2 + 1], job.xyB[i * 2], job.xyB[i * 2 + 1]], i * 4);
    const result = ransacF(corr, input.threshold);
    if (!result || result.inliers.length < input.minInliers) return [];
    const matches = new Uint32Array(result.inliers.length * 2);
    result.inliers.forEach((i, k) => { matches[k * 2] = job.matches[i * 2]; matches[k * 2 + 1] = job.matches[i * 2 + 1]; });
    return [{ a: job.a, b: job.b, matches, F: result.model }];
  }),
  sfm: (input: { photos: SfmPhoto[]; pairs: PairMatches[]; options: SfmOptions }, emit: (event: SfmEvent) => void) =>
    reconstructSparse(input.photos, input.pairs, { ...input.options, onProgress: (done, total) => emit({ done, total }), onModel: (model) => emit({ model }) }),
  stereo: (input: StereoJob) => patchMatchCpu(input),
  fuse: (input: FuseInput) => fuseDepthMaps(input),
  tree: (input: { positions: Float32Array; count: number }) => buildTree(input.positions, input.count),
  nearest: (input: { tree: PointTree; first: number; last: number }) => nearestNeighbors(input.tree, input.first, input.last),
  patches: (input: { tree: PointTree; neighbors: Uint32Array; normals?: Float32Array; minPatch: number }) => markSmallPatches(input.tree, input.neighbors, input.normals, input.minPatch),
};

export type SfmEvent = { done: number; total: number } | { model: Reconstruction };
export type Tasks = typeof tasks;
export type TaskName = keyof Tasks;
export type TaskInput<K extends TaskName> = Parameters<Tasks[K]>[0];
export type TaskResult<K extends TaskName> = ReturnType<Tasks[K]>;
