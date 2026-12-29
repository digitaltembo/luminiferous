/**
 * Descriptor matching. The GPU path compares everything with everything; the CPU path uses cascade
 * hashing (Cheng et al., CVPR 2014) to look at only a small fraction of candidates.
 */
import { f32, type Gpu, u32 } from './gpu.ts';
import { rng } from './math.ts';

const DIM = 128;
const TABLES = 6, BUCKET_BITS = 8, CODE_WORDS = 4;

/** Hash codes of one image's descriptors, valid only against others made with the same `mean`. */
export interface Hashes {
  count: number;
  /** CODE_WORDS × 32-bit code per descriptor. */
  codes: Uint32Array;
  /** Bucket per (table, descriptor). */
  buckets: Uint8Array;
}

let planes: Float32Array | undefined;
function projections(): Float32Array {
  if (planes) return planes;
  const bits = CODE_WORDS * 32 + TABLES * BUCKET_BITS;
  const random = rng(12345);
  planes = new Float32Array(bits * DIM);
  for (let i = 0; i < planes.length; i++) planes[i] = Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  return planes;
}

export function descriptorMean(sets: { count: number; descriptors: Uint8Array }[]): Float32Array {
  const sum = new Float64Array(DIM);
  let sampled = 0;
  for (const set of sets) {
    const step = Math.max(1, Math.floor(set.count / 1000));
    for (let i = 0; i < set.count; i += step, sampled++) for (let k = 0; k < DIM; k++) sum[k] += set.descriptors[i * DIM + k];
  }
  return Float32Array.from(sum, (total) => total / (sampled || 1));
}

export function hashDescriptors(desc: Uint8Array, count: number, mean: Float32Array): Hashes {
  const projection = projections();
  const codes = new Uint32Array(count * CODE_WORDS), buckets = new Uint8Array(count * TABLES);
  const centred = new Float32Array(DIM);
  const bit = (bitIndex: number) => {
    let sum = 0;
    for (let k = 0, offset = bitIndex * DIM; k < DIM; k++) sum += projection[offset + k] * centred[k];
    return sum > 0 ? 1 : 0;
  };
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < DIM; k++) centred[k] = desc[i * DIM + k] - mean[k];
    let bitIndex = 0;
    for (let word = 0; word < CODE_WORDS; word++) {
      let value = 0;
      for (let k = 0; k < 32; k++) value = (value << 1) | bit(bitIndex++);
      codes[i * CODE_WORDS + word] = value;
    }
    for (let table = 0; table < TABLES; table++) {
      let value = 0;
      for (let k = 0; k < BUCKET_BITS; k++) value = (value << 1) | bit(bitIndex++);
      buckets[table * count + i] = value;
    }
  }
  return { count, codes, buckets };
}

const popcount = (bits: number) => {
  bits -= (bits >>> 1) & 0x55555555;
  bits = (bits & 0x33333333) + ((bits >>> 2) & 0x33333333);
  return Math.imul((bits + (bits >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
};

/** Mutual nearest neighbours passing Lowe's ratio test, as interleaved index pairs. */
export function matchHashed(descriptorsA: Uint8Array, hashesA: Hashes, descriptorsB: Uint8Array, hashesB: Hashes, ratio: number): Uint32Array {
  // For each table, bucket b's members as a counting-sorted list.
  const starts: Uint32Array[] = [], lists: Uint32Array[] = [];
  for (let table = 0; table < TABLES; table++) {
    const start = new Uint32Array((1 << BUCKET_BITS) + 1), members = new Uint32Array(hashesB.count);
    for (let j = 0; j < hashesB.count; j++) start[hashesB.buckets[table * hashesB.count + j] + 1]++;
    for (let bucket = 0; bucket < 1 << BUCKET_BITS; bucket++) start[bucket + 1] += start[bucket];
    const cursor = start.slice();
    for (let j = 0; j < hashesB.count; j++) members[cursor[hashesB.buckets[table * hashesB.count + j]]++] = j;
    starts.push(start); lists.push(members);
  }
  const TOP = 8;
  const seen = new Int32Array(hashesB.count).fill(-1);
  const bestA = new Int32Array(hashesA.count).fill(-1);
  const bestB = new Int32Array(hashesB.count).fill(-1), bestDistanceB = new Float64Array(hashesB.count).fill(Infinity);
  const topHamming = new Int32Array(TOP), topIndex = new Int32Array(TOP);
  const ratioSquared = ratio * ratio;
  for (let i = 0; i < hashesA.count; i++) {
    let kept = 0;
    const code = i * CODE_WORDS;
    const code0 = hashesA.codes[code], code1 = hashesA.codes[code + 1], code2 = hashesA.codes[code + 2], code3 = hashesA.codes[code + 3];
    for (let table = 0; table < TABLES; table++) {
      const bucket = hashesA.buckets[table * hashesA.count + i], members = lists[table];
      for (let entry = starts[table][bucket], end = starts[table][bucket + 1]; entry < end; entry++) {
        const j = members[entry];
        if (seen[j] === i) continue;
        seen[j] = i;
        const offset = j * CODE_WORDS;
        const hamming = popcount(code0 ^ hashesB.codes[offset]) + popcount(code1 ^ hashesB.codes[offset + 1]) + popcount(code2 ^ hashesB.codes[offset + 2]) + popcount(code3 ^ hashesB.codes[offset + 3]);
        if (kept === TOP && hamming >= topHamming[TOP - 1]) continue;
        let slot = kept < TOP ? kept++ : TOP - 1;
        while (slot > 0 && topHamming[slot - 1] > hamming) { topHamming[slot] = topHamming[slot - 1]; topIndex[slot] = topIndex[slot - 1]; slot--; }
        topHamming[slot] = hamming; topIndex[slot] = j;
      }
    }
    let nearest = Infinity, second = Infinity, nearestIndex = -1;
    for (let entry = 0; entry < kept; entry++) {
      let distance = 0;
      for (let k = 0, offsetA = i * DIM, offsetB = topIndex[entry] * DIM; k < DIM; k++) { const diff = descriptorsA[offsetA + k] - descriptorsB[offsetB + k]; distance += diff * diff; }
      if (distance < nearest) { second = nearest; nearest = distance; nearestIndex = topIndex[entry]; } else if (distance < second) second = distance;
    }
    if (nearestIndex < 0) continue;
    if (nearest < bestDistanceB[nearestIndex]) { bestDistanceB[nearestIndex] = nearest; bestB[nearestIndex] = i; }
    if (nearest < ratioSquared * second) bestA[i] = nearestIndex;
  }
  const out: number[] = [];
  for (let i = 0; i < hashesA.count; i++) if (bestA[i] >= 0 && bestB[bestA[i]] === i) out.push(i, bestA[i]);
  return Uint32Array.from(out);
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/** Widens packed bytes to half floats, scaled so that a RootSIFT descriptor has unit length. */
const UNPACK = /* wgsl */ `
enable f16;
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f16>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < arrayLength(&src)) { dst[i] = vec4<f16>(unpack4x8unorm(src[i]) * ${255 / 512}); }
}`;

/**
 * Nearest and second-nearest neighbour by dot product; descriptors are unit length, so d² = 2 − 2·dot.
 * Half floats are several times faster than packed bytes on the GPUs tested. Each 16-element partial
 * sum is widened before adding up, which keeps the ratio test accurate.
 */
const matchShader = (mode: 'f16' | 'dot4' | 'u32') => /* wgsl */ `
${mode === 'f16' ? 'enable f16;' : mode === 'dot4' ? 'requires packed_4x8_integer_dot_product;' : ''}
alias D = ${mode === 'f16' ? 'mat4x4<f16>' : 'vec4u'};
struct Params { countA: u32, countB: u32, at: u32, ratioSquared: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<D>;
@group(0) @binding(2) var<storage, read> b: array<D>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;
fn dp(x: D, y: D) -> f32 {
${mode === 'f16' ? 'return f32(dot(x[0], y[0]) + dot(x[1], y[1]) + dot(x[2], y[2]) + dot(x[3], y[3]));'
    : mode === 'dot4' ? 'return f32(dot4U8Packed(x.x, y.x) + dot4U8Packed(x.y, y.y) + dot4U8Packed(x.z, y.z) + dot4U8Packed(x.w, y.w)) / 262144.0;'
    : `let m = vec4u(255u);
  return f32(dot(x & m, y & m) + dot((x >> vec4u(8u)) & m, (y >> vec4u(8u)) & m) + dot((x >> vec4u(16u)) & m, (y >> vec4u(16u)) & m) + dot(x >> vec4u(24u), y >> vec4u(24u))) / 262144.0;`}
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.countA) { return; }
  let i = id.x * 8u;
${mode === 'f16' ? range(8).map((k) => `  let q${k} = a[i + ${k}u];`).join('\n') : '  var q: array<D, 8>;\n  for (var k = 0u; k < 8u; k++) { q[k] = a[i + k]; }'}
  var s1 = -1.0; var s2 = -1.0; var j1 = 0x7fffffffu;
  for (var j = 0u; j < params.countB; j++) {
    let o = j * 8u;
${mode === 'f16' ? `    let s = ${range(8).map((k) => `dp(q${k}, b[o + ${k}u])`).join(' + ')};` : '    var s = 0.0;\n    for (var k = 0u; k < 8u; k++) { s += dp(q[k], b[o + k]); }'}
    if (s > s1) { s2 = s1; s1 = s; j1 = j; } else if (s > s2) { s2 = s; }
  }
  // Bit 31 marks a nearest neighbour that fails the ratio test but still counts for mutuality.
  out[params.at + id.x] = select(j1 | 0x80000000u, j1, 1.0 - s1 < params.ratioSquared * (1.0 - s2));
}`;

/** Brute-force matcher that keeps descriptors on the GPU between calls. */
export class GpuMatcher {
  private gpu: Gpu;
  private ratio: number;
  private buffers = new Map<number, { buffer: GPUBuffer; count: number }>();

  constructor(gpu: Gpu, ratio: number) {
    this.gpu = gpu;
    this.ratio = ratio;
  }

  add(id: number, descriptors: Uint8Array, count: number): void {
    const { gpu } = this, bytes = gpu.storage(count * DIM, descriptors.subarray(0, count * DIM));
    if (!gpu.features.f16 || !count) { this.buffers.set(id, { buffer: bytes, count }); return; }
    const wide = gpu.storage(count * DIM * 2), groups = Math.ceil(count / 2); // 32 words each, 64 per group
    gpu.compute((pass) => gpu.dispatch(pass, gpu.pipeline('match-unpack', UNPACK), [bytes, wide], groups));
    bytes.destroy();
    this.buffers.set(id, { buffer: wide, count });
  }

  /** Match a batch of pairs. `limit` considers only each image's first features (the largest ones). */
  async match(pairs: [number, number][], limit = Infinity): Promise<Uint32Array[]> {
    const { gpu } = this, pipeline = gpu.pipeline('match', () => matchShader(gpu.features.f16 ? 'f16' : gpu.features.dot4 ? 'dot4' : 'u32'));
    const plan = pairs.map(([a, b]) => {
      const first = this.buffers.get(a)!, second = this.buffers.get(b)!;
      return { first, second, countA: Math.min(first.count, limit), countB: Math.min(second.count, limit), at: 0 };
    });
    let total = 0;
    for (const item of plan) { item.at = total; total += item.countA + item.countB; }
    if (total === 0) return pairs.map(() => new Uint32Array(0));
    const results = gpu.storage(total * 4), trash: GPUBuffer[] = [results];
    gpu.compute((pass) => {
      for (const item of plan) {
        if (!item.countA || !item.countB) continue;
        const forward = gpu.uniform([u32(item.countA), u32(item.countB), u32(item.at), f32(this.ratio ** 2)]);
        const backward = gpu.uniform([u32(item.countB), u32(item.countA), u32(item.at + item.countA), f32(this.ratio ** 2)]);
        trash.push(forward, backward);
        gpu.dispatch(pass, pipeline, [forward, item.first.buffer, item.second.buffer, results], Math.ceil(item.countA / 64));
        gpu.dispatch(pass, pipeline, [backward, item.second.buffer, item.first.buffer, results], Math.ceil(item.countB / 64));
      }
    });
    const nearest = new Uint32Array(await gpu.read(results));
    for (const buffer of trash) buffer.destroy();
    return plan.map((item) => {
      const matches: number[] = [];
      if (item.countA && item.countB) for (let i = 0; i < item.countA; i++) {
        const j = nearest[item.at + i];
        if (j < 0x80000000 && (nearest[item.at + item.countA + j] & 0x7fffffff) === i) matches.push(i, j);
      }
      return Uint32Array.from(matches);
    });
  }

  destroy(): void {
    for (const entry of this.buffers.values()) entry.buffer.destroy();
    this.buffers.clear();
  }
}
