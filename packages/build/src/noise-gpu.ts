import { u32, type Gpu } from './gpu.ts';
import { LEAF_SIZE, NEIGHBORS, type PointTree } from './noise.ts';

/** Same search as `nearestNeighbors`, one invocation per point. */
const NEAREST = /* wgsl */ `
struct Params { count: u32, first: u32, batch: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> points: array<f32>;
@group(0) @binding(2) var<storage, read> axes: array<u32>;
@group(0) @binding(3) var<storage, read_write> neighbors: array<u32>;

const K = ${NEIGHBORS}u;
var<private> distances: array<f32, K>;
var<private> found: array<u32, K>;
var<private> self_index: u32;
var<private> here: vec3f;

fn point(i: u32) -> vec3f { return vec3f(points[i * 3u], points[i * 3u + 1u], points[i * 3u + 2u]); }

fn visit(i: u32) {
  if (i == self_index) { return; }
  let offset = point(i) - here;
  let dist = dot(offset, offset);
  if (dist >= distances[K - 1u]) { return; }
  var slot = K - 1u;
  while (slot > 0u) {
    if (distances[slot - 1u] <= dist) { break; }
    distances[slot] = distances[slot - 1u];
    found[slot] = found[slot - 1u];
    slot--;
  }
  distances[slot] = dist;
  found[slot] = i;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.batch) { return; }
  self_index = params.first + id.x;
  here = point(self_index);
  for (var k = 0u; k < K; k++) { distances[k] = 3.4e38; found[k] = 0xffffffffu; }
  var starts: array<u32, 32>;
  var ends: array<u32, 32>;
  var gaps: array<f32, 32>;
  starts[0] = 0u; ends[0] = params.count; gaps[0] = 0.0;
  var depth = 1u;
  while (depth > 0u) {
    depth--;
    let start = starts[depth];
    let end = ends[depth];
    let gap = gaps[depth];
    if (gap >= distances[K - 1u]) { continue; }
    if (end - start <= ${LEAF_SIZE}u) {
      for (var i = start; i < end; i++) { visit(i); }
      continue;
    }
    let middle = (start + end) >> 1u;
    let axis = axes[middle];
    let offset = here[axis] - points[middle * 3u + axis];
    visit(middle);
    let left = offset < 0.0;
    starts[depth] = select(start, middle + 1u, left);
    ends[depth] = select(middle, end, left);
    gaps[depth] = max(gap, offset * offset);
    depth++;
    starts[depth] = select(middle + 1u, start, left);
    ends[depth] = select(end, middle, left);
    gaps[depth] = gap;
    depth++;
  }
  for (var k = 0u; k < K; k++) { neighbors[id.x * K + k] = found[k]; }
}`;

/** Small enough that no single submission blocks the display for long. */
const BATCH = 1 << 17;

export async function nearestNeighborsGpu(gpu: Gpu, tree: PointTree, signal?: AbortSignal): Promise<Uint32Array> {
  const { count } = tree, result = new Uint32Array(count * NEIGHBORS);
  const points = gpu.storage(tree.points.byteLength, tree.points), axes = gpu.storage(tree.axes.byteLength, tree.axes);
  const neighbors = gpu.storage(Math.min(BATCH, count) * NEIGHBORS * 4), pipeline = gpu.pipeline('nearest-neighbors', NEAREST);
  try {
    for (let first = 0; first < count; first += BATCH) {
      signal?.throwIfAborted();
      const batch = Math.min(BATCH, count - first), params = gpu.uniform([u32(count), u32(first), u32(batch)]);
      gpu.compute((pass) => gpu.dispatch(pass, pipeline, [params, points, axes, neighbors], Math.ceil(batch / 64)));
      result.set(new Uint32Array(await gpu.read(neighbors, batch * NEIGHBORS * 4)), first * NEIGHBORS);
      params.destroy();
    }
  } finally {
    for (const buffer of [points, axes, neighbors]) buffer.destroy();
  }
  return result;
}
