/**
 * Finds stray points in a cloud. Real surfaces form large smooth patches; the leftovers of bad depth
 * estimates are small islands, or slivers that touch a surface but face another way.
 */

/** A balanced k-d tree stored as a permutation: each range is split at its middle element. */
export interface PointTree {
  count: number;
  /** xyz per point, in tree order. */
  points: Float32Array;
  /** Original index of each point. */
  order: Uint32Array;
  /** Split axis at each range's middle element. */
  axes: Uint32Array;
}

export const NEIGHBORS = 12, LEAF_SIZE = 8, NO_NEIGHBOR = 0xffffffff;

export function buildTree(positions: Float32Array, count: number): PointTree {
  const points = positions.slice(0, count * 3), order = Uint32Array.from({ length: count }, (_, i) => i), axes = new Uint32Array(count);
  for (let i = 0; i < points.length; i++) if (!Number.isFinite(points[i])) points[i] = 0;
  const swap = (a: number, b: number) => {
    const index = order[a]; order[a] = order[b]; order[b] = index;
    for (let axis = 0; axis < 3; axis++) { const value = points[a * 3 + axis]; points[a * 3 + axis] = points[b * 3 + axis]; points[b * 3 + axis] = value; }
  };
  const ranges = [0, count];
  while (ranges.length) {
    const end = ranges.pop()!, start = ranges.pop()!;
    if (end - start <= LEAF_SIZE) continue;
    let axis = 0, widest = -1;
    for (let candidate = 0; candidate < 3; candidate++) {
      let low = Infinity, high = -Infinity;
      for (let i = start; i < end; i++) { const value = points[i * 3 + candidate]; if (value < low) low = value; if (value > high) high = value; }
      if (high - low > widest) { widest = high - low; axis = candidate; }
    }
    // Quickselect the median into the middle.
    const middle = (start + end) >> 1;
    for (let low = start, high = end - 1; low < high;) {
      const pivot = points[((low + high) >> 1) * 3 + axis];
      let i = low, j = high;
      while (i <= j) {
        while (points[i * 3 + axis] < pivot) i++;
        while (points[j * 3 + axis] > pivot) j--;
        if (i <= j) swap(i++, j--);
      }
      if (middle <= j) high = j; else if (middle >= i) low = i; else break;
    }
    axes[middle] = axis;
    ranges.push(start, middle, middle + 1, end);
  }
  return { count, points, order, axes };
}

/** The nearest neighbours of points `first` to `last` (tree order), closest first. CPU reference for `noise-gpu.ts`. */
export function nearestNeighbors({ count, points, axes }: PointTree, first: number, last: number): Uint32Array {
  const result = new Uint32Array((last - first) * NEIGHBORS).fill(NO_NEIGHBOR);
  const distances = new Float64Array(NEIGHBORS), found = new Uint32Array(NEIGHBORS);
  const starts = new Uint32Array(64), ends = new Uint32Array(64), gaps = new Float64Array(64);
  for (let query = first; query < last; query++) {
    const x = points[query * 3], y = points[query * 3 + 1], z = points[query * 3 + 2];
    distances.fill(Infinity); found.fill(NO_NEIGHBOR);
    const visit = (i: number) => {
      if (i === query) return;
      const dx = points[i * 3] - x, dy = points[i * 3 + 1] - y, dz = points[i * 3 + 2] - z, distance = dx * dx + dy * dy + dz * dz;
      if (distance >= distances[NEIGHBORS - 1]) return;
      let slot = NEIGHBORS - 1;
      for (; slot > 0 && distances[slot - 1] > distance; slot--) { distances[slot] = distances[slot - 1]; found[slot] = found[slot - 1]; }
      distances[slot] = distance; found[slot] = i;
    };
    let depth = 1;
    starts[0] = 0; ends[0] = count; gaps[0] = 0;
    while (depth > 0) {
      depth--;
      const start = starts[depth], end = ends[depth], gap = gaps[depth];
      if (gap >= distances[NEIGHBORS - 1]) continue;
      if (end - start <= LEAF_SIZE) { for (let i = start; i < end; i++) visit(i); continue; }
      const middle = (start + end) >> 1, axis = axes[middle], offset = points[query * 3 + axis] - points[middle * 3 + axis];
      visit(middle);
      const farGap = Math.max(gap, offset * offset);
      starts[depth] = offset < 0 ? middle + 1 : start; ends[depth] = offset < 0 ? end : middle; gaps[depth++] = farGap;
      starts[depth] = offset < 0 ? start : middle + 1; ends[depth] = offset < 0 ? middle : end; gaps[depth++] = gap;
    }
    result.set(found, (query - first) * NEIGHBORS);
  }
  return result;
}

/** Normals from the plane through each point's neighbours, for clouds that have none. Their sign is arbitrary. */
function estimateNormals({ count, points }: PointTree, neighbors: Uint32Array): Float32Array {
  const normals = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    let used = 1, mx = points[i * 3], my = points[i * 3 + 1], mz = points[i * 3 + 2];
    for (let k = 0; k < NEIGHBORS; k++) { const j = neighbors[i * NEIGHBORS + k]; if (j !== NO_NEIGHBOR) { mx += points[j * 3]; my += points[j * 3 + 1]; mz += points[j * 3 + 2]; used++; } }
    mx /= used; my /= used; mz /= used;
    let xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
    for (let k = -1; k < NEIGHBORS; k++) {
      const j = k < 0 ? i : neighbors[i * NEIGHBORS + k];
      if (j === NO_NEIGHBOR) continue;
      const dx = points[j * 3] - mx, dy = points[j * 3 + 1] - my, dz = points[j * 3 + 2] - mz;
      xx += dx * dx; xy += dx * dy; xz += dx * dz; yy += dy * dy; yz += dy * dz; zz += dz * dz;
    }
    // Power iteration on trace·I − covariance converges to the direction of least spread.
    const trace = xx + yy + zz;
    let nx = 0.36, ny = 0.48, nz = 0.8;
    for (let step = 0; step < 24; step++) {
      const ax = (trace - xx) * nx - xy * ny - xz * nz, ay = (trace - yy) * ny - xy * nx - yz * nz, az = (trace - zz) * nz - xz * nx - yz * ny, length = Math.hypot(ax, ay, az);
      if (!length) break;
      nx = ax / length; ny = ay / length; nz = az / length;
    }
    normals[i * 3] = nx; normals[i * 3 + 1] = ny; normals[i * 3 + 2] = nz;
  }
  return normals;
}

/** How far apart (in multiples of the local spacing) and how differently oriented two neighbours on one surface may be. */
const MAX_GAP = 3, MIN_NORMAL_COS = 0.9, MIN_ESTIMATED_COS = 0.8;

/** Joins neighbours into smooth patches and marks (with 1, in the original order) points in patches smaller than `minPatch`. */
export function markSmallPatches(tree: PointTree, neighbors: Uint32Array, normals: Float32Array | undefined, minPatch: number): Uint8Array {
  const { count, points, order } = tree;
  const estimated = normals ? null : estimateNormals(tree, neighbors), minCos = normals ? MIN_NORMAL_COS : MIN_ESTIMATED_COS;
  const distance = (a: number, b: number) => Math.hypot(points[a * 3] - points[b * 3], points[a * 3 + 1] - points[b * 3 + 1], points[a * 3 + 2] - points[b * 3 + 2]);
  const alignment = (a: number, b: number) => {
    if (estimated) return Math.abs(estimated[a * 3] * estimated[b * 3] + estimated[a * 3 + 1] * estimated[b * 3 + 1] + estimated[a * 3 + 2] * estimated[b * 3 + 2]);
    const from = order[a] * 3, to = order[b] * 3;
    return normals![from] * normals![to] + normals![from + 1] * normals![to + 1] + normals![from + 2] * normals![to + 2];
  };
  const spacing = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    let sum = 0, used = 0;
    for (let k = 0; k < 4; k++) { const j = neighbors[i * NEIGHBORS + k]; if (j !== NO_NEIGHBOR) { sum += distance(i, j); used++; } }
    spacing[i] = used ? sum / used : 0;
  }
  const parent = Uint32Array.from({ length: count }, (_, i) => i), size = new Uint32Array(count).fill(1);
  const root = (i: number) => { while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i]; } return i; };
  for (let i = 0; i < count; i++) for (let k = 0; k < NEIGHBORS; k++) {
    const j = neighbors[i * NEIGHBORS + k];
    if (j === NO_NEIGHBOR || distance(i, j) > MAX_GAP * Math.min(spacing[i], spacing[j]) || alignment(i, j) < minCos) continue;
    let a = root(i), b = root(j);
    if (a === b) continue;
    if (size[a] < size[b]) [a, b] = [b, a];
    parent[b] = a; size[a] += size[b];
  }
  const noise = new Uint8Array(count);
  for (let i = 0; i < count; i++) if (size[root(i)] < minPatch) noise[order[i]] = 1;
  return noise;
}
