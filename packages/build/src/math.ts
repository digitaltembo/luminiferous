/** Small dense linear algebra. Matrices are row-major. */

export type Vec = Float64Array | number[];

export function mul3(a: Vec, b: Vec): Float64Array {
  const r = new Float64Array(9);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return r;
}

export function transpose3(a: Vec): Float64Array {
  return Float64Array.of(a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]);
}

export function mulVec3(a: Vec, v: Vec): Float64Array {
  return Float64Array.of(
    a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
    a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
    a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
  );
}

export function det3(m: Vec): number {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

export function inv3(m: Vec): Float64Array {
  const d = 1 / det3(m);
  return Float64Array.of(
    (m[4] * m[8] - m[5] * m[7]) * d, (m[2] * m[7] - m[1] * m[8]) * d, (m[1] * m[5] - m[2] * m[4]) * d,
    (m[5] * m[6] - m[3] * m[8]) * d, (m[0] * m[8] - m[2] * m[6]) * d, (m[2] * m[3] - m[0] * m[5]) * d,
    (m[3] * m[7] - m[4] * m[6]) * d, (m[1] * m[6] - m[0] * m[7]) * d, (m[0] * m[4] - m[1] * m[3]) * d,
  );
}

export function cross(a: Vec, b: Vec): Float64Array {
  return Float64Array.of(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}
export const dot3 = (a: Vec, b: Vec): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export function normalize3(a: Vec): Float64Array {
  const n = 1 / (Math.hypot(a[0], a[1], a[2]) || 1);
  return Float64Array.of(a[0] * n, a[1] * n, a[2] * n);
}

/** Rotation matrix for an axis-angle vector. */
export function expSO3(x: number, y: number, z: number): Float64Array {
  const t2 = x * x + y * y + z * z;
  const t = Math.sqrt(t2);
  const a = t < 1e-7 ? 1 - t2 / 6 : Math.sin(t) / t;
  const b = t < 1e-7 ? 0.5 - t2 / 24 : (1 - Math.cos(t)) / t2;
  return Float64Array.of(
    1 - b * (y * y + z * z), b * x * y - a * z, b * x * z + a * y,
    b * x * y + a * z, 1 - b * (x * x + z * z), b * y * z - a * x,
    b * x * z - a * y, b * y * z + a * x, 1 - b * (x * x + y * y),
  );
}

/** Re-orthonormalise a rotation that has accumulated rounding error. */
export function orthonormalize(R: Vec): Float64Array {
  const x = normalize3([R[0], R[1], R[2]]);
  const y0 = [R[3], R[4], R[5]];
  const d = dot3(x, y0);
  const y = normalize3([y0[0] - d * x[0], y0[1] - d * x[1], y0[2] - d * x[2]]);
  const z = cross(x, y);
  return Float64Array.of(...x, ...y, ...z);
}

/** [w, x, y, z] quaternion of a rotation matrix. */
export function rotationToQuat(R: Vec): [number, number, number, number] {
  const tr = R[0] + R[4] + R[8];
  let q: [number, number, number, number];
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    q = [s / 4, (R[7] - R[5]) / s, (R[2] - R[6]) / s, (R[3] - R[1]) / s];
  } else if (R[0] > R[4] && R[0] > R[8]) {
    const s = Math.sqrt(1 + R[0] - R[4] - R[8]) * 2;
    q = [(R[7] - R[5]) / s, s / 4, (R[1] + R[3]) / s, (R[2] + R[6]) / s];
  } else if (R[4] > R[8]) {
    const s = Math.sqrt(1 + R[4] - R[0] - R[8]) * 2;
    q = [(R[2] - R[6]) / s, (R[1] + R[3]) / s, s / 4, (R[5] + R[7]) / s];
  } else {
    const s = Math.sqrt(1 + R[8] - R[0] - R[4]) * 2;
    q = [(R[3] - R[1]) / s, (R[2] + R[6]) / s, (R[5] + R[7]) / s, s / 4];
  }
  return q;
}

/**
 * Eigen-decomposition of a symmetric n×n matrix by cyclic Jacobi rotations.
 * Eigenvalues ascend; eigenvector k is `vectors.subarray(k*n, k*n+n)`. `A` is destroyed.
 */
export function eigSym(A: Float64Array, n: number): { values: Float64Array; vectors: Float64Array } {
  const V = new Float64Array(n * n); // rows are eigenvectors
  for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 40; sweep++) {
    let off = 0, diag = 0;
    for (let i = 0; i < n; i++) {
      diag += A[i * n + i] * A[i * n + i];
      for (let j = i + 1; j < n; j++) off += A[i * n + j] * A[i * n + j];
    }
    if (off <= 1e-30 * diag || off === 0) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (apq === 0) continue;
        const theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const a = A[k * n + p], b = A[k * n + q];
          A[k * n + p] = c * a - s * b;
          A[k * n + q] = s * a + c * b;
        }
        for (let k = 0; k < n; k++) {
          const a = A[p * n + k], b = A[q * n + k];
          A[p * n + k] = c * a - s * b;
          A[q * n + k] = s * a + c * b;
          const va = V[p * n + k], vb = V[q * n + k];
          V[p * n + k] = c * va - s * vb;
          V[q * n + k] = s * va + c * vb;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => A[a * n + a] - A[b * n + b]);
  const values = new Float64Array(n), vectors = new Float64Array(n * n);
  order.forEach((o, k) => {
    values[k] = A[o * n + o];
    vectors.set(V.subarray(o * n, o * n + n), k * n);
  });
  return { values, vectors };
}

/** Eigenvectors of AᵀA for an m×n matrix, smallest first. The first ones span the (approximate) null space. */
export function rightSingular(A: Float64Array, m: number, n: number) {
  const N = new Float64Array(n * n);
  for (let r = 0; r < m; r++)
    for (let i = 0; i < n; i++) {
      const a = A[r * n + i];
      if (a !== 0) for (let j = i; j < n; j++) N[i * n + j] += a * A[r * n + j];
    }
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) N[i * n + j] = N[j * n + i];
  return eigSym(N, n);
}

/**
 * Orthonormal basis of the null space of an m×n matrix with m < n, one vector per row. Gaussian elimination
 * with full pivoting: far cheaper than an eigen-decomposition inside RANSAC loops. `A` is destroyed.
 */
export function nullSpace(A: Float64Array, m: number, n: number): Float64Array {
  const columns = Array.from({ length: n }, (_, i) => i); // columns[i]: original column now at position i
  for (let step = 0; step < m; step++) {
    let pivotRow = step, pivotCol = step, largest = 0;
    for (let r = step; r < m; r++) for (let c = step; c < n; c++) {
      const size = Math.abs(A[r * n + c]);
      if (size > largest) { largest = size; pivotRow = r; pivotCol = c; }
    }
    if (largest === 0) break;
    if (pivotRow !== step) for (let c = 0; c < n; c++) { const swap = A[step * n + c]; A[step * n + c] = A[pivotRow * n + c]; A[pivotRow * n + c] = swap; }
    if (pivotCol !== step) {
      for (let r = 0; r < m; r++) { const swap = A[r * n + step]; A[r * n + step] = A[r * n + pivotCol]; A[r * n + pivotCol] = swap; }
      [columns[step], columns[pivotCol]] = [columns[pivotCol], columns[step]];
    }
    const inverse = 1 / A[step * n + step];
    for (let c = step; c < n; c++) A[step * n + c] *= inverse;
    for (let r = 0; r < m; r++) {
      const factor = A[r * n + step];
      if (r === step || factor === 0) continue;
      for (let c = step; c < n; c++) A[r * n + c] -= factor * A[step * n + c];
    }
  }
  const basis = new Float64Array((n - m) * n);
  for (let k = 0; k < n - m; k++) {
    const row = basis.subarray(k * n, k * n + n);
    row[columns[m + k]] = 1;
    for (let r = 0; r < m; r++) row[columns[r]] = -A[r * n + m + k];
    for (let j = 0; j < k; j++) {
      let overlap = 0;
      for (let c = 0; c < n; c++) overlap += row[c] * basis[j * n + c];
      for (let c = 0; c < n; c++) row[c] -= overlap * basis[j * n + c];
    }
    let norm = 0;
    for (let c = 0; c < n; c++) norm += row[c] * row[c];
    norm = 1 / Math.sqrt(norm);
    for (let c = 0; c < n; c++) row[c] *= norm;
  }
  return basis;
}

/** SVD M = U diag(s) Vᵀ of a 3×3 matrix, s descending, U and V proper rotations up to the sign of s[2]. */
export function svd3(M: Vec): { U: Float64Array; s: [number, number, number]; V: Float64Array } {
  const { vectors } = rightSingular(Float64Array.from(M), 3, 3);
  const v0 = vectors.slice(6, 9), v1 = vectors.slice(3, 6), v2 = cross(v0, v1);
  const a0 = mulVec3(M, v0), a1 = mulVec3(M, v1), a2 = mulVec3(M, v2);
  const s0 = Math.hypot(...a0);
  const u0 = normalize3(a0);
  const d = dot3(u0, a1);
  const r1 = [a1[0] - d * u0[0], a1[1] - d * u0[1], a1[2] - d * u0[2]];
  const s1 = Math.hypot(...r1);
  let u1 = normalize3(r1);
  if (s1 < 1e-14 * s0) u1 = normalize3(cross(u0, Math.abs(u0[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]));
  const u2 = cross(u0, u1);
  return {
    U: Float64Array.of(u0[0], u1[0], u2[0], u0[1], u1[1], u2[1], u0[2], u1[2], u2[2]),
    s: [s0, s1, dot3(u2, a2)],
    V: Float64Array.of(v0[0], v1[0], v2[0], v0[1], v1[1], v2[1], v0[2], v1[2], v2[2]),
  };
}

/**
 * Solve A x = b in place for symmetric positive definite A (only the lower triangle is read).
 * Returns false if A is not positive definite.
 */
export function choleskySolve(A: Float64Array, b: Float64Array, n: number): boolean {
  for (let j = 0; j < n; j++) {
    const rj = j * n;
    for (let i = j; i < n; i++) {
      const ri = i * n;
      let s = A[ri + j];
      for (let k = 0; k < j; k++) s -= A[ri + k] * A[rj + k];
      if (i === j) {
        if (!(s > 0)) return false;
        A[rj + j] = Math.sqrt(s);
      } else A[ri + j] = s / A[rj + j];
    }
  }
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= A[i * n + k] * b[k];
    b[i] = s / A[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < n; k++) s -= A[k * n + i] * b[k];
    b[i] = s / A[i * n + i];
  }
  return true;
}

/** Real roots of c[0] + c[1]x + … (isolated by the roots of the derivative, then bisection + Newton). */
export function realRoots(coeffs: ArrayLike<number>): number[] {
  let n = coeffs.length - 1;
  let big = 0;
  for (let i = 0; i <= n; i++) big = Math.max(big, Math.abs(coeffs[i]));
  if (big === 0) return [];
  while (n > 0 && Math.abs(coeffs[n]) < 1e-14 * big) n--;
  if (n === 0) return [];
  const c = Array.from({ length: n + 1 }, (_, i) => coeffs[i] / coeffs[n]);
  if (n === 1) return [-c[0]];
  if (n === 2) {
    const disc = c[1] * c[1] - 4 * c[0];
    if (disc < 0) return [];
    const q = -0.5 * (c[1] + (c[1] >= 0 ? 1 : -1) * Math.sqrt(disc));
    return q === 0 ? [0] : [q, c[0] / q].sort((a, b) => a - b);
  }
  const f = (x: number) => { let v = 0; for (let i = n; i >= 0; i--) v = v * x + c[i]; return v; };
  const d = Array.from({ length: n }, (_, i) => c[i + 1] * (i + 1));
  const df = (x: number) => { let v = 0; for (let i = n - 1; i >= 0; i--) v = v * x + d[i]; return v; };
  // Fujiwara's bound on root magnitude.
  let bound = 0;
  for (let i = 1; i <= n; i++) bound = Math.max(bound, Math.abs(c[n - i]) ** (1 / i));
  bound = 2 * bound + 1e-9;
  const stops = [-bound, ...realRoots(d).filter((x) => Math.abs(x) < bound), bound];
  const roots: number[] = [];
  for (let i = 0; i + 1 < stops.length; i++) {
    let lo = stops[i], hi = stops[i + 1];
    let flo = f(lo);
    const fhi = f(hi);
    if (flo === 0) { if (roots[roots.length - 1] !== lo) roots.push(lo); continue; }
    if (flo * fhi > 0) continue;
    let x = 0.5 * (lo + hi);
    for (let it = 0; it < 100; it++) {
      const fx = f(x);
      if (fx === 0) break;
      if (fx * flo > 0) { lo = x; flo = fx; } else hi = x;
      let nx = x - fx / df(x);
      if (!(nx > lo && nx < hi)) nx = 0.5 * (lo + hi);
      if (Math.abs(nx - x) <= 1e-15 * Math.abs(nx) || hi - lo <= 1e-15 * Math.abs(x)) { x = nx; break; }
      x = nx;
    }
    roots.push(x);
  }
  return roots;
}

/** Deterministic PRNG (mulberry32), so reconstructions are reproducible. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function sampleDistinct(rand: () => number, n: number, k: number, out: number[]): number[] {
  out.length = 0;
  while (out.length < k) {
    const v = Math.floor(rand() * n);
    if (!out.includes(v)) out.push(v);
  }
  return out;
}

export function percentile(values: ArrayLike<number>, p: number): number {
  if (values.length === 0) return NaN;
  const s = Float64Array.from(values).sort();
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(p * s.length)))];
}
