import { cross, det3, dot3, mul3, nullSpace, realRoots, rightSingular, rng, sampleDistinct, svd3, transpose3 } from './math.ts';
import type { Pose } from './types.ts';

/** Correspondences as x1,y1,x2,y2 per row. */
export type Corr = Float64Array;

/** Squared Sampson distance of a correspondence to an epipolar geometry x2ᵀ M x1 = 0. */
export function sampson(M: ArrayLike<number>, corr: Corr, i: number): number {
  const x1 = corr[i * 4], y1 = corr[i * 4 + 1], x2 = corr[i * 4 + 2], y2 = corr[i * 4 + 3];
  const l0 = M[0] * x1 + M[1] * y1 + M[2];
  const l1 = M[3] * x1 + M[4] * y1 + M[5];
  const l2 = M[6] * x1 + M[7] * y1 + M[8];
  const m0 = M[0] * x2 + M[3] * y2 + M[6];
  const m1 = M[1] * x2 + M[4] * y2 + M[7];
  const num = x2 * l0 + y2 * l1 + l2;
  return (num * num) / (l0 * l0 + l1 * l1 + m0 * m0 + m1 * m1 + 1e-300);
}

/** Similarity that centres points and scales them to unit size, for conditioning. */
function normalizer(corr: Corr, offset: number): [number, number, number] {
  const count = corr.length / 4;
  let meanX = 0, meanY = 0, spread = 0;
  for (let i = 0; i < count; i++) { meanX += corr[i * 4 + offset]; meanY += corr[i * 4 + offset + 1]; }
  meanX /= count; meanY /= count;
  for (let i = 0; i < count; i++) spread += Math.hypot(corr[i * 4 + offset] - meanX, corr[i * 4 + offset + 1] - meanY);
  return [(Math.SQRT2 * count) / (spread || 1), meanX, meanY];
}

function epipolarRows(corr: Corr, indices: ArrayLike<number>, count: number): Float64Array {
  const A = new Float64Array(count * 9);
  for (let row = 0; row < count; row++) {
    const at = indices[row] * 4;
    const x1 = corr[at], y1 = corr[at + 1], x2 = corr[at + 2], y2 = corr[at + 3];
    A.set([x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1], row * 9);
  }
  return A;
}

/** Seven-point fundamental matrix: up to three solutions. */
export function sevenPointF(corr: Corr, indices: ArrayLike<number>): Float64Array[] {
  const basis = nullSpace(epipolarRows(corr, indices, 7), 7, 9);
  const F1 = basis.subarray(0, 9), F2 = basis.subarray(9, 18);
  // det(F2 + λ(F1 − F2)) is a cubic in λ; recover it from four samples.
  const at = (lambda: number) => det3(Array.from(F1, (entry, i) => lambda * entry + (1 - lambda) * F2[i]));
  const p0 = at(0), p1 = at(1), pm = at(-1), p2 = at(2);
  const c0 = p0;
  const c2 = (p1 + pm) / 2 - p0;
  const c3 = (p2 - 2 * p1 + p0 - 2 * c2) / 6;
  const c1 = p1 - p0 - c2 - c3;
  return realRoots([c0, c1, c2, c3]).map((lambda) => Float64Array.from(F1, (entry, i) => lambda * entry + (1 - lambda) * F2[i]));
}

/** Least-squares eight-point fit with the rank-2 constraint enforced. */
export function eightPointF(corr: Corr, indices: ArrayLike<number>, count: number): Float64Array {
  const { vectors } = rightSingular(epipolarRows(corr, indices, count), count, 9);
  const { U, s, V } = svd3(vectors.subarray(0, 9));
  return mul3(mul3(U, [s[0], 0, 0, 0, s[1], 0, 0, 0, 0]), transpose3(V));
}

export interface RansacResult {
  model: Float64Array;
  inliers: number[];
}

interface RansacProblem {
  n: number;
  sample: number;
  solve(idx: number[]): Float64Array[];
  /** Squared residual of correspondence i. */
  error(model: Float64Array, i: number): number;
  /** Optional non-minimal refit from an inlier set. */
  refit?(model: Float64Array, inliers: number[]): Float64Array | null;
  threshold2: number;
  maxIterations: number;
  minIterations?: number;
  confidence?: number;
  seed?: number;
}

/** RANSAC with truncated-quadratic (MSAC) scoring, early rejection and local optimisation. */
export function ransac(problem: RansacProblem): RansacResult | null {
  if (problem.n < problem.sample) return null;
  const rand = rng(problem.seed ?? 1);
  const sampleIndices: number[] = [];
  let best: Float64Array | null = null;
  let bestCost = Infinity;
  const score = (hypothesis: Float64Array, limit: number) => {
    let cost = 0, inlierCount = 0;
    for (let i = 0; i < problem.n; i++) {
      const error = problem.error(hypothesis, i);
      if (error < problem.threshold2) { cost += error / problem.threshold2; inlierCount++; } else cost += 1;
      if (cost >= limit) return { cost: Infinity, inlierCount };
    }
    return { cost, inlierCount };
  };
  const inliersOf = (hypothesis: Float64Array) => {
    const r: number[] = [];
    for (let i = 0; i < problem.n; i++) if (problem.error(hypothesis, i) < problem.threshold2) r.push(i);
    return r;
  };
  let limit = problem.maxIterations;
  const logFailure = Math.log(1 - (problem.confidence ?? 0.9999));
  for (let iteration = 0; iteration < limit; iteration++) {
    sampleDistinct(rand, problem.n, problem.sample, sampleIndices);
    for (const minimal of problem.solve(sampleIndices)) {
      let hypothesis = minimal;
      let scored = score(hypothesis, bestCost);
      if (scored.cost >= bestCost) continue;
      if (problem.refit) {
        for (let k = 0; k < 3; k++) {
          const r = problem.refit(hypothesis, inliersOf(hypothesis));
          if (!r) break;
          const refitScore = score(r, scored.cost);
          if (refitScore.cost >= scored.cost) break;
          hypothesis = r; scored = refitScore;
        }
      }
      best = hypothesis;
      bestCost = scored.cost;
      const allInlierChance = (scored.inlierCount / problem.n) ** problem.sample;
      const needed = allInlierChance >= 1 ? 1 : logFailure / Math.log(1 - allInlierChance);
      limit = Math.min(problem.maxIterations, Math.max(problem.minIterations ?? 50, Math.ceil(needed)));
    }
  }
  if (!best) return null;
  return { model: best, inliers: inliersOf(best) };
}

/** Robust fundamental matrix from pixel correspondences. `threshold` is in pixels. */
export function ransacF(corr: Corr, threshold: number, maxIterations = 4000, seed = 1): RansacResult | null {
  const count = corr.length / 4;
  if (count < 8) return null;
  const [scaleA, meanAx, meanAy] = normalizer(corr, 0), [scaleB, meanBx, meanBy] = normalizer(corr, 2);
  const scale = (scaleA + scaleB) / 2; // one common scale keeps the Sampson distance proportional to pixels
  const normalized = new Float64Array(corr.length);
  for (let i = 0; i < count; i++) {
    normalized[i * 4] = (corr[i * 4] - meanAx) * scale; normalized[i * 4 + 1] = (corr[i * 4 + 1] - meanAy) * scale;
    normalized[i * 4 + 2] = (corr[i * 4 + 2] - meanBx) * scale; normalized[i * 4 + 3] = (corr[i * 4 + 3] - meanBy) * scale;
  }
  const result = ransac({
    n: count, sample: 7, seed, maxIterations, threshold2: (threshold * scale) ** 2,
    solve: (idx) => sevenPointF(normalized, idx),
    error: (matrix, i) => sampson(matrix, normalized, i),
    refit: (_, inl) => (inl.length >= 8 ? eightPointF(normalized, inl, inl.length) : null),
  });
  if (!result) return null;
  const T1 = [scale, 0, -scale * meanAx, 0, scale, -scale * meanAy, 0, 0, 1], T2t = [scale, 0, 0, 0, scale, 0, -scale * meanBx, -scale * meanBy, 1];
  return { model: mul3(mul3(T2t, result.model), T1), inliers: result.inliers };
}

// ---- Five-point essential matrix (Nistér 2004) ----
// Polynomials in (x, y, z). Degree-3 monomials are ordered so that Gauss-Jordan elimination on the
// first ten columns leaves the rows needed to build a 3×3 matrix of polynomials in z.
const MONO3 = ['300', '030', '210', '120', '201', '200', '021', '020', '111', '110',
  '102', '101', '100', '012', '011', '010', '003', '002', '001', '000'];
const MONO2 = ['200', '110', '101', '020', '011', '002', '100', '010', '001', '000'];
const MONO1 = ['100', '010', '001', '000'];
const addExp = (a: string, b: string) => [0, 1, 2].map((i) => +a[i] + +b[i]).join('');
const T11 = MONO1.map((a) => MONO1.map((b) => MONO2.indexOf(addExp(a, b))));
const T21 = MONO2.map((a) => MONO1.map((b) => MONO3.indexOf(addExp(a, b))));

function acc11(out: Float64Array, a: Float64Array, ao: number, b: Float64Array, bo: number, k: number) {
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) out[T11[i][j]] += k * a[ao + i] * b[bo + j];
}
function acc21(out: Float64Array, oo: number, a: Float64Array, b: Float64Array, bo: number, k: number) {
  for (let i = 0; i < 10; i++) for (let j = 0; j < 4; j++) out[oo + T21[i][j]] += k * a[i] * b[bo + j];
}

/** Essential matrices consistent with five correspondences in normalised coordinates. */
export function fivePointE(corr: Corr, indices: ArrayLike<number>): Float64Array[] {
  const nullspace = nullSpace(epipolarRows(corr, indices, 5), 5, 9);
  // E = x·N0 + y·N1 + z·N2 + N3, stored as one linear polynomial per entry.
  const E = new Float64Array(36);
  for (let e = 0; e < 9; e++) for (let k = 0; k < 4; k++) E[e * 4 + k] = nullspace[k * 9 + e];
  const M = new Float64Array(200);
  // det(E) = 0
  const minors: [number, number, number, number, number][] = [[4, 8, 5, 7, 0], [5, 6, 3, 8, 1], [3, 7, 4, 6, 2]];
  for (const [p, q, r, s, lead] of minors) {
    const m = new Float64Array(10);
    acc11(m, E, p * 4, E, q * 4, 1);
    acc11(m, E, r * 4, E, s * 4, -1);
    acc21(M, 0, m, E, lead * 4, 1);
  }
  // 2 E Eᵀ E − tr(E Eᵀ) E = 0
  const EEt: Float64Array[] = [];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    const m = new Float64Array(10);
    for (let k = 0; k < 3; k++) acc11(m, E, (i * 3 + k) * 4, E, (j * 3 + k) * 4, 1);
    EEt.push(m);
  }
  const half = new Float64Array(10);
  for (let k = 0; k < 10; k++) half[k] = 0.5 * (EEt[0][k] + EEt[4][k] + EEt[8][k]);
  for (const d of [0, 4, 8]) for (let k = 0; k < 10; k++) EEt[d][k] -= half[k];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
    for (let k = 0; k < 3; k++) acc21(M, (1 + i * 3 + j) * 20, EEt[i * 3 + k], E, (k * 3 + j) * 4, 1);

  for (let column = 0; column < 10; column++) {
    let pivotRow = column;
    for (let r = column + 1; r < 10; r++) if (Math.abs(M[r * 20 + column]) > Math.abs(M[pivotRow * 20 + column])) pivotRow = r;
    const pivot = M[pivotRow * 20 + column];
    if (Math.abs(pivot) < 1e-14) return [];
    for (let k = column; k < 20; k++) {
      const v = M[pivotRow * 20 + k] / pivot;
      M[pivotRow * 20 + k] = M[column * 20 + k];
      M[column * 20 + k] = v;
    }
    for (let r = 0; r < 10; r++) {
      const f = M[r * 20 + column];
      if (r === column || f === 0) continue;
      for (let k = column; k < 20; k++) M[r * 20 + k] -= f * M[column * 20 + k];
    }
  }
  // Rows 4/5, 6/7, 8/9 differ by a factor z in the leading monomial: subtract z × the second.
  const B: number[][][] = [];
  for (const r of [4, 6, 8]) {
    const e = (k: number) => M[r * 20 + 10 + k], f = (k: number) => M[(r + 1) * 20 + 10 + k];
    B.push([
      [e(2), e(1) - f(2), e(0) - f(1), -f(0)],
      [e(5), e(4) - f(5), e(3) - f(4), -f(3)],
      [e(9), e(8) - f(9), e(7) - f(8), e(6) - f(7), -f(6)],
    ]);
  }
  const mul = (a: number[], b: number[]) => {
    const r = new Array<number>(a.length + b.length - 1).fill(0);
    a.forEach((x, i) => b.forEach((y, j) => { r[i + j] += x * y; }));
    return r;
  };
  const sub = (a: number[], b: number[]) => Array.from({ length: Math.max(a.length, b.length) }, (_, i) => (a[i] ?? 0) - (b[i] ?? 0));
  const m0 = sub(mul(B[1][1], B[2][2]), mul(B[1][2], B[2][1]));
  const m1 = sub(mul(B[1][2], B[2][0]), mul(B[1][0], B[2][2]));
  const m2 = sub(mul(B[1][0], B[2][1]), mul(B[1][1], B[2][0]));
  const neg = (a: number[]) => a.map((v) => -v);
  const det = sub(sub(mul(B[0][0], m0), neg(mul(B[0][1], m1))), neg(mul(B[0][2], m2)));

  const evaluate = (p: number[], z: number) => p.reduceRight((v, k) => v * z + k, 0);
  const out: Float64Array[] = [];
  for (const z of realRoots(det)) {
    const b = B.map((row) => row.map((p) => evaluate(p, z)));
    // (x, y, 1) is the null vector: take the best-conditioned cross product of two rows.
    let v = cross(b[0], b[1]);
    for (const w of [cross(b[0], b[2]), cross(b[1], b[2])]) if (Math.abs(w[2]) > Math.abs(v[2])) v = w;
    if (Math.abs(v[2]) < 1e-14) continue;
    const x = v[0] / v[2], y = v[1] / v[2];
    const m = new Float64Array(9);
    let nrm = 0;
    for (let e = 0; e < 9; e++) {
      m[e] = x * nullspace[e] + y * nullspace[9 + e] + z * nullspace[18 + e] + nullspace[27 + e];
      nrm += m[e] * m[e];
    }
    nrm = 1 / Math.sqrt(nrm);
    for (let e = 0; e < 9; e++) m[e] *= nrm;
    out.push(m);
  }
  return out;
}

/** Robust essential matrix from normalised correspondences. `threshold` is in normalised units. */
export function ransacE(corr: Corr, threshold: number, maxIterations = 1000, seed = 1): RansacResult | null {
  return ransac({
    n: corr.length / 4, sample: 5, seed, maxIterations, threshold2: threshold * threshold,
    solve: (idx) => fivePointE(corr, idx),
    error: (model, i) => sampson(model, corr, i),
  });
}

/** Linear two-ray triangulation in the frame of camera 1 (P1 = [I|0]). Returns [X, Y, Z, depth in camera 2]. */
export function triangulateTwo(pose: Pose, x1: number, y1: number, x2: number, y2: number): [number, number, number, number] {
  // Midpoint of the closest approach between the rays d1 and Rᵀd2 from the second centre.
  const { R, t } = pose;
  const d2 = [R[0] * x2 + R[3] * y2 + R[6], R[1] * x2 + R[4] * y2 + R[7], R[2] * x2 + R[5] * y2 + R[8]];
  const c2 = [-(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]), -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]), -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2])];
  const d1 = [x1, y1, 1];
  const a = dot3(d1, d1), b = dot3(d1, d2), d = dot3(d2, d2), e = dot3(d1, c2), f = dot3(d2, c2);
  const den = a * d - b * b;
  if (den < 1e-14 * a * d) return [0, 0, -1, -1];
  const s = (e * d - b * f) / den, u = (b * e - a * f) / den;
  const X = [0, 1, 2].map((k) => 0.5 * (s * d1[k] + c2[k] + u * d2[k]));
  // s and u are the depths along the unit-z rays; their sign is the cheirality test.
  return [X[0], X[1], X[2], Math.min(s, u)];
}

/** Choose the physically valid (R, t) of an essential matrix by counting points in front of both cameras. */
export function poseFromE(E: Float64Array, corr: Corr, inliers: number[]): { pose: Pose; good: number } {
  const { U, V } = svd3(E);
  const W = [0, -1, 0, 1, 0, 0, 0, 0, 1];
  const Vt = transpose3(V);
  const R1 = mul3(mul3(U, W), Vt), R2 = mul3(mul3(U, transpose3(W)), Vt);
  const t = Float64Array.of(U[2], U[5], U[8]);
  let best = { pose: { R: R1, t }, good: -1 };
  for (const R of [R1, R2]) for (const sign of [1, -1]) {
    const pose = { R, t: t.map((v) => v * sign) };
    let good = 0;
    for (const i of inliers) if (triangulateTwo(pose, corr[i * 4], corr[i * 4 + 1], corr[i * 4 + 2], corr[i * 4 + 3])[3] > 0) good++;
    if (good > best.good) best = { pose, good };
  }
  return best;
}

/**
 * How badly F violates the essential-matrix constraint for focal lengths f1, f2, in [0, 1].
 * Zero when the two non-zero singular values of K2ᵀ F K1 agree.
 */
export function focalResidual(F: Float64Array, f1: number, c1: [number, number], f2: number, c2: [number, number]): number {
  const K1 = [f1, 0, c1[0], 0, f1, c1[1], 0, 0, 1], K2t = [f2, 0, 0, 0, f2, 0, c2[0], c2[1], 1];
  const { s } = svd3(mul3(mul3(K2t, F), K1));
  return s[0] > 0 ? (s[0] - s[1]) / (s[0] + s[1]) : 1;
}

