import { choleskySolve, expSO3, inv3, mul3, orthonormalize } from './math.ts';
import { reprojJacobian } from './pnp.ts';
import type { Camera, Pose } from './types.ts';

export interface BundleProblem {
  cameras: Camera[];
  /** Cameras whose focal length and distortion are optimised. */
  freeCameras: Set<number>;
  poses: { camera: number; pose: Pose; free: boolean }[];
  /** xyz per point, updated in place. */
  points: Float64Array;
  /** Observations grouped by point: point p owns [offsets[p], offsets[p+1]). */
  offsets: Uint32Array;
  obsPose: Uint32Array;
  /** Pixel positions, xy per observation. */
  uv: Float64Array;
  huber?: number;
  iterations?: number;
  /** Stop when a step improves the cost by less than this fraction. */
  tolerance?: number;
}

/**
 * Sparse bundle adjustment: Levenberg–Marquardt with a Huber loss, eliminating points through the Schur
 * complement and solving the dense reduced camera system by Cholesky. Updates cameras, poses and points
 * in place and returns the final RMS reprojection error.
 */
export function bundleAdjust(problem: BundleProblem): number {
  const huber = problem.huber ?? 1;
  const numPoints = problem.offsets.length - 1;
  // Column layout: 6 per free pose, then 3 (log f, k1, k2) per free camera.
  let numCols = 0;
  const poseCol = problem.poses.map((entry) => (entry.free ? (numCols += 6) - 6 : -1));
  const camCol = problem.cameras.map((_, index) => (problem.freeCameras.has(index) ? (numCols += 3) - 3 : -1));
  if (numCols === 0 && numPoints === 0) return 0;

  const residuals = (cams: Camera[], poses: Pose[], xyz: Float64Array) => {
    let cost = 0, squaredSum = 0;
    for (let point = 0; point < numPoints; point++) {
      const X = xyz[point * 3], Y = xyz[point * 3 + 1], Z = xyz[point * 3 + 2];
      for (let obs = problem.offsets[point]; obs < problem.offsets[point + 1]; obs++) {
        const poseIndex = problem.obsPose[obs], { R, t } = poses[poseIndex], cam = cams[problem.poses[poseIndex].camera];
        const z = R[6] * X + R[7] * Y + R[8] * Z + t[2];
        if (z <= 1e-9) { cost += 1e8; continue; }
        const x = (R[0] * X + R[1] * Y + R[2] * Z + t[0]) / z, y = (R[3] * X + R[4] * Y + R[5] * Z + t[1]) / z;
        const r2 = x * x + y * y, scale = cam.f * (1 + r2 * (cam.k1 + r2 * cam.k2));
        const ex = scale * x + cam.cx - problem.uv[obs * 2], ey = scale * y + cam.cy - problem.uv[obs * 2 + 1];
        const e2 = ex * ex + ey * ey;
        squaredSum += e2;
        const e = Math.sqrt(e2);
        cost += e <= huber ? e2 : huber * (2 * e - huber);
      }
    }
    return { cost, squaredSum };
  };

  let cams = problem.cameras.map((item) => ({ ...item }));
  let poses = problem.poses.map((entry) => entry.pose);
  let points = problem.points.slice();
  let { cost, squaredSum } = residuals(cams, poses, points);
  let lambda = 1e-4;
  const J = new Float64Array(12);
  const maxTrack = Math.max(0, ...Array.from({ length: Math.min(numPoints, 1e5) }, (_, point) => problem.offsets[point + 1] - problem.offsets[point]));
  const capacity = maxTrack * 6 + problem.cameras.length * 3;
  const touched = new Int32Array(capacity);
  const camLocal = new Int32Array(problem.cameras.length);

  const H = new Float64Array(numCols * numCols), gradient = new Float64Array(numCols); // camera block (lower triangle) and gradient
  const V = new Float64Array(numPoints * 9), pointGradient = new Float64Array(numPoints * 3);
  // Per point: list of touched camera columns and the coupling block W (cols × 3).
  const couplingStart = new Uint32Array(numPoints + 1);
  for (let point = 0; point < numPoints; point++) {
    let width = 0;
    const seen = new Set<number>();
    for (let obs = problem.offsets[point]; obs < problem.offsets[point + 1]; obs++) {
      const poseIndex = problem.obsPose[obs];
      if (poseCol[poseIndex] >= 0) width += 6;
      const item = problem.poses[poseIndex].camera;
      if (camCol[item] >= 0 && !seen.has(item)) { seen.add(item); width += 3; }
    }
    couplingStart[point + 1] = couplingStart[point] + width;
  }
  const W = new Float64Array(couplingStart[numPoints] * 3), couplingCols = new Int32Array(couplingStart[numPoints]);

  for (let it = 0; it < (problem.iterations ?? 20); it++) {
    H.fill(0); gradient.fill(0); V.fill(0); pointGradient.fill(0); W.fill(0);
    for (let point = 0; point < numPoints; point++) {
      const X = points[point * 3], Y = points[point * 3 + 1], Z = points[point * 3 + 2];
      let width = 0;
      camLocal.fill(-1);
      const couplingBase = couplingStart[point];
      for (let obs = problem.offsets[point]; obs < problem.offsets[point + 1]; obs++) {
        const poseIndex = problem.obsPose[obs], { R, t } = poses[poseIndex], cameraIndex = problem.poses[poseIndex].camera, cam = cams[cameraIndex];
        const poseCol0 = poseCol[poseIndex], camCol0 = camCol[cameraIndex];
        let poseLocal = -1, camLocal0 = -1;
        if (poseCol0 >= 0) { poseLocal = width; for (let q = 0; q < 6; q++) touched[width++] = poseCol0 + q; }
        if (camCol0 >= 0) {
          if (camLocal[cameraIndex] < 0) { camLocal[cameraIndex] = width; for (let q = 0; q < 3; q++) touched[width++] = camCol0 + q; }
          camLocal0 = camLocal[cameraIndex];
        }
        const rx = R[0] * X + R[1] * Y + R[2] * Z, ry = R[3] * X + R[4] * Y + R[5] * Z, rz = R[6] * X + R[7] * Y + R[8] * Z;
        if (rz + t[2] <= 1e-9) continue;
        const [ex, ey] = reprojJacobian(cam, rx, ry, rz, t, problem.uv[obs * 2], problem.uv[obs * 2 + 1], J);
        const e = Math.hypot(ex, ey), w = e <= huber ? 1 : huber / e;
        // Point Jacobian = ∂/∂(camera point) · R
        const jx = [J[3] * R[0] + J[4] * R[3] + J[5] * R[6], J[3] * R[1] + J[4] * R[4] + J[5] * R[7], J[3] * R[2] + J[4] * R[5] + J[5] * R[8]];
        const jy = [J[9] * R[0] + J[10] * R[3] + J[11] * R[6], J[9] * R[1] + J[10] * R[4] + J[11] * R[7], J[9] * R[2] + J[10] * R[5] + J[11] * R[8]];
        for (let r = 0; r < 3; r++) {
          pointGradient[point * 3 + r] -= w * (jx[r] * ex + jy[r] * ey);
          for (let q = 0; q < 3; q++) V[point * 9 + r * 3 + q] += w * (jx[r] * jx[q] + jy[r] * jy[q]);
        }
        if (poseLocal >= 0) for (let r = 0; r < 6; r++) {
          const weightedU = w * J[r], weightedV = w * J[6 + r];
          gradient[poseCol0 + r] -= weightedU * ex + weightedV * ey;
          for (let q = 0; q <= r; q++) H[(poseCol0 + r) * numCols + poseCol0 + q] += weightedU * J[q] + weightedV * J[6 + q];
          for (let q = 0; q < 3; q++) W[(couplingBase + poseLocal + r) * 3 + q] += weightedU * jx[q] + weightedV * jy[q];
        }
        if (camLocal0 >= 0) {
          const iz = 1 / (rz + t[2]), x = (rx + t[0]) * iz, y = (ry + t[1]) * iz, r2 = x * x + y * y;
          const scale = cam.f * (1 + r2 * (cam.k1 + r2 * cam.k2)), fr2 = cam.f * r2;
          const intrU = [scale * x, fr2 * x, fr2 * r2 * x], intrV = [scale * y, fr2 * y, fr2 * r2 * y];
          for (let r = 0; r < 3; r++) {
            gradient[camCol0 + r] -= w * (intrU[r] * ex + intrV[r] * ey);
            for (let q = 0; q <= r; q++) H[(camCol0 + r) * numCols + camCol0 + q] += w * (intrU[r] * intrU[q] + intrV[r] * intrV[q]);
            if (poseCol0 >= 0) for (let q = 0; q < 6; q++) H[(camCol0 + r) * numCols + poseCol0 + q] += w * (intrU[r] * J[q] + intrV[r] * J[6 + q]);
            for (let q = 0; q < 3; q++) W[(couplingBase + camLocal0 + r) * 3 + q] += w * (intrU[r] * jx[q] + intrV[r] * jy[q]);
          }
        }
      }
      for (let q = 0; q < width; q++) couplingCols[couplingBase + q] = touched[q];
    }

    let accepted = false, converged = false;
    for (let tries = 0; tries < 8 && !accepted; tries++) {
      const S = H.slice(), rhs = gradient.slice();
      for (let i = 0; i < numCols; i++) S[i * numCols + i] += lambda * Math.max(H[i * numCols + i], 1e-6);
      const Vinv = new Float64Array(numPoints * 9);
      for (let i = 0; i < numPoints; i++) {
        const v = V.slice(i * 9, i * 9 + 9);
        for (const d of [0, 4, 8]) v[d] += lambda * v[d] + 1e-12;
        const vi = inv3(v);
        if (!Number.isFinite(vi[0])) continue;
        Vinv.set(vi, i * 9);
        const g0 = pointGradient[i * 3], g1 = pointGradient[i * 3 + 1], g2 = pointGradient[i * 3 + 2];
        for (let r = couplingStart[i]; r < couplingStart[i + 1]; r++) {
          const a = W[r * 3], b = W[r * 3 + 1], c = W[r * 3 + 2];
          const y0 = a * vi[0] + b * vi[3] + c * vi[6], y1 = a * vi[1] + b * vi[4] + c * vi[7], y2 = a * vi[2] + b * vi[5] + c * vi[8];
          const R = couplingCols[r];
          rhs[R] -= y0 * g0 + y1 * g1 + y2 * g2;
          const row = R * numCols;
          for (let q = couplingStart[i]; q < couplingStart[i + 1]; q++) {
            const C = couplingCols[q];
            if (C <= R) S[row + C] -= y0 * W[q * 3] + y1 * W[q * 3 + 1] + y2 * W[q * 3 + 2];
          }
        }
      }
      if (numCols && !choleskySolve(S, rhs, numCols)) { lambda *= 10; continue; }
      const nextCams = cams.map((c, i) => {
        const k = camCol[i];
        return k < 0 ? c : { ...c, f: c.f * Math.exp(Math.max(-0.5, Math.min(0.5, rhs[k]))), k1: c.k1 + rhs[k + 1], k2: c.k2 + rhs[k + 2] };
      });
      const nextPoses = poses.map((q, i) => {
        const k = poseCol[i];
        if (k < 0) return q;
        return {
          R: orthonormalize(mul3(expSO3(rhs[k], rhs[k + 1], rhs[k + 2]), q.R)),
          t: Float64Array.of(q.t[0] + rhs[k + 3], q.t[1] + rhs[k + 4], q.t[2] + rhs[k + 5]),
        };
      });
      const nextPoints = points.slice();
      for (let i = 0; i < numPoints; i++) {
        let a = pointGradient[i * 3], b = pointGradient[i * 3 + 1], c = pointGradient[i * 3 + 2];
        for (let r = couplingStart[i]; r < couplingStart[i + 1]; r++) {
          const d = rhs[couplingCols[r]];
          a -= W[r * 3] * d; b -= W[r * 3 + 1] * d; c -= W[r * 3 + 2] * d;
        }
        const o = i * 9;
        nextPoints[i * 3] += Vinv[o] * a + Vinv[o + 1] * b + Vinv[o + 2] * c;
        nextPoints[i * 3 + 1] += Vinv[o + 3] * a + Vinv[o + 4] * b + Vinv[o + 5] * c;
        nextPoints[i * 3 + 2] += Vinv[o + 6] * a + Vinv[o + 7] * b + Vinv[o + 8] * c;
      }
      const r = residuals(nextCams, nextPoses, nextPoints);
      if (r.cost < cost) {
        converged = cost - r.cost < (problem.tolerance ?? 1e-6) * cost;
        cams = nextCams; poses = nextPoses; points = nextPoints; cost = r.cost; squaredSum = r.squaredSum;
        lambda = Math.max(1e-12, lambda / 10);
        accepted = true;
      } else lambda *= 10;
    }
    if (!accepted || converged) break;
  }
  cams.forEach((c, i) => Object.assign(problem.cameras[i], c));
  poses.forEach((q, i) => { problem.poses[i].pose = q; });
  problem.points.set(points);
  return Math.sqrt(squaredSum / Math.max(1, problem.obsPose.length));
}
