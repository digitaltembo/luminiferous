import { choleskySolve, cross, dot3, expSO3, mul3, mulVec3, normalize3, realRoots, transpose3 } from './math.ts';
import { ransac } from './twoview.ts';
import type { Camera, Pose } from './types.ts';
import { project } from './camera.ts';

/** Grunert's P3P. `X` holds world points (xyz), `x` normalised image points (xy). */
export function p3p(X: Float64Array, x: Float64Array, idx: ArrayLike<number>): Pose[] {
  const P = [0, 1, 2].map((k) => X.subarray(idx[k] * 3, idx[k] * 3 + 3));
  const j = [0, 1, 2].map((k) => normalize3([x[idx[k] * 2], x[idx[k] * 2 + 1], 1]));
  const dist2 = (a: Float64Array, b: Float64Array) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
  const a2 = dist2(P[1], P[2]), b2 = dist2(P[0], P[2]), c2 = dist2(P[0], P[1]);
  if (a2 < 1e-18 || b2 < 1e-18 || c2 < 1e-18) return [];
  const ca = dot3(j[1], j[2]), cb = dot3(j[0], j[2]), cg = dot3(j[0], j[1]);
  const q = (a2 - c2) / b2, s = (a2 + c2) / b2;
  const roots = realRoots([
    (1 + q) ** 2 - (4 * a2 / b2) * cg * cg,
    4 * (-q * (1 + q) * cb + (2 * a2 / b2) * cg * cg * cb - (1 - s) * ca * cg),
    2 * (q * q - 1 + 2 * q * q * cb * cb + (2 * (b2 - c2) / b2) * ca * ca - 4 * s * ca * cb * cg + (2 * (b2 - a2) / b2) * cg * cg),
    4 * (q * (1 - q) * cb - (1 - s) * ca * cg + (2 * c2 / b2) * ca * ca * cb),
    (q - 1) ** 2 - (4 * c2 / b2) * ca * ca,
  ]);
  const frame = (p0: ArrayLike<number>, p1: ArrayLike<number>, p2: ArrayLike<number>) => {
    const e1 = normalize3([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]);
    const e3 = normalize3(cross(e1, [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]]));
    const e2 = cross(e3, e1);
    return Float64Array.of(...e1, ...e2, ...e3);
  };
  const Fw = frame(P[0], P[1], P[2]);
  const out: Pose[] = [];
  for (const v of roots) {
    if (v <= 0) continue;
    const den = 2 * (cg - v * ca);
    if (Math.abs(den) < 1e-12) continue;
    const u = ((q - 1) * v * v - 2 * q * cb * v + 1 + q) / den;
    if (u <= 0) continue;
    const s1 = Math.sqrt(b2 / (1 + v * v - 2 * v * cb));
    const Q = [s1, u * s1, v * s1].map((k, i) => j[i].map((w) => w * k));
    const R = mul3(transpose3(frame(Q[0], Q[1], Q[2])), Fw);
    const r = mulVec3(R, P[0]);
    out.push({ R, t: Float64Array.of(Q[0][0] - r[0], Q[0][1] - r[1], Q[0][2] - r[2]) });
  }
  return out;
}

/** Robust camera pose from 2D-3D matches; `x` normalised, `threshold` in normalised units. */
export function ransacPose(X: Float64Array, x: Float64Array, threshold: number, maxIterations = 2000): { pose: Pose; inliers: number[] } | null {
  // Pose packed as R (9) + t (3) to share the generic RANSAC loop.
  const result = ransac({
    n: x.length / 2, sample: 3, maxIterations, threshold2: threshold * threshold,
    solve: (indices) => p3p(X, x, indices).map((solution) => Float64Array.of(...solution.R, ...solution.t)),
    error: (packed, i) => {
      const wx = X[i * 3], wy = X[i * 3 + 1], wz = X[i * 3 + 2];
      const depth = packed[6] * wx + packed[7] * wy + packed[8] * wz + packed[11];
      if (depth <= 1e-9) return Infinity;
      const dx = (packed[0] * wx + packed[1] * wy + packed[2] * wz + packed[9]) / depth - x[i * 2];
      const dy = (packed[3] * wx + packed[4] * wy + packed[5] * wz + packed[10]) / depth - x[i * 2 + 1];
      return dx * dx + dy * dy;
    },
  });
  return result && { pose: { R: result.model.slice(0, 9), t: result.model.slice(9) }, inliers: result.inliers };
}

/** Huber-weighted Levenberg–Marquardt refinement of a single pose against pixel observations. */
export function refinePose(cam: Camera, pose: Pose, X: Float64Array, uv: Float64Array, observations: number[], huber = 1.5, iterations = 20): Pose {
  let { R, t } = pose;
  let lambda = 1e-4;
  const projected = [0, 0];
  const cost = (candidate: Pose) => {
    let s = 0;
    for (const i of observations) {
      if (project(cam, candidate, X, i * 3, projected) <= 1e-9) { s += 1e6; continue; }
      const error = Math.hypot(projected[0] - uv[i * 2], projected[1] - uv[i * 2 + 1]);
      s += error <= huber ? error * error : huber * (2 * error - huber);
    }
    return s;
  };
  let current = cost({ R, t });
  const J = new Float64Array(12);
  for (let iteration = 0; iteration < iterations; iteration++) {
    const H = new Float64Array(36), gradient = new Float64Array(6);
    for (const i of observations) {
      const a = X[i * 3], b = X[i * 3 + 1], c = X[i * 3 + 2];
      const rx = R[0] * a + R[1] * b + R[2] * c, ry = R[3] * a + R[4] * b + R[5] * c, rz = R[6] * a + R[7] * b + R[8] * c;
      if (rz + t[2] <= 1e-9) continue;
      const [ex, ey] = reprojJacobian(cam, rx, ry, rz, t, uv[i * 2], uv[i * 2 + 1], J);
      const error = Math.hypot(ex, ey), w = error <= huber ? 1 : huber / error;
      for (let r = 0; r < 6; r++) {
        gradient[r] -= w * (J[r] * ex + J[6 + r] * ey);
        for (let k = 0; k <= r; k++) H[r * 6 + k] += w * (J[r] * J[k] + J[6 + r] * J[6 + k]);
      }
    }
    let improved = false;
    for (let tries = 0; tries < 8; tries++) {
      const A = H.slice(), delta = gradient.slice();
      for (let r = 0; r < 6; r++) A[r * 7] += lambda * (H[r * 7] + 1e-9);
      if (choleskySolve(A, delta, 6)) {
        const nR = mul3(expSO3(delta[0], delta[1], delta[2]), R);
        const nt = Float64Array.of(t[0] + delta[3], t[1] + delta[4], t[2] + delta[5]);
        const c = cost({ R: nR, t: nt });
        if (c < current) {
          improved = current - c > 1e-9 * current;
          R = nR; t = nt; current = c;
          lambda = Math.max(1e-10, lambda / 10);
          break;
        }
      }
      lambda *= 10;
    }
    if (!improved) break;
  }
  return { R, t };
}

/**
 * Residual and 2×6 Jacobian (rotation, translation) of a reprojection. `rx,ry,rz` is R·X; the rotation is
 * perturbed on the left, so ∂(exp(w)·R·X)/∂w = −[R·X]×.
 */
export function reprojJacobian(cam: Camera, rx: number, ry: number, rz: number, t: ArrayLike<number>, u: number, v: number, J: Float64Array): [number, number] {
  const iz = 1 / (rz + t[2]);
  const x = (rx + t[0]) * iz, y = (ry + t[1]) * iz;
  const r2 = x * x + y * y;
  const d = 1 + r2 * (cam.k1 + r2 * cam.k2), dd = 2 * (cam.k1 + 2 * r2 * cam.k2);
  const f = cam.f;
  const uxx = f * (d + x * x * dd), uxy = f * x * y * dd, uyy = f * (d + y * y * dd);
  // ∂(u,v)/∂(camera-frame point)
  const a0 = uxx * iz, a1 = uxy * iz, a2 = -(uxx * x + uxy * y) * iz;
  const b0 = uxy * iz, b1 = uyy * iz, b2 = -(uxy * x + uyy * y) * iz;
  J[0] = a2 * ry - a1 * rz; J[1] = a0 * rz - a2 * rx; J[2] = a1 * rx - a0 * ry; J[3] = a0; J[4] = a1; J[5] = a2;
  J[6] = b2 * ry - b1 * rz; J[7] = b0 * rz - b2 * rx; J[8] = b1 * rx - b0 * ry; J[9] = b0; J[10] = b1; J[11] = b2;
  return [f * d * x + cam.cx - u, f * d * y + cam.cy - v];
}
