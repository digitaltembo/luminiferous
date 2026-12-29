import { describe, expect, it } from 'vitest';
import { choleskySolve, det3, expSO3, mul3, realRoots, rng, svd3, transpose3 } from '../src/math.ts';
import { focalResidual, poseFromE, ransacE, ransacF, triangulateTwo } from '../src/twoview.ts';
import { p3p, ransacPose, refinePose } from '../src/pnp.ts';
import { project, unproject } from '../src/camera.ts';
import type { Camera } from '../src/types.ts';

const close = (a: ArrayLike<number>, b: ArrayLike<number>, d = 6) => Array.from(b).forEach((v, i) => expect(a[i]).toBeCloseTo(v, d));

function scene(n: number, seed: number, planar = false) {
  const r = rng(seed);
  const R = expSO3(0.1, -0.4, 0.05), t = Float64Array.of(0.9, 0.1, 0.3);
  const X = new Float64Array(n * 3), c = new Float64Array(n * 4);
  for (let i = 0; i < n; i++) {
    X[i * 3] = r() * 4 - 2; X[i * 3 + 1] = r() * 4 - 2;
    X[i * 3 + 2] = planar ? 6 + 0.3 * X[i * 3] : 4 + r() * 5;
    const P = X.subarray(i * 3, i * 3 + 3);
    const q = [0, 1, 2].map((k) => R[k * 3] * P[0] + R[k * 3 + 1] * P[1] + R[k * 3 + 2] * P[2] + t[k]);
    c.set([P[0] / P[2], P[1] / P[2], q[0] / q[2], q[1] / q[2]], i * 4);
  }
  return { R, t, X, c, r };
}
const unit = (v: ArrayLike<number>) => { const n = Math.hypot(v[0], v[1], v[2]); return [v[0] / n, v[1] / n, v[2] / n]; };

describe('math', () => {
  it('finds all real roots', () => {
    // (x-1)(x+2)(x-3)(x-0.5)(x²+1)
    let p = [1];
    for (const f of [[-1, 1], [2, 1], [-3, 1], [-0.5, 1], [1, 0, 1]]) {
      const q = new Array(p.length + f.length - 1).fill(0);
      p.forEach((a, i) => f.forEach((b, j) => { q[i + j] += a * b; }));
      p = q;
    }
    close(realRoots(p), [-2, 0.5, 1, 3], 9);
  });
  it('decomposes 3×3 matrices, including rank 2', () => {
    for (const M of [[2, 1, 0, -1, 3, 4, 0.5, 1, 7], [1, 2, 3, 4, 5, 6, 7, 8, 9]]) {
      const { U, s, V } = svd3(M);
      expect(det3(U)).toBeCloseTo(1, 9);
      expect(det3(V)).toBeCloseTo(1, 9);
      close(mul3(mul3(U, [s[0], 0, 0, 0, s[1], 0, 0, 0, s[2]]), transpose3(V)), M, 9);
    }
  });
  it('solves SPD systems', () => {
    const b = Float64Array.of(6, 5);
    expect(choleskySolve(Float64Array.of(4, 2, 2, 3), b, 2)).toBe(true);
    close(b, [1, 1]);
  });
});

describe('two-view geometry', () => {
  for (const planar of [false, true]) it(`recovers pose with outliers (${planar ? 'planar' : 'general'} scene)`, () => {
    const { R, t, c, r } = scene(200, 3, planar);
    for (let i = 0; i < 60; i++) c[i * 4 + 2] += (r() - 0.5) * 1.5;
    const res = ransacE(c, 1e-3)!;
    expect(res.inliers.length).toBeGreaterThanOrEqual(140);
    const { pose } = poseFromE(res.model, c, res.inliers);
    close(pose.R, R, 3); // borderline outliers can sit inside the threshold
    close(pose.t, unit(t), 2);
  });
  it('recovers F and the focal length it implies', () => {
    const { c, r } = scene(150, 5);
    const px = c.map((v, i) => v * 900 + (i % 2 ? 300 : 400));
    for (let i = 0; i < 50; i++) px[i * 4 + 3] += (r() - 0.5) * 300;
    const res = ransacF(px, 1)!;
    expect(res.inliers.length).toBeGreaterThanOrEqual(100);
    const at = (f: number) => focalResidual(res.model, f, [400, 300], f, [400, 300]);
    expect(at(900)).toBeLessThan(1e-3);
    expect(at(900)).toBeLessThan(at(600));
    expect(at(900)).toBeLessThan(at(1400));
  });
  it('triangulates', () => {
    const { R, t, X, c } = scene(20, 9);
    for (let i = 0; i < 20; i++) {
      const p = triangulateTwo({ R, t }, c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]);
      close(p, X.subarray(i * 3, i * 3 + 3));
      expect(p[3]).toBeGreaterThan(0);
    }
  });
});

describe('absolute pose', () => {
  it('p3p contains the true pose', () => {
    for (let seed = 1; seed < 60; seed++) {
      const { R, t, X, c } = scene(3, seed);
      const x = Float64Array.from([0, 1, 2].flatMap((i) => [c[i * 4 + 2], c[i * 4 + 3]]));
      const err = p3p(X, x, [0, 1, 2]).map((p) => Math.max(...p.R.map((v, i) => Math.abs(v - R[i])), ...p.t.map((v, i) => Math.abs(v - t[i]))));
      expect(Math.min(...err)).toBeLessThan(1e-5);
    }
  });
  it('survives outliers and refines with distortion', () => {
    const cam: Camera = { width: 800, height: 600, f: 700, cx: 400, cy: 300, k1: -0.1, k2: 0.02 };
    const { R, t, X, r } = scene(100, 11);
    const uv = new Float64Array(200), x = new Float64Array(200), q = [0, 0];
    for (let i = 0; i < 100; i++) {
      project(cam, { R, t }, X, i * 3, q);
      if (i < 40) q[0] += r() * 200 + 20;
      uv.set(q, i * 2);
      unproject(cam, q[0], q[1], q);
      x.set(q, i * 2);
    }
    const res = ransacPose(X, x, 4 / cam.f)!;
    expect(res.inliers.length).toBeGreaterThanOrEqual(60);
    const pose = refinePose(cam, res.pose, X, uv, res.inliers);
    close(pose.R, R, 5);
    close(pose.t, t, 5);
  });
});
