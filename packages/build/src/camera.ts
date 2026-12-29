import type { Camera, Pose } from './types.ts';

/** Pixel → undistorted normalised image coordinates. */
export function unproject(c: Camera, u: number, v: number, out: Float64Array | number[]): void {
  const xd = (u - c.cx) / c.f, yd = (v - c.cy) / c.f;
  let x = xd, y = yd;
  if (c.k1 !== 0 || c.k2 !== 0) {
    for (let i = 0; i < 20; i++) {
      const r2 = x * x + y * y;
      const d = 1 + r2 * (c.k1 + r2 * c.k2);
      const nx = xd / d, ny = yd / d;
      const e = Math.abs(nx - x) + Math.abs(ny - y);
      x = nx; y = ny;
      if (e < 1e-10) break;
    }
  }
  out[0] = x;
  out[1] = y;
}

/** Project a world point. Returns depth; `out` receives the pixel position when depth > 0. */
export function project(c: Camera, p: Pose, X: ArrayLike<number>, o: number, out: Float64Array | number[]): number {
  const { R, t } = p;
  const a = X[o], b = X[o + 1], d = X[o + 2];
  const z = R[6] * a + R[7] * b + R[8] * d + t[2];
  if (z <= 1e-9) return z;
  const x = (R[0] * a + R[1] * b + R[2] * d + t[0]) / z;
  const y = (R[3] * a + R[4] * b + R[5] * d + t[1]) / z;
  const r2 = x * x + y * y;
  const s = c.f * (1 + r2 * (c.k1 + r2 * c.k2));
  out[0] = s * x + c.cx;
  out[1] = s * y + c.cy;
  return z;
}

export function cameraCenter(p: Pose): Float64Array {
  const { R, t } = p;
  return Float64Array.of(
    -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
    -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
    -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]),
  );
}

export const scaleCamera = (c: Camera, width: number, height: number): Camera => {
  const s = width / c.width;
  return { ...c, width, height, f: c.f * s, cx: c.cx * s, cy: c.cy * (height / c.height) };
};
