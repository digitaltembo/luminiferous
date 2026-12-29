import { project, unproject } from '../src/camera.ts';
import { normalize3, rng } from '../src/math.ts';
import type { Camera, DecodedPhoto, Pose } from '../src/types.ts';

/** Smooth random texture with detail at several scales. */
function makeTexture(seed: number, size = 512): Float32Array {
  const random = rng(seed), texture = new Float32Array(size * size);
  for (const cells of [8, 24, 64, 170]) {
    const grid = Float32Array.from({ length: (cells + 1) ** 2 }, () => random());
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const u = (x / size) * cells, v = (y / size) * cells, col = Math.floor(u), row = Math.floor(v), a = u - col, b = v - row;
      const at = (dx: number, dy: number) => grid[(row + dy) * (cells + 1) + col + dx];
      texture[y * size + x] += 0.25 * ((1 - b) * ((1 - a) * at(0, 0) + a * at(1, 0)) + b * ((1 - a) * at(0, 1) + a * at(1, 1)));
    }
  }
  return texture;
}

/** Photos of the inside corner of a room: three textured walls meeting at the origin, ray-cast exactly. */
export function renderRoom(count: number, camera: Camera) {
  const textures = [1, 2, 3].map((seed) => makeTexture(seed));
  const poses: Pose[] = Array.from({ length: count }, (_, i) => {
    const angle = 0.35 + (0.9 * i) / Math.max(1, count - 1);
    const center = [3.4 * Math.cos(angle), 1.5 + 0.35 * Math.sin(3 * i), 3.4 * Math.sin(angle)], target = [0.4, 0.8, 0.4];
    const forward = normalize3([target[0] - center[0], target[1] - center[1], target[2] - center[2]]);
    const right = normalize3([-forward[2], 0, forward[0]]);
    const down = [forward[1] * right[2] - forward[2] * right[1], forward[2] * right[0] - forward[0] * right[2], forward[0] * right[1] - forward[1] * right[0]];
    const R = Float64Array.of(...right, ...down, ...forward);
    return { R, t: Float64Array.from([0, 1, 2], (row) => -(R[row * 3] * center[0] + R[row * 3 + 1] * center[1] + R[row * 3 + 2] * center[2])) };
  });
  const photos: DecodedPhoto[] = poses.map(({ R, t }, index) => {
    const { width, height } = camera, rgba = new Uint8Array(width * height * 4), ray = [0, 0];
    const center = [0, 1, 2].map((axis) => -(R[axis] * t[0] + R[3 + axis] * t[1] + R[6 + axis] * t[2]));
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      unproject(camera, x + 0.5, y + 0.5, ray);
      const direction = [0, 1, 2].map((axis) => R[axis] * ray[0] + R[3 + axis] * ray[1] + R[6 + axis]);
      let nearest = Infinity, value = 0;
      for (let wall = 0; wall < 3; wall++) {
        const distance = -center[wall] / direction[wall];
        if (!(distance > 0 && distance < nearest)) continue;
        nearest = distance;
        const u = center[(wall + 1) % 3] + distance * direction[(wall + 1) % 3], v = center[(wall + 2) % 3] + distance * direction[(wall + 2) % 3];
        const col = Math.min(510, Math.max(0, (u / 5) * 511)), row = Math.min(510, Math.max(0, (v / 5) * 511));
        const x0 = Math.floor(col), y0 = Math.floor(row), a = col - x0, b = row - y0, texture = textures[wall];
        value = (1 - b) * ((1 - a) * texture[y0 * 512 + x0] + a * texture[y0 * 512 + x0 + 1]) + b * ((1 - a) * texture[(y0 + 1) * 512 + x0] + a * texture[(y0 + 1) * 512 + x0 + 1]);
      }
      rgba.fill(Math.min(255, Math.max(0, (value - 0.5) * 420 + 128)), (y * width + x) * 4, (y * width + x) * 4 + 3);
      rgba[(y * width + x) * 4 + 3] = 255;
    }
    return { name: `${index}.png`, width, height, rgba };
  });
  return { photos, poses };
}

export { project };
