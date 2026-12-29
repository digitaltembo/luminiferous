import { PerspectiveCamera, type InstancedBufferGeometry, type Sprite } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import { splitIntoBlocks } from '../src/layers/blocks.ts';
import { PointCloudLayer } from '../src/layers/point-cloud.ts';
import { rng } from '../src/random.ts';

const random = rng(3), count = 100000;
const positions = Float32Array.from({ length: count * 3 }, (_, i) => (i % 3 === 2 ? 0 : random() * 2 - 1)); // a 2 × 2 square facing +Z

describe('point cloud', () => {
  it('splits into compact blocks that hold every point once', () => {
    const { order, blocks } = splitIntoBlocks(positions, count, 8000);
    expect([...order].sort((a, b) => a - b).every((index, i) => index === i)).toBe(true);
    expect(blocks.reduce((sum, { start, end }) => sum + end - start, 0)).toBe(count);
    for (const { start, end } of blocks) {
      expect(end - start).toBeLessThanOrEqual(8000);
      const x = [...order.subarray(start, end)].map((index) => positions[index * 3]);
      expect(Math.max(...x) - Math.min(...x)).toBeLessThan(0.8);
      // Any first part samples the whole block evenly.
      const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
      expect(Math.abs(mean(x.slice(0, 1000)) - mean(x))).toBeLessThan(0.04);
    }
  });
  it('draws less from afar, off screen and while moving', () => {
    const layer = new PointCloudLayer({ count, positions }), camera = new PerspectiveCamera(50, 1, 0.01, 1000);
    const drawn = (x: number, z: number, maxPoints = Infinity, pixelRatio = 2) => {
      camera.position.set(x, 0, z);
      camera.updateMatrixWorld();
      layer.beforeRender(camera, { pixelHeight: 1000, pixelRatio, maxPoints });
      return layer.drawnCount;
    };
    expect(drawn(0, 2.5)).toBe(count);
    expect(drawn(0, 2.5, 30000)).toBeLessThan(30100);
    expect(drawn(0, 50)).toBeLessThan(count * 0.1);
    expect(drawn(0, 50)).toBeGreaterThan(400); // it still covers about 21 × 21 pixels
    expect(drawn(0, 50, Infinity, 1)).toBeGreaterThan(3 * drawn(0, 50)); // smaller points need more to cover the same
    expect(drawn(0.9, 0.2)).toBeLessThanOrEqual(count * 0.5);
    expect(drawn(100, 2)).toBe(0);
  });
  it('hides the right points as noise after reordering', () => {
    const colors = Uint8Array.from({ length: count * 3 }, (_, i) => Math.floor(i / 3) % 2), layer = new PointCloudLayer({ count, positions, colors });
    layer.setNoise(Uint8Array.from({ length: count }, (_, i) => i % 2));
    for (const sprite of layer.object.children as Sprite[]) {
      const tint = (sprite.geometry as InstancedBufferGeometry).getAttribute('tint').array;
      for (let i = 0; i < tint.length; i += 4) if (tint[i + 3] !== (tint[i] ? 0 : 255)) throw new Error('wrong point hidden');
    }
  });
  it('accepts an empty cloud', () => expect(new PointCloudLayer({ count: 0, positions: new Float32Array(0) }).drawnCount).toBe(0));
});
