import { Box3, BufferAttribute, Frustum, Group, InstancedBufferAttribute, InstancedBufferGeometry, Matrix4, PointsNodeMaterial, Sphere, Sprite, Vector3, type PerspectiveCamera } from 'three/webgpu';
import { attribute, cameraProjectionMatrix, Discard, Fn, max, mix, positionView, screenDPR, screenSize, select, step, uniform, uv, vec3, vec4 } from 'three/tsl';
import type { CloudData, FrameInfo, Layer } from '../types.ts';
import { splitIntoBlocks } from './blocks.ts';

/** Bounds that ignore the farthest few percent of points, which are usually stray. */
export function robustBounds(positions: Float32Array, count: number, trim = 0.03): Box3 {
  if (count === 0) return new Box3(new Vector3(-1, -1, -1), new Vector3(1, 1, 1));
  const samples = Math.min(count, 20000), stride = count / samples;
  const range = [0, 1, 2].map((axis) => {
    const values = Float32Array.from({ length: samples }, (_, i) => positions[Math.floor(i * stride) * 3 + axis]).sort();
    return [values[Math.floor(trim * (samples - 1))], values[Math.ceil((1 - trim) * (samples - 1))]];
  });
  return new Box3(new Vector3(range[0][0], range[1][0], range[2][0]), new Vector3(range[0][1], range[1][1], range[2][1]));
}

/** Smallest diameter of a point, in CSS pixels. */
const MIN_PIXELS = 1.5;
/** Random samples this far apart, in point diameters, leave under 1% of a surface uncovered. */
const COVERING_SPACING = 1 / 3;
/** Points per draw call. */
const BLOCK_POINTS = 32768;

interface DrawnBlock {
  sprite: Sprite;
  geometry: InstancedBufferGeometry;
  start: number;
  count: number;
  sphere: Sphere;
  /** Typical distance between neighbouring points, if they form a surface. */
  spacing: number;
}

/** Round, perspective-scaled points. Draws only as many as can be told apart on screen. */
export class PointCloudLayer implements Layer {
  readonly kind: string = 'point-cloud';
  readonly navigation = 'orbit' as const;
  readonly object = new Group();
  readonly bounds: Box3;
  readonly count: number;
  /** Diameter of a point in world units. */
  readonly pointSize = uniform(0.01);
  /** What the layer was made from. */
  readonly data: CloudData;
  private material = new PointsNodeMaterial();
  private blocks: DrawnBlock[];
  /** Original index of each drawn point. */
  private order: Uint32Array;
  private hiding = uniform(0);
  /** Enlarges points to make up for those left out while moving. */
  private enlarge = uniform(1);

  constructor(data: CloudData) {
    const { count, positions, colors } = data;
    this.data = data;
    this.count = count;
    this.bounds = robustBounds(positions, count);
    const extent = this.bounds.getSize(new Vector3()).length();
    // Close the gaps between samples of a surface, but keep sparse clouds crisp.
    this.pointSize.value = Math.min(0.004 * extent, (1.3 * extent) / Math.sqrt(Math.max(1, count)));

    const center = attribute<'vec3'>('center', 'vec3'), color = attribute<'vec4'>('tint', 'vec4'); // alpha is 0 for noise
    this.material.positionNode = center;
    // Points shrink with distance, but never below what the rasterizer reliably hits.
    const pixelsAtUnitDepth = cameraProjectionMatrix.mul(vec4(0, 1, 0, 0)).y.mul(screenSize.y).div(screenDPR).mul(0.5);
    const size = max(this.pointSize.mul(pixelsAtUnitDepth).div(positionView.z.negate()), MIN_PIXELS).mul(this.enlarge);
    this.material.sizeNode = select(color.w.lessThan(0.5).and(this.hiding.greaterThan(0.5)), 0, size);
    this.material.sizeAttenuation = false;
    this.material.colorNode = Fn(() => {
      Discard(uv().sub(0.5).length().greaterThan(0.5));
      // Stored colours are sRGB; lighting-free output still expects linear.
      const low = color.xyz.div(12.92), high = color.xyz.add(0.055).div(1.055).pow(vec3(2.4));
      return vec4(mix(low, high, step(0.04045, color.xyz)), 1);
    })();

    const { order, blocks } = splitIntoBlocks(positions, count, BLOCK_POINTS);
    const corners = new BufferAttribute(Float32Array.of(-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0), 3);
    const cornerUvs = new BufferAttribute(Float32Array.of(0, 0, 1, 0, 1, 1, 0, 1), 2), index = new BufferAttribute(Uint16Array.of(0, 1, 2, 0, 2, 3), 1);
    this.order = order;
    this.blocks = blocks.map(({ start, end }) => {
      const size = end - start, centers = new Float32Array(size * 3), tints = new Uint8Array(size * 4).fill(255), box = new Box3(), point = new Vector3();
      for (let i = 0; i < size; i++) {
        const from = order[start + i] * 3;
        for (let axis = 0; axis < 3; axis++) { centers[i * 3 + axis] = positions[from + axis]; if (colors) tints[i * 4 + axis] = colors[from + axis]; }
        box.expandByPoint(point.fromArray(centers, i * 3));
      }
      const geometry = new InstancedBufferGeometry();
      geometry.setIndex(index).setAttribute('position', corners).setAttribute('uv', cornerUvs);
      geometry.setAttribute('center', new InstancedBufferAttribute(centers, 3)).setAttribute('tint', new InstancedBufferAttribute(tints, 4, true)); // WebGPU needs 4-byte alignment, hence RGBA
      geometry.instanceCount = size;
      const sprite = new Sprite(this.material);
      sprite.geometry = geometry;
      sprite.frustumCulled = false; // see beforeRender
      sprite.raycast = () => {};
      this.object.add(sprite);
      const { x, y, z } = box.getSize(new Vector3());
      return { sprite, geometry, start, count: size, sphere: box.getBoundingSphere(new Sphere()), spacing: Math.sqrt((x * y + y * z + z * x) / size) };
    });
  }

  /** Decides how much of each block to draw: nothing off screen, no more than it takes to cover its pixels, and `maxPoints` in all. */
  beforeRender(camera: PerspectiveCamera, { pixelHeight, pixelRatio, maxPoints }: FrameInfo): void {
    this.object.updateWorldMatrix(true, false);
    const world = this.object.matrixWorld, scale = world.getMaxScaleOnAxis(), sphere = new Sphere();
    const frustum = new Frustum().setFromProjectionMatrix(new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse), camera.coordinateSystem, camera.reversedDepth);
    const pixelsAtUnitDepth = (camera.projectionMatrix.elements[5] * pixelHeight) / 2;
    let total = 0;
    for (const block of this.blocks) {
      sphere.copy(block.sphere).applyMatrix4(world);
      block.sprite.visible = frustum.intersectsSphere(sphere);
      const distance = Math.max(camera.near, sphere.center.distanceTo(camera.position) - sphere.radius);
      const spacing = (block.spacing * scale * pixelsAtUnitDepth) / distance / (COVERING_SPACING * MIN_PIXELS * pixelRatio);
      block.geometry.instanceCount = Math.ceil(block.count * Math.min(1, spacing * spacing));
      if (block.sprite.visible) total += block.geometry.instanceCount;
    }
    const share = Math.min(1, maxPoints / Math.max(1, total));
    this.enlarge.value = 1 / Math.sqrt(share);
    if (share < 1) for (const { geometry } of this.blocks) geometry.instanceCount = Math.ceil(geometry.instanceCount * share);
  }

  /** Points in the last frame, for diagnostics. */
  get drawnCount(): number { return this.blocks.reduce((sum, { sprite, geometry }) => sum + (sprite.visible ? geometry.instanceCount : 0), 0); }

  /** Mark points as noise (one byte per point, non-zero for noise), such as the result of `findNoise` in `@luminiferous/build`. */
  setNoise(mask: ArrayLike<number>): void {
    for (const { geometry, start, count } of this.blocks) {
      const tint = geometry.getAttribute('tint') as InstancedBufferAttribute;
      for (let i = 0; i < count; i++) tint.array[i * 4 + 3] = mask[this.order[start + i]] ? 0 : 255;
      tint.needsUpdate = true;
    }
  }

  /** Whether points marked by `setNoise` are hidden. Call `viewer.requestRender()` after changing it. */
  get hideNoise(): boolean { return this.hiding.value > 0; }
  set hideNoise(hide: boolean) { this.hiding.value = hide ? 1 : 0; }

  dispose(): void {
    this.material.dispose();
    for (const { geometry } of this.blocks) geometry.dispose();
  }
}
