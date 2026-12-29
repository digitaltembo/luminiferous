import type { Box3, BufferGeometry } from 'three/webgpu';
import { GaussianSplat } from 'three/addons/objects/GaussianSplat.js';
import type { Layer } from '../types.ts';
import { robustBounds } from './point-cloud.ts';

/** 3D Gaussian splats, drawn by three's splat renderer (sorted on the GPU). */
export class SplatLayer implements Layer {
  readonly kind = 'splats';
  readonly navigation = 'orbit' as const;
  readonly object: GaussianSplat;
  readonly bounds: Box3;
  readonly count: number;

  /** @param upsideDown Most trainers keep the Y-down axes of COLMAP; pass false for files that are already Y-up. */
  constructor(geometry: BufferGeometry, upsideDown = true) {
    const position = geometry.getAttribute('position');
    this.count = position.count;
    this.bounds = robustBounds(position.array as Float32Array, position.count, 0.05);
    this.object = new GaussianSplat(geometry);
    if (upsideDown) {
      this.object.rotation.x = Math.PI;
      this.object.updateMatrixWorld();
      this.bounds.applyMatrix4(this.object.matrixWorld);
    }
  }

  dispose(): void {
    this.object.dispose();
  }
}
