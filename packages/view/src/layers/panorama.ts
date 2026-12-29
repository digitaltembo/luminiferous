import { BackSide, type BufferGeometry, BoxGeometry, CylinderGeometry, DoubleSide, Group, MathUtils, Mesh, MeshBasicMaterial, PlaneGeometry, SphereGeometry, SRGBColorSpace, Texture } from 'three/webgpu';
import type { Layer, LookLimits } from '../types.ts';

const RADIUS = 50;

export type PanoramaShape =
  /** Angles in radians. `top` is measured down from the zenith. A full photosphere is 2π × π with top 0. */
  | { projection: 'equirectangular'; width: number; height: number; top: number }
  /** Horizontal angle covered; the height follows from the picture's aspect ratio. */
  | { projection: 'cylindrical'; width: number }
  | { projection: 'flat'; width: number };

export type PanoramaImage = ImageBitmap | HTMLImageElement | HTMLCanvasElement;

function toTexture(image: PanoramaImage): Texture {
  const texture = new Texture(image as HTMLImageElement);
  texture.colorSpace = SRGBColorSpace;
  // Bitmaps are decoded pre-flipped because browsers ignore flipY for them.
  texture.flipY = !(typeof ImageBitmap !== 'undefined' && image instanceof ImageBitmap);
  texture.generateMipmaps = true;
  texture.anisotropy = 8;
  texture.needsUpdate = true;
  return texture;
}

/** A picture seen from its centre: photospheres, partial and cylindrical panoramas, cube maps, single photos. */
export class PanoramaLayer implements Layer {
  readonly kind = 'panorama';
  readonly navigation = 'look' as const;
  readonly object = new Group();
  readonly lookLimits: LookLimits;
  private materials: MeshBasicMaterial[] = [];
  private geometry: BufferGeometry;

  private constructor(geometry: BufferGeometry, images: PanoramaImage[], limits: LookLimits) {
    this.geometry = geometry;
    this.lookLimits = limits;
    this.materials = images.map((image) => new MeshBasicMaterial({ map: toTexture(image), side: images.length === 6 ? BackSide : DoubleSide, depthWrite: false }));
    this.object.add(new Mesh(geometry, this.materials.length === 1 ? this.materials[0] : this.materials));
  }

  static fromImage(image: PanoramaImage, shape: PanoramaShape): PanoramaLayer {
    const aspect = image.width / image.height;
    let geometry: BufferGeometry, limits: LookLimits;
    if (shape.projection === 'equirectangular') {
      const { width, height, top } = shape;
      geometry = new SphereGeometry(RADIUS, 96, 64, 1.5 * Math.PI - width / 2, width, top, height); // centred on −Z
      geometry.scale(-1, 1, 1); // seen from inside, unmirrored
      limits = { yaw: width < 2 * Math.PI - 0.01 ? width / 2 : undefined, maxPitch: Math.PI / 2 - top, minPitch: Math.PI / 2 - top - height };
    } else if (shape.projection === 'cylindrical') {
      const { width } = shape, height = (RADIUS * width) / aspect;
      geometry = new CylinderGeometry(RADIUS, RADIUS, height, 128, 1, true, -width / 2, width);
      geometry.scale(-1, 1, 1);
      geometry.rotateY(Math.PI);
      const pitch = Math.atan(height / 2 / RADIUS);
      limits = { yaw: width < 2 * Math.PI - 0.01 ? width / 2 : undefined, minPitch: -pitch, maxPitch: pitch };
    } else {
      const halfWidth = Math.tan(shape.width / 2) * RADIUS;
      geometry = new PlaneGeometry(2 * halfWidth, (2 * halfWidth) / aspect);
      geometry.translate(0, 0, -RADIUS);
      const pitch = Math.atan(halfWidth / aspect / RADIUS);
      limits = { yaw: shape.width / 2, minPitch: -pitch, maxPitch: pitch };
    }
    // Do not let the view open wider than the picture is tall.
    const tall = (limits.maxPitch! - limits.minPitch!) * MathUtils.RAD2DEG;
    limits.maxFov = Math.min(95, tall);
    return new PanoramaLayer(geometry, [image], limits);
  }

  /** Faces in the usual order: +x, −x, +y, −y, +z, −z, as seen from inside. */
  static fromCube(faces: PanoramaImage[]): PanoramaLayer {
    if (faces.length !== 6) throw new Error('A cube map needs six faces.');
    const geometry = new BoxGeometry(2 * RADIUS, 2 * RADIUS, 2 * RADIUS);
    // Seen from inside, each face would be mirrored.
    const uvs = geometry.getAttribute('uv');
    for (let i = 0; i < uvs.count; i++) uvs.setX(i, 1 - uvs.getX(i));
    return new PanoramaLayer(geometry, faces, {});
  }

  dispose(): void {
    this.geometry.dispose();
    for (const material of this.materials) {
      const image = material.map?.image as { close?(): void } | undefined;
      material.map?.dispose();
      image?.close?.();
      material.dispose();
    }
  }
}
