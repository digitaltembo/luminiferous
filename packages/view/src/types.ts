import type { Box3, Object3D, PerspectiveCamera, Quaternion, Vector3 } from 'three/webgpu';
import type { Link } from './link.ts';
import type { Viewer } from './viewer.ts';

/** Camera placement. `fov` is vertical, in degrees. */
export interface View {
  position: Vector3;
  quaternion: Quaternion;
  fov: number;
}

/**
 * Something the viewer can show. Implement this, and optionally a {@link Format} that produces it, to add
 * a new kind of 3D photo representation.
 */
export interface Layer {
  readonly kind: string;
  readonly object: Object3D;
  /** `'orbit'` circles around the content from outside; `'look'` turns on the spot at the origin. */
  readonly navigation: 'orbit' | 'look';
  /** Region the camera should frame. Leave out stray outliers. */
  readonly bounds?: Box3;
  /** Where to start, instead of framing `bounds`. */
  readonly initialView?: View;
  /** For `'look'` layers: limits in radians and degrees, for pictures that do not cover the full sphere. */
  readonly lookLimits?: LookLimits;
  /** Called once the layer is in a viewer. */
  attach?(viewer: Viewer): void;
  /** Called every frame; return true to request a redraw. */
  update?(seconds: number): boolean | void;
  /**
   * Called before each redraw, to choose what to draw. While the camera moves, stay within
   * about `maxPoints` points or similar small shapes.
   */
  beforeRender?(camera: PerspectiveCamera, frame: FrameInfo): void;
  /** For layers with photos: how many there are, and the index of the one being viewed, or −1. */
  readonly photoCount?: number;
  readonly currentPhoto?: number;
  goTo?(index: number, options?: PhotoVisit): Promise<void>;
  /** What is hidden or dimmed, for links. Setting it shows everything not named. */
  shown?: Pick<Link, 'hidden' | 'opacity'>;
  /** For layers with their own coordinates: how links name places, and the decimals to give. */
  readonly places?: { write(position: Vector3): [number, number, number]; read(place: [number, number, number]): Vector3; decimals: readonly number[] };
  /** For landscapes: height of the ground, or NaN. The camera then pans level and stays above it. */
  heightAt?(x: number, z: number): number;
  dispose(): void;
}

/** A direction in radians, as Euler angles in YXZ order, and a vertical field of view in degrees. */
export interface Turn { yaw: number; pitch: number; fov: number }

export interface PhotoVisit {
  /** How long to fly. 0 jumps. */
  seconds?: number;
  /** Look this way on arrival instead of along the photo. Only where one can turn on the spot. */
  turn?: Omit<Turn, 'fov'> & { fov?: number };
}

export interface FrameInfo {
  /** Canvas height in device pixels. */
  pixelHeight: number;
  /** Device pixels per CSS pixel. */
  pixelRatio: number;
  /** `Infinity` at rest. */
  maxPoints: number;
}

export interface LookLimits {
  /** Half-width of the visible yaw range; omit for a full circle. */
  yaw?: number;
  minPitch?: number;
  maxPitch?: number;
  maxFov?: number;
}

export interface SourceFile {
  name: string;
  /** MIME type, or an empty string. */
  type: string;
  bytes: Uint8Array<ArrayBuffer>;
  /** Where it was loaded from, if from an address. */
  url?: string;
}

/** URLs, files, or raw bytes. Pass an array for formats made of several files (COLMAP models, cube maps). */
export type Source = string | URL | Blob | ArrayBuffer | Uint8Array | SourceFile;

export interface LoadOptions {
  /** Skip detection and use the format with this id. */
  format?: string;
  /** File name hint for sources that have none. */
  name?: string;
  /** Panoramas: how the picture is projected. Detected from metadata and aspect ratio by default. */
  projection?: 'equirectangular' | 'cylindrical' | 'flat';
  /** Panoramas: horizontal angle covered, in degrees. */
  horizontalFov?: number;
  signal?: AbortSignal;
}

export interface Format {
  readonly id: string;
  /** Decide from names, types and leading bytes whether these files are in this format. */
  matches(files: SourceFile[]): boolean;
  load(files: SourceFile[], options: LoadOptions): Promise<Layer>;
}

export interface CloudData {
  name?: string;
  count: number;
  /** xyz per point. */
  positions: Float32Array;
  /** rgb per point, 0–255 sRGB. */
  colors?: Uint8Array;
  /** Unit normal per point. */
  normals?: Float32Array;
}

export interface CameraData {
  width: number;
  height: number;
  f: number;
  /** Vertical focal length when it differs from `f`. */
  fy?: number;
  cx: number;
  cy: number;
  k1?: number;
  k2?: number;
}

export interface PhotoData {
  name: string;
  /** Index into `cameras`. */
  camera: number;
  /** World-to-camera rotation (row-major) and translation; cameras look down +Z with +Y down. */
  R: ArrayLike<number>;
  t: ArrayLike<number>;
  neighbors?: number[];
  image?: Blob;
}

export interface PhotoSceneData {
  clouds: CloudData[];
  cameras: CameraData[];
  photos: PhotoData[];
}
