/** Radial pinhole camera. Pixel centres are at +0.5; `cx, cy` default to the image centre. */
export interface Camera {
  width: number;
  height: number;
  f: number;
  cx: number;
  cy: number;
  k1: number;
  k2: number;
}

/** World-to-camera pose: x_cam = R·x_world + t. Cameras look down +Z with +Y down (as in COLMAP / OpenCV). */
export interface Pose {
  /** Row-major 3×3 rotation. */
  R: Float64Array;
  t: Float64Array;
}

export interface Features {
  count: number;
  /** x, y, scale, angle per feature, in pixels of the working image. */
  keypoints: Float32Array;
  /** 128 bytes per feature (RootSIFT). */
  descriptors: Uint8Array;
  /** RGB per feature. */
  colors: Uint8Array;
}

/** Geometrically verified feature matches between two photos. */
export interface PairMatches {
  a: number;
  b: number;
  /** Interleaved (index in a, index in b). */
  matches: Uint32Array;
  F: Float64Array;
}

export interface PointCloud {
  count: number;
  /** xyz per point. */
  positions: Float32Array;
  /** rgb per point. */
  colors: Uint8Array;
  normals?: Float32Array;
}

export interface RegisteredPhoto {
  /** Index in the input photo list. */
  index: number;
  name: string;
  /** Index into `Reconstruction.cameras`. */
  camera: number;
  pose: Pose;
  /** Indices into `Reconstruction.photos`, most shared points first. */
  neighbors: number[];
  /** Encoded picture for viewers, if available. */
  image?: { mime: string; bytes: Uint8Array };
}

/** One observation of a sparse point: photo (index into `photos`) and pixel position. */
export interface Tracks {
  /** Start of each point's observations; length = point count + 1. */
  offsets: Uint32Array;
  photos: Uint32Array;
  /** Index of the feature within its photo. */
  features: Uint32Array;
  /** xy pixel position per observation. */
  xy: Float32Array;
  /** Mean reprojection error per point, in pixels. */
  errors: Float32Array;
}

/** A connected set of photos with camera poses and geometry. World space is Y-up; scale is arbitrary. */
export interface Reconstruction {
  cameras: Camera[];
  photos: RegisteredPhoto[];
  sparse: PointCloud;
  tracks: Tracks;
  dense?: PointCloud;
  meanReprojectionError: number;
}

/** RGBA pixels, plus what is known about the camera. */
export interface DecodedPhoto {
  name: string;
  width: number;
  height: number;
  rgba: Uint8Array | Uint8ClampedArray;
  /** Focal length in pixels of this image, e.g. from EXIF. */
  focal?: number;
  /** Photos with the same key (and size) are assumed to share one physical camera and lens setting. */
  cameraKey?: string;
  image?: { mime: string; bytes: Uint8Array };
}
