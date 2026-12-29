/** How photos and panoramas map directions to pixels. */

export type Projection = 'perspective' | 'equirectangular';

/** Everything is relative to the picture's width or height, so it holds at any size. */
export interface Lens {
  projection: Projection;
  /** Width over height. */
  aspect: number;
  /** Perspective: focal length over picture width. */
  focal?: number;
  /** Equirectangular: angles covered, in degrees. */
  width?: number;
  height?: number;
  /** Equirectangular: angle above the horizon of the top edge, in degrees. */
  top?: number;
}

/** Degrees. Heading is clockwise from north, pitch is up, roll is clockwise as seen by the photographer. */
export interface Orientation { heading: number; pitch: number; roll: number }

const RAD = Math.PI / 180;

/** Rows are the camera's right, down and forward axes, in +X east, +Y up, +Z south. */
export function rotation({ heading, pitch, roll }: Orientation): Float64Array {
  const sh = Math.sin(heading * RAD), ch = Math.cos(heading * RAD), sp = Math.sin(pitch * RAD), cp = Math.cos(pitch * RAD), sr = Math.sin(roll * RAD), cr = Math.cos(roll * RAD);
  const right = [ch, 0, sh], down = [sh * sp, -cp, -ch * sp], forward = [sh * cp, sp, -ch * cp];
  return Float64Array.of(
    ...right.map((value, i) => cr * value + sr * down[i]),
    ...right.map((value, i) => -sr * value + cr * down[i]),
    ...forward,
  );
}

/** Where a camera-space direction lands, as fractions of the picture from its top left. Null when behind the camera. */
export function projectDirection(lens: Lens, x: number, y: number, z: number, out: number[] | Float32Array | Float64Array): boolean {
  if (lens.projection === 'perspective') {
    if (z <= 1e-6) return false;
    out[0] = 0.5 + (lens.focal! * x) / z;
    out[1] = 0.5 + (lens.focal! * lens.aspect * y) / z;
  } else {
    out[0] = 0.5 + Math.atan2(x, z) / RAD / lens.width!;
    out[1] = (lens.top! + Math.atan2(y, Math.hypot(x, z)) / RAD) / lens.height!;
  }
  return true;
}

/** The camera-space direction seen at a point of the picture (not normalised for perspective pictures). */
export function directionAt(lens: Lens, u: number, v: number): [number, number, number] {
  if (lens.projection === 'perspective') return [(u - 0.5) / lens.focal!, (v - 0.5) / (lens.focal! * lens.aspect), 1];
  const azimuth = (u - 0.5) * lens.width! * RAD, below = (v * lens.height! - lens.top!) * RAD;
  return [Math.sin(azimuth) * Math.cos(below), Math.sin(below), Math.cos(azimuth) * Math.cos(below)];
}
