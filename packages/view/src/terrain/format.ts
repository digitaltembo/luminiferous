/** The terrain directory: `terrain.json` and the files it names. See docs/terrain-format.md. */
import type { Lens, Orientation } from './camera.ts';
import type { LonLat } from './geo.ts';

export const TERRAIN_FORMAT = 'luminiferous-terrain';
/** Quads along each side of a tile. */
export const TILE_QUADS = 128;

/** zoom, x, y (Web Mercator tiles), lowest and highest point in metres, and the zoom of the picture to use: its own or an ancestor's, −1 for none. */
export type TileEntry = [zoom: number, x: number, y: number, low: number, high: number, picture: number];

export interface TerrainPhoto extends LonLat {
  name: string;
  image: string;
  thumbnail: string;
  /** Index into `hikes`. */
  hike: number;
  /** Height of the camera above sea level, in metres. */
  height: number;
  orientation: Orientation;
  lens: Lens;
  /** ISO 8601 in local time, if known. */
  time?: string;
  /** How the direction is known: from matching the picture to the terrain, from the compass, by hand, or not at all. */
  directionFrom: 'terrain' | 'compass' | 'manual' | 'none';
  /** Shows something right in front of the camera rather than the landscape, so it stands on the map as a card. */
  closeUp?: true;
  /** Words to show with it, written by hand. Plain text, perhaps of several lines. */
  caption?: string;
  /** The position in the file did not fit; this one was worked out from the picture or the photos around it. */
  moved?: boolean;
}

export interface TerrainPlace extends LonLat {
  name: string;
  kind: 'peak' | 'saddle' | 'settlement' | 'hut' | 'water' | 'viewpoint';
  height: number;
  /** Order of importance, 0 first. */
  rank: number;
}

/** Longitude, latitude, height, and so on. */
export type Line = number[];

/** Lakes and rivers, coloured on the shaded map. Lines are flat arrays of longitude and latitude. */
export interface TerrainWater {
  /** Each area is made of closed rings; those inside others are islands. */
  areas: number[][][];
  rivers: number[][];
}

export interface TerrainStreets { main: Line[]; side: Line[] }

/** The contents of the file that `buildings` names. */
export interface TerrainBuilding {
  /** Lowest ground at its walls, in metres above sea level. */
  ground: number;
  /** From there to the roof. */
  height: number;
  /** Flat arrays of longitude and latitude, without the first point again at the end: the outline, then any courtyards. */
  rings: number[][];
}

export interface TerrainHike {
  title: string;
  /** Local date of the first photo, such as 2026-07-08, if known. */
  date?: string;
  /** The likely way walked. */
  route: Line;
}

export interface TerrainManifest {
  format: typeof TERRAIN_FORMAT;
  version: 1;
  title: string;
  /** Centre of the photos, where the flat frame touches the Earth. */
  origin: LonLat;
  /** Extension of the pictures in `imagery/`. */
  imageType: string;
  /** A quadtree: every tile has all four children or none, and those without a parent are all of one zoom. */
  tiles: TileEntry[];
  hikes: TerrainHike[];
  /** In the order taken, one hike after the other. */
  photos: TerrainPhoto[];
  trails: Line[];
  water?: TerrainWater;
  streets?: TerrainStreets;
  /** Path of the file with the buildings, if there are any. */
  buildings?: string;
  places: TerrainPlace[];
  attribution: { text: string; url: string }[];
}

export const heightsPath = (zoom: number, x: number, y: number): string => `heights/${zoom}/${x}/${y}.bin`;
export const picturePath = (zoom: number, x: number, y: number, type: string): string => `imagery/${zoom}/${x}/${y}.${type}`;

async function pipe(bytes: Uint8Array, through: CompressionStream | DecompressionStream): Promise<Uint8Array<ArrayBuffer>> {
  return new Uint8Array(await new Response(new Blob([bytes as Uint8Array<ArrayBuffer>]).stream().pipeThrough(through as unknown as ReadableWritablePair<Uint8Array<ArrayBuffer>, Uint8Array<ArrayBuffer>>)).arrayBuffer());
}

export const deflate = (bytes: Uint8Array): Promise<Uint8Array<ArrayBuffer>> => pipe(bytes, new CompressionStream('deflate-raw'));
export const inflate = (bytes: Uint8Array): Promise<Uint8Array<ArrayBuffer>> => pipe(bytes, new DecompressionStream('deflate-raw'));

const SIDE = TILE_QUADS + 1;

/**
 * Heights at the corners of a tile's quads, row by row from the north-west. Stored as a deflated block: the unit in metres
 * (float32), then for each height the difference from what its west, north and north-west neighbours predict, in that unit,
 * zigzag-coded as uint16 with all low bytes before all high bytes.
 */
export async function encodeHeights(heights: Float32Array, unit: number): Promise<Uint8Array<ArrayBuffer>> {
  const count = SIDE * SIDE, bytes = new Uint8Array(4 + 2 * count), steps = Int32Array.from(heights, (height) => Math.round(height / unit));
  new DataView(bytes.buffer).setFloat32(0, unit, true);
  for (let i = 0; i < count; i++) {
    const difference = Math.max(-32768, Math.min(32767, steps[i] - predict(steps, i))), code = difference < 0 ? -2 * difference - 1 : 2 * difference;
    steps[i] = predict(steps, i) + difference;
    bytes[4 + i] = code & 255;
    bytes[4 + count + i] = code >> 8;
  }
  return deflate(bytes);
}

export async function decodeHeights(file: Uint8Array): Promise<Float32Array> {
  const bytes = await inflate(file), count = SIDE * SIDE, steps = new Int32Array(count);
  if (bytes.length !== 4 + 2 * count) throw new Error('Damaged height tile.');
  const unit = new DataView(bytes.buffer).getFloat32(0, true);
  // `predict` written out, because the viewer does this for every tile.
  const difference = (i: number) => { const code = bytes[4 + i] | (bytes[4 + count + i] << 8); return code & 1 ? -((code + 1) >> 1) : code >> 1; };
  const heights = new Float32Array(count);
  for (let column = 0; column < SIDE; column++) steps[column] = (column ? steps[column - 1] : 0) + difference(column);
  for (let at = SIDE; at < count; at += SIDE) {
    steps[at] = steps[at - SIDE] + difference(at);
    for (let i = at + 1; i < at + SIDE; i++) steps[i] = steps[i - 1] + steps[i - SIDE] - steps[i - SIDE - 1] + difference(i);
  }
  for (let i = 0; i < count; i++) heights[i] = steps[i] * unit;
  return heights;
}

function predict(steps: Int32Array, index: number): number {
  const column = index % SIDE, row = (index - column) / SIDE;
  if (!row) return column ? steps[index - 1] : 0;
  return column ? steps[index - 1] + steps[index - SIDE] - steps[index - SIDE - 1] : steps[index - SIDE];
}
