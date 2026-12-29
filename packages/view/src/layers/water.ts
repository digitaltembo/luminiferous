/** Finds which points of a tile are under water, from the outlines in the manifest. */
import type { TerrainWater } from '../terrain/format.ts';
import { TILE_QUADS } from '../terrain/format.ts';
import { tileMeters, toTile } from '../terrain/geo.ts';

const SIDE = TILE_QUADS + 1, RIVER_METERS = 14;

/** Lines in fractions of the whole Web Mercator map, with the box around them. */
interface Shape { lines: Float64Array[]; west: number; north: number; east: number; south: number }

function shapeOf(lines: number[][]): Shape {
  const shape: Shape = { lines: [], west: 1, north: 1, east: 0, south: 0 };
  for (const line of lines) {
    const points = new Float64Array(line.length);
    for (let i = 0; i + 1 < line.length; i += 2) {
      const [x, y] = toTile({ lon: line[i], lat: line[i + 1] }, 0);
      points[i] = x;
      points[i + 1] = y;
      shape.west = Math.min(shape.west, x); shape.east = Math.max(shape.east, x);
      shape.north = Math.min(shape.north, y); shape.south = Math.max(shape.south, y);
    }
    shape.lines.push(points);
  }
  return shape;
}

export class WaterMask {
  private areas: Shape[];
  private rivers: Shape[];
  private context: CanvasRenderingContext2D | null = null;

  constructor(water: TerrainWater | undefined) {
    this.areas = (water?.areas ?? []).map(shapeOf);
    this.rivers = (water?.rivers ?? []).map((line) => shapeOf([line]));
  }

  /** How much of the surroundings of each of a tile's vertices is water, from 0 to 1, row by row. Null if there is none. */
  cover(zoom: number, tileX: number, tileY: number, latitude: number): Float32Array | null {
    const scale = 2 ** zoom, margin = 2 / TILE_QUADS;
    const touches = ({ west, north, east, south }: Shape) => east * scale > tileX - margin && west * scale < tileX + 1 + margin && south * scale > tileY - margin && north * scale < tileY + 1 + margin;
    const areas = this.areas.filter(touches), rivers = this.rivers.filter(touches);
    if (!areas.length && !rivers.length) return null;
    this.context ??= Object.assign(document.createElement('canvas'), { width: SIDE, height: SIDE }).getContext('2d', { willReadFrequently: true })!;
    const { context } = this;
    context.clearRect(0, 0, SIDE, SIDE);
    // Pixel centres are the vertices.
    const trace = (points: Float64Array) => { for (let i = 0; i < points.length; i += 2) context.lineTo((points[i] * scale - tileX) * TILE_QUADS + 0.5, (points[i + 1] * scale - tileY) * TILE_QUADS + 0.5); };
    for (const { lines } of areas) {
      context.beginPath();
      for (const line of lines) { context.moveTo((line[0] * scale - tileX) * TILE_QUADS + 0.5, (line[1] * scale - tileY) * TILE_QUADS + 0.5); trace(line); context.closePath(); }
      context.fill('evenodd');
    }
    context.lineWidth = Math.max(1.3, RIVER_METERS / (tileMeters(latitude, zoom) / TILE_QUADS));
    context.lineJoin = 'round';
    for (const { lines: [line] } of rivers) { context.beginPath(); trace(line); context.stroke(); }
    const { data } = context.getImageData(0, 0, SIDE, SIDE);
    return Float32Array.from({ length: SIDE * SIDE }, (_, i) => data[i * 4 + 3] / 255);
  }
}
