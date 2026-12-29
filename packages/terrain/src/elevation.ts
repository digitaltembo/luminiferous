/** Ground heights from Terrarium-encoded tiles, loaded as needed. */
import { fromTile, tileMeters, toTile, type LonLat } from '@luminiferous/view/terrain';
import type { ImageCodec } from './images.ts';

export type FetchBytes = (url: string) => Promise<Uint8Array | null>;

export interface HeightTile { size: number; /** Metres, row by row. Samples sit at pixel centres. */ heights: Float32Array }

export class Elevation {
  readonly maxZoom: number;
  private template: string;
  private fetchBytes: FetchBytes;
  private codec: ImageCodec;
  /** Loaded tiles per zoom level, keyed by row · 2^zoom + column: this is looked up millions of times. */
  private tiles: Map<number, HeightTile>[] = Array.from({ length: 24 }, () => new Map());
  /** The tile looked up last at each level, usually wanted again. */
  private lastKeys = new Float64Array(24).fill(-1);
  private lastTiles: (HeightTile | undefined)[] = [];
  private loading = new Map<string, Promise<HeightTile | null>>();

  constructor(template: string, maxZoom: number, fetchBytes: FetchBytes, codec: ImageCodec) {
    this.template = template;
    this.maxZoom = maxZoom;
    this.fetchBytes = fetchBytes;
    this.codec = codec;
  }

  load(zoom: number, x: number, y: number): Promise<HeightTile | null> {
    const key = `${zoom}/${x}/${y}`;
    let pending = this.loading.get(key);
    if (!pending) {
      pending = (async () => {
        const bytes = await this.fetchBytes(this.template.replace('{z}', String(zoom)).replace('{x}', String(x)).replace('{y}', String(y)));
        if (!bytes) return null;
        const { width, height, data } = await this.codec.decode(bytes), heights = new Float32Array(width * height);
        for (let i = 0; i < heights.length; i++) heights[i] = data[i * 4] * 256 + data[i * 4 + 1] + data[i * 4 + 2] / 256 - 32768;
        return { size: width, heights };
      })().then((tile) => { if (tile) this.tiles[zoom].set(y * 2 ** zoom + x, tile); this.lastKeys.fill(-1); return tile; });
      this.loading.set(key, pending);
    }
    return pending;
  }

  /** Load every tile of a zoom level within `radius` metres of a place. */
  async loadAround(place: LonLat, radius: number, zoom: number): Promise<void> {
    const [x, y] = toTile(place, zoom), reach = radius / tileMeters(place.lat, zoom), jobs: Promise<unknown>[] = [];
    for (let row = Math.floor(y - reach); row <= Math.floor(y + reach); row++) for (let column = Math.floor(x - reach); column <= Math.floor(x + reach); column++) {
      const dx = Math.max(column - x, 0, x - column - 1), dy = Math.max(row - y, 0, y - row - 1);
      if (Math.hypot(dx, dy) <= reach) jobs.push(this.load(zoom, column, row));
    }
    await Promise.all(jobs);
  }

  /** Height from the finest loaded tile up to `zoom`, or NaN. */
  heightAt(place: LonLat, zoom = this.maxZoom): number {
    const [x, y] = toTile(place, zoom);
    return this.heightAtTile(x, y, zoom);
  }

  /** The same from fractional tile coordinates at `zoom`. */
  heightAtTile(x: number, y: number, zoom: number): number {
    for (let level = zoom; level >= 0; level--, x /= 2, y /= 2) {
      const column = Math.floor(x), row = Math.floor(y), key = row * (1 << level) + column;
      if (key !== this.lastKeys[level]) { this.lastKeys[level] = key; this.lastTiles[level] = this.tiles[level].get(key); }
      const tile = this.lastTiles[level];
      if (!tile) continue;
      const { size, heights } = tile, px = Math.min(size - 1, Math.max(0, (x - column) * size - 0.5)), py = Math.min(size - 1, Math.max(0, (y - row) * size - 0.5));
      const x0 = Math.min(size - 2, Math.floor(px)), y0 = Math.min(size - 2, Math.floor(py)), a = px - x0, b = py - y0, at = y0 * size + x0;
      return (1 - b) * ((1 - a) * heights[at] + a * heights[at + 1]) + b * ((1 - a) * heights[at + size] + a * heights[at + size + 1]);
    }
    return NaN;
  }

  tileCenter(zoom: number, x: number, y: number): LonLat { return fromTile(x + 0.5, y + 0.5, zoom); }
}
