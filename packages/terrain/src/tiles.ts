/** Chooses and fetches the tiles: small ones around the hike, ever larger ones further out. */
import { between, encodeHeights, fromTile, heightsPath, picturePath, tileMeters, TILE_QUADS, toTile, type LonLat, type TileEntry } from '@luminiferous/view/terrain';
import type { Elevation, FetchBytes } from './elevation.ts';

export interface Anchor extends LonLat {
  /** Finest zoom wanted here. */
  zoom: number;
}

/** A circle with its own level of detail. */
export interface DetailArea extends LonLat {
  /** In metres. */
  radius: number;
  /** Finest zoom inside, whether that is finer or coarser than it would otherwise be. */
  maxZoom: number;
}

export interface TilePlan {
  anchors: Anchor[];
  areas: DetailArea[];
  /** The terrain extends this far, in metres, from each of these places. */
  around: LonLat[];
  radius: number;
  /** Zoom of the coarsest tiles, if they must agree with other terrain. */
  rootZoom?: number;
  /** Address of the aerial pictures, or null for none. */
  pictures: string | null;
}

/**
 * The coarsest tiles are narrow enough that little is fetched beyond the radius, but no finer than aerial pictures usually go.
 * The latitude does not count, so that exports with the same radius can be merged.
 */
function rootZoomFor(radius: number): number {
  let zoom = 5;
  while (zoom < 12 && tileMeters(0, zoom) > 0.7 * radius) zoom++;
  return zoom;
}

/** Distance from a place to the nearest edge of a tile, in tile widths; 0 inside. */
function distanceInTiles(place: LonLat, zoom: number, x: number, y: number): number {
  const [px, py] = toTile(place, zoom);
  return Math.hypot(Math.max(x - px, 0, px - x - 1), Math.max(y - py, 0, py - y - 1));
}

/** Distance in metres from a place to the farthest corner of a tile. */
function farthestCorner(place: LonLat, zoom: number, x: number, y: number): number {
  return Math.max(...[[0, 0], [1, 0], [0, 1], [1, 1]].map(([dx, dy]) => between(place, fromTile(x + dx, y + dy, zoom)).distance));
}

/** Far ridges are what photos show most of, and coarse tiles are few, so those are more generous. */
export function wantsSplit({ anchors, areas }: Pick<TilePlan, 'anchors' | 'areas'>, zoom: number, x: number, y: number): boolean {
  if (areas.some((area) => zoom < area.maxZoom && distanceInTiles(area, zoom, x, y) * tileMeters(area.lat, zoom) < area.radius)) return true;
  if (areas.some((area) => zoom >= area.maxZoom && farthestCorner(area, zoom, x, y) <= area.radius)) return false;
  const reach = zoom < 13 ? 1.5 : 0.8;
  return anchors.some((anchor) => zoom < anchor.zoom && distanceInTiles(anchor, zoom, x, y) < reach);
}

export async function collectTiles(plan: TilePlan, elevation: Elevation, fetchBytes: FetchBytes, imageType: string, files: Map<string, Uint8Array>, onTile: (done: number, known: number) => void): Promise<TileEntry[]> {
  const entries: TileEntry[] = [];
  // An area also holds back the photos and routes inside it, or tiles across its border would be fine on both sides.
  const anchors = plan.anchors.map((anchor) => {
    const limits = plan.areas.filter((area) => between(area, anchor).distance <= area.radius).map((area) => area.maxZoom);
    return limits.length ? { ...anchor, zoom: Math.min(anchor.zoom, Math.max(...limits)) } : anchor;
  });
  let done = 0, known = 0;
  const collect = async (zoom: number, x: number, y: number, inherited: number): Promise<void> => {
    known++;
    const url = plan.pictures?.replace('{z}', String(zoom)).replace('{x}', String(x)).replace('{y}', String(y));
    const [bytes, source] = await Promise.all([url ? fetchBytes(url) : null, loadHeights(elevation, zoom, x, y)]);
    const picture = bytes ? zoom : inherited;
    if (bytes) files.set(picturePath(zoom, x, y, imageType), bytes);
    const heights = sampleTile(elevation, zoom, x, y);
    let low = Infinity, high = -Infinity;
    for (const height of heights) { low = Math.min(low, height); high = Math.max(high, height); }
    const spacing = tileMeters(fromTile(x, y, zoom).lat, zoom) / TILE_QUADS;
    files.set(heightsPath(zoom, x, y), await encodeHeights(heights, Math.max(0.1, spacing / 80)));
    entries.push([zoom, x, y, Math.floor(low), Math.ceil(high), picture]);
    onTile(++done, known);
    // Where neither source has anything finer, neither do we.
    if (!wantsSplit({ anchors, areas: plan.areas }, zoom, x, y) || (!bytes && source < zoom - 1)) return;
    await Promise.all([0, 1, 2, 3].map((child) => collect(zoom + 1, 2 * x + (child & 1), 2 * y + (child >> 1), picture)));
  };
  const rootZoom = plan.rootZoom ?? rootZoomFor(plan.radius), roots = new Map<string, [number, number]>();
  for (const place of plan.around) {
    const [centerX, centerY] = toTile(place, rootZoom), reach = plan.radius / tileMeters(place.lat, rootZoom);
    for (let y = Math.floor(centerY - reach); y <= centerY + reach; y++) for (let x = Math.floor(centerX - reach); x <= centerX + reach; x++) {
      if (distanceInTiles(place, rootZoom, x, y) < reach) roots.set(`${x}/${y}`, [x, y]);
    }
  }
  await Promise.all([...roots.values()].map(([x, y]) => collect(rootZoom, x, y, -1)));
  return entries.sort((a, b) => a[0] - b[0] || a[2] - b[2] || a[1] - b[1]);
}

/** Source tiles have 512 samples a side, so one level up still has two for each of ours. Returns the zoom found. */
async function loadHeights(elevation: Elevation, zoom: number, x: number, y: number): Promise<number> {
  for (let level = Math.min(zoom - 1, elevation.maxZoom); level >= 0; level--) if (await elevation.load(level, x >> (zoom - level), y >> (zoom - level))) return level;
  return -1;
}

function sampleTile(elevation: Elevation, zoom: number, x: number, y: number): Float32Array {
  const side = TILE_QUADS + 1, heights = new Float32Array(side * side), source = Math.min(zoom - 1, elevation.maxZoom), scale = 2 ** (source - zoom);
  for (let row = 0; row < side; row++) for (let column = 0; column < side; column++) {
    // Stay inside this tile at its far edges: the neighbour may not be loaded.
    const height = elevation.heightAtTile((x + Math.min(column / TILE_QUADS, 1 - 1e-9)) * scale, (y + Math.min(row / TILE_QUADS, 1 - 1e-9)) * scale, source);
    heights[row * side + column] = height > -11000 ? height : 0;
  }
  return heights;
}

/** The middle of the box around some places. */
export function centerOf(places: LonLat[]): LonLat {
  const lons = places.map(({ lon }) => lon), lats = places.map(({ lat }) => lat);
  return { lon: (Math.min(...lons) + Math.max(...lons)) / 2, lat: (Math.min(...lats) + Math.max(...lats)) / 2 };
}

/** Drops places closer than `spacing` to one already kept. */
export function thin<Place extends LonLat>(places: Place[], spacing: number): Place[] {
  const kept: Place[] = [];
  for (const place of places) if (kept.every((other) => between(other, place).distance >= spacing)) kept.push(place);
  return kept;
}
