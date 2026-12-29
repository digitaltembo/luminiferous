/** Adds aerial pictures to a finished map, or takes them away. */
import { picturePath, type TileEntry } from '@luminiferous/view/terrain';
import { AERIAL_PICTURES, limitConcurrency, type TerrainExport } from './build.ts';
import { cachingFetch } from './browser-cache.ts';
import type { FetchBytes } from './elevation.ts';

export interface PictureOptions {
  /** Address with {z}, {x} and {y}, and the type of the files. Mapterhorn's by default. */
  source?: { url: string; type: string };
  /** Replaces `fetch`, for example to cache. Null means the file does not exist. */
  fetchBytes?: FetchBytes;
  onProgress?(done: number, total: number): void;
  signal?: AbortSignal;
}

/** Fetches a picture for every tile that has none of its own. The terrain itself stays as detailed as it is. */
export async function addPictures({ manifest, files }: TerrainExport, { source = AERIAL_PICTURES, onProgress, signal, ...options }: PictureOptions = {}): Promise<TerrainExport> {
  const fetchBytes = limitConcurrency(options.fetchBytes ?? (await cachingFetch()), 10), result = new Map(files), zoomOf = new Map<string, number>();
  if (manifest.imageType !== source.type && manifest.tiles.some((tile) => tile[5] >= 0)) throw new Error(`This map already has ${manifest.imageType} pictures.`);
  let done = 0;
  const found = new Set<string>(), keyOf = (zoom: number, x: number, y: number) => `${zoom}/${x}/${y}`;
  await Promise.all(manifest.tiles.map(async ([zoom, x, y]) => {
    const path = picturePath(zoom, x, y, source.type);
    if (!result.has(path)) {
      const bytes = signal?.aborted ? null : await fetchBytes(source.url.replace('{z}', String(zoom)).replace('{x}', String(x)).replace('{y}', String(y)));
      if (bytes) result.set(path, bytes);
    }
    if (result.has(path)) found.add(keyOf(zoom, x, y));
    if (!signal?.aborted) onProgress?.(++done, manifest.tiles.length);
  }));
  signal?.throwIfAborted();
  // Coarse tiles come first, so the parents of each are known. Where there is no finer picture, theirs serves.
  const tiles = manifest.tiles.map(([zoom, x, y, low, high]): TileEntry => {
    const key = keyOf(zoom, x, y), picture = found.has(key) ? zoom : zoomOf.get(keyOf(zoom - 1, x >> 1, y >> 1)) ?? -1;
    zoomOf.set(key, picture);
    return [zoom, x, y, low, high, picture];
  });
  return finish({ manifest: { ...manifest, tiles, imageType: source.type }, files: result });
}

/** Back to the shaded map. */
export function removePictures({ manifest, files }: TerrainExport): TerrainExport {
  return finish({
    manifest: { ...manifest, tiles: manifest.tiles.map(([zoom, x, y, low, high]): TileEntry => [zoom, x, y, low, high, -1]) },
    files: new Map([...files].filter(([path]) => !path.startsWith('imagery/'))),
  });
}

function finish(terrain: TerrainExport): TerrainExport {
  terrain.files.set('terrain.json', new TextEncoder().encode(JSON.stringify(terrain.manifest)));
  return terrain;
}
