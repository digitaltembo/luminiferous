/** Joins exports, so that hikes can be added to a map without matching their photos again. */
import { heightsPath, picturePath, type TerrainBuilding, type TerrainManifest, type TerrainPhoto, type TileEntry } from '@luminiferous/view/terrain';
import { BUILDINGS_PATH, titleOf, type TerrainExport } from './build.ts';
import { centerOf } from './tiles.ts';

/** All the files of an open terrain, for example `readTerrain(layer.manifest, layer.read)` with a `TerrainLayer`. */
export async function readTerrain(manifest: TerrainManifest, read: (path: string) => Promise<Blob>): Promise<TerrainExport> {
  const paths = new Set<string>(manifest.photos.flatMap(({ image, thumbnail }) => [image, thumbnail]));
  if (manifest.buildings) paths.add(manifest.buildings);
  for (const [zoom, x, y, , , picture] of manifest.tiles) {
    paths.add(heightsPath(zoom, x, y));
    if (picture >= 0) paths.add(picturePath(picture, x >> (zoom - picture), y >> (zoom - picture), manifest.imageType));
  }
  const files = new Map<string, Uint8Array>(), waiting = [...paths];
  await Promise.all(Array.from({ length: 10 }, async () => {
    for (let path = waiting.pop(); path !== undefined; path = waiting.pop()) files.set(path, new Uint8Array(await (await read(path)).arrayBuffer()));
  }));
  files.set('terrain.json', new TextEncoder().encode(JSON.stringify(manifest)));
  return { manifest, files };
}

/** Puts several exports on one map. Photos that are in more than one are kept once. They must have the same coarsest zoom, as those made with the same radius do. */
export function mergeTerrains(parts: TerrainExport[], title?: string): TerrainExport {
  const manifests = parts.map(({ manifest }) => manifest), [first] = manifests;
  if (!first) throw new Error('Nothing to merge.');
  if (manifests.some(({ tiles }) => tiles[0][0] !== first.tiles[0][0])) throw new Error('These maps were made with different radii. Build one again with the radius of the other, or with its coarsestZoom.');
  const illustrated = manifests.filter(({ tiles }) => tiles.some((tile) => tile[5] >= 0)), imageType = (illustrated[0] ?? first).imageType;
  if (illustrated.some((manifest) => manifest.imageType !== imageType)) throw new Error('These maps have different types of aerial pictures.');

  const files = new Map<string, Uint8Array>(), tiles = new Map<string, TileEntry>();
  for (const { manifest, files: contents } of parts) {
    for (const [path, bytes] of contents) if (/^(heights|imagery)\//.test(path) && !files.has(path)) files.set(path, bytes);
    for (const tile of manifest.tiles) {
      const key = tile.slice(0, 3).join('/'), known = tiles.get(key);
      if (!known || tile[5] > known[5]) tiles.set(key, tile);
    }
  }

  const seen = new Set<string>(), hikes = parts.flatMap(({ manifest, files: contents }) => manifest.hikes.map((hike, index) => ({
    hike, contents, photos: manifest.photos.filter((photo) => {
      if (photo.hike !== index) return false;
      const key = `${photo.name} ${photo.time ?? ''}`, isNew = !seen.has(key);
      seen.add(key);
      return isNew;
    }),
  }))).filter(({ photos }) => photos.length).sort((a, b) => (a.hike.date ?? '9999').localeCompare(b.hike.date ?? '9999') || (a.photos[0].time ?? '').localeCompare(b.photos[0].time ?? ''));
  const photos: TerrainPhoto[] = [];
  for (const [index, { photos: members, contents }] of hikes.entries()) for (const photo of members) {
    const number = String(photos.length + 1).padStart(3, '0'), image = `photos/${number}.jpg`, thumbnail = `photos/${number}-small.jpg`;
    files.set(image, contents.get(photo.image)!);
    files.set(thumbnail, contents.get(photo.thumbnail)!);
    photos.push({ ...photo, hike: index, image, thumbnail });
  }

  const once = <Item>(items: Item[], keyOf: (item: Item) => string) => [...new Map(items.map((item) => [keyOf(item), item])).values()];
  const described = hikes.map(({ hike }) => hike), sameLine = (line: number[]) => [line.length, ...line.slice(0, 2), ...line.slice(-3, -1)].join();
  const buildings = once(parts.flatMap(({ manifest, files: contents }) => (manifest.buildings ? JSON.parse(new TextDecoder().decode(contents.get(manifest.buildings))) as TerrainBuilding[] : [])), ({ rings }) => rings[0].slice(0, 6).join());
  if (buildings.length) files.set(BUILDINGS_PATH, new TextEncoder().encode(JSON.stringify(buildings)));
  const streets = manifests.flatMap((manifest) => manifest.streets ?? []);
  const manifest: TerrainManifest = {
    ...first, title: title ?? titleOf(described, manifests.some((manifest) => manifest.streets)), origin: centerOf(photos), imageType, hikes: described, photos,
    tiles: [...tiles.values()].sort((a, b) => a[0] - b[0] || a[2] - b[2] || a[1] - b[1]),
    trails: once(manifests.flatMap(({ trails }) => trails), sameLine),
    streets: streets.length ? { main: once(streets.flatMap(({ main }) => main), sameLine), side: once(streets.flatMap(({ side }) => side), sameLine) } : undefined,
    buildings: buildings.length ? BUILDINGS_PATH : undefined,
    water: {
      areas: once(manifests.flatMap(({ water }) => water?.areas ?? []), ([ring]) => ring.join()),
      rivers: once(manifests.flatMap(({ water }) => water?.rivers ?? []), (line) => line.join()),
    },
    // The most important of each come first.
    places: once(manifests.flatMap(({ places }) => places).sort((a, b) => a.rank - b.rank), (place) => `${place.kind} ${place.name} ${place.lon.toFixed(4)} ${place.lat.toFixed(4)}`).map((place, rank) => ({ ...place, rank })),
    attribution: once(manifests.flatMap(({ attribution }) => attribution), ({ url }) => url),
  };
  files.set('terrain.json', new TextEncoder().encode(JSON.stringify(manifest)));
  return { manifest, files };
}
