import {
  between, destination, TERRAIN_FORMAT, type Lens, type LonLat, type Orientation, type TerrainHike, type TerrainManifest, type TerrainPhoto, type TerrainPlace, type TerrainWater,
} from '@luminiferous/view/terrain';
import { buildingQuery, parseBuildings } from './buildings.ts';
import { alignToRidges, prepare, refine, workSize, type Alignment, type Subject } from './align.ts';
import { download } from './download.ts';
import { Elevation, type FetchBytes } from './elevation.ts';
import { findRidges, loadSurroundings, type RidgeOptions } from './horizon.ts';
import type { ImageCodec } from './images.ts';
import { choosePlaces, findRoute, flatten, overpassQuery, parseOverpass, parseStreets, parseWater, splitTrips, streetQuery, subdivide, waterQuery, type MapData } from './map.ts';
import { readMetadata, type PhotoMetadata } from './metadata.ts';
import { centerOf, collectTiles, thin, type Anchor, type DetailArea } from './tiles.ts';

export interface PhotoFile {
  name: string;
  bytes: Uint8Array;
  /** Name of the hike it belongs to. Without one, photos are grouped by the day they were taken. */
  hike?: string;
}

export type TerrainStage = 'photos' | 'map' | 'aligning' | 'tiles' | 'pictures';

export interface TerrainOptions {
  title?: string;
  /** How far the exported terrain extends from the photos, in metres. Default 30 km. Photos are matched against more distant mountains either way. */
  radius?: number;
  /** Finest tiles around photos, 16 by default. In the Alps that is a height every 3.3 m, and 0.8 m per pixel of aerial picture. Each step is a factor of two. */
  maxZoom?: number;
  /** Circles with their own level of detail, finer or coarser. Where they overlap, the finest counts. */
  areas?: DetailArea[];
  /** Longer side of the exported photos and panoramas, in pixels. Default 3072 and 6144. */
  photoSize?: number;
  panoramaSize?: number;
  /** Zoom of the coarsest tiles, by default from the radius. To merge the result into another export, use that of its `manifest.tiles[0]`. */
  coarsestZoom?: number;
  /** Tile sources, with {z}, {x} and {y}. Heights must be Terrarium-encoded. */
  heights?: { url: string; maxZoom: number };
  /** Aerial pictures to drape over the terrain: false (default) for a shaded map, which is several times smaller, or true for Mapterhorn's. */
  pictures?: boolean | { url: string; type: string };
  /** Show streets, and let routes follow them. For trips through towns. Default false. */
  streets?: boolean;
  /** Show the buildings within 400 m of the way. Default false. */
  buildings?: boolean;
  /** Credits for the tile sources. */
  attribution?: { text: string; url: string }[];
  /** Overpass endpoint for trails and place names, or null to do without. */
  overpass?: string | null;
  /** Replaces `fetch`, for example to cache. Null means the file does not exist. */
  fetchBytes?: FetchBytes;
  onProgress?(progress: { stage: TerrainStage; done: number; total: number }): void;
  /** Something that did not work but does not stop the export. */
  onWarning?(message: string): void;
  signal?: AbortSignal;
}

export interface TerrainExport {
  manifest: TerrainManifest;
  /** Path → contents, ready to be written to a directory or zipped with `toZip`. */
  files: Map<string, Uint8Array>;
}

const MAPTERHORN = { text: '© Mapterhorn', url: 'https://mapterhorn.com/attribution' };
export const AERIAL_PICTURES = { url: 'https://tiles.mapterhorn.com/imagery/{z}/{x}/{y}.webp', type: 'webp' };
const OPENSTREETMAP = { text: '© OpenStreetMap contributors', url: 'https://www.openstreetmap.org/copyright' };
/** Shapes beyond which a picture must be a panorama, and the usual height of those in degrees. */
const WIDEST = 2.5, TALLEST = 0.4, PANORAMA_HEIGHT = 67;
const EYE = 1.7;
/** Photos focused nearer than this, in metres, show no landscape to match; up to the other, only if none is found in them. */
const CLOSE_UP = 1.5, PERHAPS_CLOSE_UP = 100;
/** How far apart to try places along the route for a photo whose position does not fit, and how many. */
const SEARCH_SPACING = 80, MOST_SEARCHED = 25;
/** Moving a photo farther than this, in metres, takes an altitude that fits about as well as altitudes do. */
const FAR = 300, ALTITUDE_ERROR = 50;

interface Hike { title: string; date?: string }

interface Shot {
  file: PhotoFile;
  hike: Hike;
  metadata: PhotoMetadata;
  lens: Lens;
  position: LonLat | null;
  trusted: boolean;
  alignment?: Alignment;
  sure: boolean;
  moved: boolean;
  closeUp: boolean;
  /** Neither the file nor the photos around it tell where it was taken. */
  lost?: boolean;
}

/** Makes a terrain directory from geotagged photos. `codec` is `canvasCodec` in browsers and `sharpCodec` in Node. */
export async function buildTerrain(photos: PhotoFile[], codec: ImageCodec, options: TerrainOptions = {}): Promise<TerrainExport> {
  const { signal, radius = 30000, maxZoom = 16, areas = [], heights = { url: 'https://tiles.mapterhorn.com/{z}/{x}/{y}.webp', maxZoom: 17 }} = options;
  const pictures = options.pictures === true ? AERIAL_PICTURES : options.pictures || null, imageType = pictures?.type ?? 'webp';
  const warn = options.onWarning ?? (() => {});
  const report = async (stage: TerrainStage, done: number, total: number) => {
    options.onProgress?.({ stage, done, total });
    signal?.throwIfAborted();
    await new Promise((resolve) => setTimeout(resolve)); // let messages and aborts through
  };
  const fetchBytes = limitConcurrency(options.fetchBytes ?? ((url) => download(url, signal)), 10);
  const elevation = new Elevation(heights.url, heights.maxZoom, fetchBytes, codec);

  let shots: Shot[] = [];
  for (const [index, file] of photos.entries()) {
    await report('photos', index, photos.length);
    const metadata = readMetadata(file.bytes), size = await codec.decode(file.bytes, 256).catch(() => null);
    if (!size) { warn(`${file.name}: cannot be decoded.`); continue; }
    if (!metadata.panorama && size.width / size.height < TALLEST) { warn(`${file.name}: left out. It looks like a vertical panorama, and does not say which angles it covers.`); continue; }
    shots.push({ file, hike: { title: '' }, metadata, lens: lensOf(metadata, size.width / size.height), position: metadata.position ?? null, trusted: Boolean(metadata.position), sure: false, moved: false, closeUp: (metadata.subjectDistance ?? Infinity) < CLOSE_UP && !metadata.panorama });
  }
  shots = sortIntoHikes(shots);
  if (!shots.some((shot) => shot.position)) throw new Error('None of these photos says where it was taken. Turn on location in the camera app, and use the original files: many apps remove it when sharing.');

  const altitudeOffset = await distrustOddPositions(shots, elevation);
  const reliable = [...new Set(shots.map(({ hike }) => hike))].map((hike) => shots.filter((shot) => shot.hike === hike && shot.trusted).map((shot) => shot.position!)).filter((places) => places.length);

  await report('map', 0, 1);
  let map: MapData = { trails: [], places: [] }, water: TerrainWater = { areas: [], rivers: [] };
  const { overpass = 'https://overpass-api.de/api/interpreter' } = options;
  let streets: ReturnType<typeof parseStreets> = { main: [], side: [] }, buildingData = {};
  if (overpass) {
    const groups = splitTrips(reliable);
    const ask = async (query: string, missing: string) => {
      try {
        const bytes = await fetchBytes(`${overpass}?data=${encodeURIComponent(query)}`);
        if (!bytes) throw new Error('no answer');
        return JSON.parse(new TextDecoder().decode(bytes));
      } catch (error) {
        signal?.throwIfAborted();
        warn(`No ${missing}: ${(error as Error).message}`);
        return {};
      }
    };
    map = parseOverpass(await ask(overpassQuery(groups, radius), 'trails or place names'));
    if (!pictures) water = parseWater(await ask(waterQuery(groups, radius), 'lakes or rivers'));
    if (options.streets) streets = parseStreets(await ask(streetQuery(groups, radius), 'streets'));
    if (options.buildings) buildingData = await ask(buildingQuery(reliable), 'buildings');
  }

  const ways = [...map.trails, ...streets.main, ...streets.side];

  // First every photo where it says it was taken, then the doubtful ones with what the others have shown.
  const total = shots.length;
  let aligned = 0;
  const lookFrom = async (place: LonLat, ridgeOptions?: RidgeOptions) => {
    await loadSurroundings(elevation, place);
    const ground = elevation.heightAt(place);
    return Number.isNaN(ground) ? null : findRidges(elevation, place, ground + EYE, ridgeOptions);
  };
  const subjects = new Map<Shot, Subject>();
  const align = async (shot: Shot, place: LonLat, guess?: { heading: number; within: number }, quick = false) => {
    let subject = subjects.get(shot);
    if (!subject) { subject = prepare(await codec.decode(shot.file.bytes, workSize(shot.lens)), shot.lens); subjects.set(shot, subject); }
    const ridges = await lookFrom(place, quick ? { azimuths: 1440, step: 1.008 } : undefined);
    return ridges && alignToRidges(subject, ridges, guess ?? { heading: shot.metadata.heading });
  };
  /** Moves a photo by some metres so that near ridges fit as well as far ones, and polishes its direction. */
  const settle = async (shot: Shot, farthest: number) => {
    const subject = subjects.get(shot)!, start = shot.position!, { lens } = shot;
    const within = lens.projection === 'perspective' ? (Math.atan(0.5 / lens.focal!) * 180) / Math.PI + 8 : Math.min(180, lens.width! / 2 + 5);
    const attempt = async (place: LonLat, from: Alignment, detail: RidgeOptions = { azimuths: 1200, step: 1.008 }) => {
      const ridges = await lookFrom(place, { ...detail, heading: from.heading, within });
      if (!ridges) return null;
      const alignment = { ...refine(subject, ridges, from, undefined, 1), runnerUp: from.runnerUp };
      // GPS is usually good to 10 m or so: moving farther must pay.
      return { place, alignment, worth: alignment.score - 0.03 * (between(start, place).distance / farthest) ** 2 };
    };
    let best = await attempt(start, shot.alignment!);
    if (!best) return;
    for (let step = farthest / 2; step > 2; step /= 2) for (let tries = 0, improved = true; improved && tries < 3; tries++) {
      improved = false;
      for (const bearing of [0, 90, 180, 270]) {
        const place = destination(best.place, bearing, step);
        if (between(start, place).distance > farthest) continue;
        const next = await attempt(place, best.alignment);
        if (next && next.worth > best.worth + 0.001) { best = next; improved = true; }
      }
      signal?.throwIfAborted();
      await new Promise((resolve) => setTimeout(resolve));
    }
    best = (await attempt(best.place, best.alignment, {})) ?? best;
    Object.assign(shot, { position: best.place, alignment: best.alignment });
  };
  for (const shot of shots) {
    await report('aligning', aligned, total);
    if (!shot.trusted || shot.closeUp) continue;
    const alignment = await align(shot, shot.position!);
    shot.sure = alignment !== null && isSure(alignment);
    if (!shot.sure) continue;
    shot.alignment = alignment!;
    await settle(shot, 30);
    aligned++;
  }
  const compassError = compassErrors(shots);
  for (const shot of shots.filter((candidate) => !candidate.sure)) {
    await report('aligning', aligned++, total);
    const error = compassError(shot), heading = shot.metadata.heading, guess = error !== undefined && heading !== undefined ? { heading: heading + error, within: 35 } : undefined;
    let best: { alignment: Alignment; place: LonLat } | null = null;
    const nearby = whereabouts(shot, shots.filter(({ hike }) => hike === shot.hike), ways);
    // Its own place has been tried already, unless there is something new to go by. Trying often enough finds a chance resemblance.
    const own = shot.position && (guess || !shot.trusted) ? [shot.position] : [];
    for (const place of shot.closeUp ? [] : [...own, ...nearby]) {
      signal?.throwIfAborted();
      if (shot.position && shot.metadata.altitude !== undefined && between(shot.position, place).distance > FAR) {
        // A chance resemblance somewhere else rarely comes with the right altitude.
        await elevation.loadAround(place, 1, Math.min(14, elevation.maxZoom));
        if (Math.abs(shot.metadata.altitude - elevation.heightAt(place) - altitudeOffset) > ALTITUDE_ERROR) continue;
      }
      const alignment = await align(shot, place, guess, true);
      if (alignment && isSure(alignment) && (!best || alignment.score > best.alignment.score)) best = { alignment, place };
      await new Promise((resolve) => setTimeout(resolve));
    }
    if (best) {
      shot.moved = !shot.position || between(shot.position, best.place).distance > 20;
      Object.assign(shot, { alignment: best.alignment, position: best.place, sure: true, trusted: true });
      await settle(shot, shot.moved ? 90 : 30);
    } else if (!shot.trusted) {
      const middle = nearby[nearby.length >> 1], other = shots.find(({ hike, trusted }) => trusted && hike === shot.hike) ?? shots.find(({ trusted }) => trusted) ?? shots.find(({ position }) => position)!;
      warn(`${shot.file.name}: ${shot.position ? 'its position does not fit' : 'does not say where it was taken'}. Placed ${middle ? 'between the photos before and after' : 'beside another photo'}; it can be moved by hand.`);
      Object.assign(shot, { position: middle ?? other.position, moved: true, lost: !middle });
    }
    if (!shot.sure && !shot.metadata.panorama && (shot.metadata.subjectDistance ?? Infinity) < PERHAPS_CLOSE_UP) shot.closeUp = true;
    subjects.delete(shot);
    if (!shot.sure && guess) shot.alignment = { heading: (guess.heading + 360) % 360, pitch: 0, roll: 0, score: 0, runnerUp: 0 };
  }
  await report('aligning', total, total);

  const stops = shots.map((shot) => shot.position!), hikes = [...new Set(shots.map(({ hike }) => hike))];
  const routes = hikes.map((hike) => findRoute(shots.filter((shot) => shot.hike === hike && !shot.lost).map((shot) => shot.position!), ways));
  const origin = centerOf(stops);
  const anchors: Anchor[] = [
    ...thin(stops, 25).map((place) => ({ ...place, zoom: maxZoom })),
    ...thin(routes.flatMap((route) => subdivide(route, 100)), 150).map((place) => ({ ...place, zoom: maxZoom - 1 })),
  ];
  const files = new Map<string, Uint8Array>();
  let lastReport = 0;
  const tiles = await collectTiles({ anchors, areas, around: thin(stops, radius / 20), radius, rootZoom: options.coarsestZoom, pictures: pictures?.url ?? null }, elevation, fetchBytes, imageType, files, (done, known) => {
    signal?.throwIfAborted();
    if (done === known || performance.now() - lastReport > 100) { lastReport = performance.now(); options.onProgress?.({ stage: 'tiles', done, total: known }); }
  });
  const heightAt = (place: LonLat) => elevation.heightAt(place) || 0;

  const chosen: TerrainPlace[] = [];
  for (const place of choosePlaces(map.places.filter((candidate) => stops.some((stop) => between(stop, candidate).distance < radius)), stops)) chosen.push({ ...place, height: Number(heightAt(place).toFixed(1)), rank: chosen.length });

  const exported: TerrainPhoto[] = [];
  for (const [index, shot] of shots.entries()) {
    await report('pictures', index, shots.length);
    const number = String(index + 1).padStart(3, '0'), image = `photos/${number}.jpg`, thumbnail = `photos/${number}-small.jpg`, panorama = shot.lens.projection === 'equirectangular';
    files.set(image, await codec.encodeJpeg(await codec.decode(shot.file.bytes, panorama ? options.panoramaSize ?? 6144 : options.photoSize ?? 3072), 0.82));
    files.set(thumbnail, await codec.encodeJpeg(await codec.decode(shot.file.bytes, panorama ? 1024 : 384), 0.75));
    const { alignment, metadata, position } = shot, ground = heightAt(position!);
    const orientation: Orientation = alignment ? { heading: alignment.heading, pitch: alignment.pitch, roll: alignment.roll } : { heading: metadata.heading ?? 0, pitch: 0, roll: 0 };
    exported.push({
      name: shot.file.name, hike: hikes.indexOf(shot.hike), image, thumbnail, lon: position!.lon, lat: position!.lat, height: ground + EYE, orientation,
      lens: alignment?.focal ? { ...shot.lens, focal: alignment.focal } : shot.lens,
      ...(metadata.localTime && { time: metadata.localTime }),
      directionFrom: shot.sure ? 'terrain' : metadata.heading === undefined ? 'none' : 'compass',
      ...(shot.closeUp && { closeUp: true as const }),
      ...(shot.moved && { moved: true }),
    });
  }
  await report('pictures', shots.length, shots.length);

  const buildings = parseBuildings(buildingData, heightAt);
  if (buildings.length) files.set(BUILDINGS_PATH, new TextEncoder().encode(JSON.stringify(buildings)));
  const lines = (all: LonLat[][]) => all.map((line) => flatten(subdivide(line, 30), heightAt));
  const described: TerrainHike[] = hikes.map((hike, index) => ({ ...hike, route: flatten(subdivide(routes[index], 15), heightAt) }));
  const manifest: TerrainManifest = {
    format: TERRAIN_FORMAT, version: 1, title: options.title ?? titleOf(described, options.streets), origin, imageType, tiles, hikes: described, photos: exported,
    trails: lines(map.trails), ...(streets.main.length + streets.side.length && { streets: { main: lines(streets.main), side: lines(streets.side) } }), ...(buildings.length && { buildings: BUILDINGS_PATH }), water, places: chosen,
    attribution: [...(options.attribution ?? [MAPTERHORN]), ...(ways.length || buildings.length || map.places.length || water.areas.length || water.rivers.length ? [OPENSTREETMAP] : [])],
  };
  files.set('terrain.json', new TextEncoder().encode(JSON.stringify(manifest)));
  return { manifest, files };
}

export const BUILDINGS_PATH = 'buildings.json';

const isSure = ({ score, runnerUp }: Alignment) => score > 0.18 && score - runnerUp > 0.06;

function lensOf(metadata: PhotoMetadata, aspect: number): Lens {
  if (metadata.panorama) return { projection: 'equirectangular', aspect, ...metadata.panorama };
  // No single exposure is this wide. Phone panoramas held upright all cover much the same height.
  if (aspect > WIDEST) return { projection: 'equirectangular', aspect, width: Math.min(360, aspect * PANORAMA_HEIGHT), height: PANORAMA_HEIGHT, top: PANORAMA_HEIGHT / 2 };
  // The 35 mm equivalent is defined through the frame's diagonal. Without one, guess a phone's main camera.
  return { projection: 'perspective', aspect, focal: ((metadata.focal35 ?? 26) / 43.27) * Math.hypot(1, 1 / aspect) };
}

/** Phones sometimes report a place kilometres away. Their altitude then rarely fits the ground there. Returns how much higher than the ground they usually claim to be. */
async function distrustOddPositions(shots: Shot[], elevation: Elevation): Promise<number> {
  const differences = new Map<Shot, number>();
  await Promise.all(shots.map(async (shot) => {
    if (!shot.position) return;
    await elevation.loadAround(shot.position, 1, Math.min(14, elevation.maxZoom));
    if (!(elevation.heightAt(shot.position) > -500)) await elevation.loadAround(shot.position, 1, Math.min(12, elevation.maxZoom));
    if (shot.metadata.altitude !== undefined) differences.set(shot, shot.metadata.altitude - elevation.heightAt(shot.position));
  }));
  // Altitudes are often relative to the ellipsoid, tens of metres off everywhere alike.
  const usual = median([...differences.values()]);
  for (const [shot, difference] of differences) if (differences.size > 2 && Math.abs(difference - usual) > 150) shot.trusted = false;
  return usual;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[sorted.length >> 1] ?? 0;
}

const signedTurn = (degrees: number) => ((((degrees + 180) % 360) + 360) % 360) - 180;

/** How far off the compass was in the photos whose direction is certain. It depends on how the phone was held. */
function compassErrors(shots: Shot[]): (shot: Shot) => number | undefined {
  const upright = (shot: Shot) => shot.lens.aspect < 1, known = shots.filter((shot) => shot.sure && shot.metadata.heading !== undefined);
  const errorsOf = (similar: Shot[]) => similar.map((shot) => signedTurn(shot.alignment!.heading - shot.metadata.heading!));
  return (shot) => {
    // It also changes from day to day, so the same hike tells most.
    const similar = known.filter((other) => upright(other) === upright(shot)), sameHike = errorsOf(similar.filter(({ hike }) => hike === shot.hike)), errors = sameHike.length < 2 ? errorsOf(similar) : sameHike;
    if (errors.length < 2) return undefined;
    const middle = errors[0] + median(errors.map((error) => signedTurn(error - errors[0])));
    return median(errors.map((error) => Math.abs(signedTurn(error - middle)))) < 15 ? middle : undefined;
  };
}

/** Where else a photo may have been taken: along the way between the photos before and after. */
function whereabouts(shot: Shot, shots: Shot[], trails: LonLat[][]): LonLat[] {
  const index = shots.indexOf(shot), before = shots.slice(0, index).reverse().find((other) => other.sure), after = shots.slice(index + 1).find((other) => other.sure);
  const way = findRoute([before, after].flatMap((other) => (other ? [other.position!] : [])), trails), length = way.reduce((sum, point, i) => sum + (i ? between(way[i - 1], point).distance : 0), 0);
  return thin(subdivide(way, SEARCH_SPACING / 4), Math.max(SEARCH_SPACING, length / MOST_SEARCHED));
}

/** Where there are streets, it may not have been a hike. */
export function titleOf(hikes: TerrainHike[], streets = false): string {
  if (hikes.length > 1) return `${hikes.length} ${streets ? 'trips' : 'hikes'}`;
  const [{ title, date }] = hikes;
  return title === date ? `${streets ? 'Trip' : 'Hike'} on ${date}` : title;
}

/** Puts photos of the same named group or day together, in the order taken. */
function sortIntoHikes(shots: Shot[]): Shot[] {
  const time = ({ metadata }: Shot) => metadata.time ?? Infinity, groups = new Map<string, Shot[]>();
  const byTime = (a: Shot, b: Shot) => (time(a) === time(b) ? a.file.name.localeCompare(b.file.name) : time(a) - time(b));
  for (const shot of [...shots].sort(byTime)) {
    const key = shot.file.hike ?? shot.metadata.localTime?.slice(0, 10) ?? '';
    groups.set(key, [...(groups.get(key) ?? []), shot]);
  }
  // Photos without a date can only be from the one day there is.
  const undated = groups.get('');
  if (undated && groups.size === 2) { groups.delete(''); const [[key, dated]] = groups; groups.set(key, [...dated, ...undated]); }
  return [...groups].flatMap(([title, members]) => {
    const date = members.find(({ metadata }) => metadata.localTime)?.metadata.localTime?.slice(0, 10), hike: Hike = { title: title || 'Hike', ...(date && { date }) };
    return members.map((shot) => ({ ...shot, hike }));
  });
}

export function limitConcurrency(fetchBytes: FetchBytes, most: number): FetchBytes {
  let running = 0;
  const waiting: (() => void)[] = [];
  return async (url) => {
    if (running >= most) await new Promise<void>((resolve) => waiting.push(resolve));
    running++;
    try { return await fetchBytes(url); } finally { running--; waiting.shift()?.(); }
  };
}
