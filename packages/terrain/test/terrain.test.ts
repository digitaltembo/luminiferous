import { describe, expect, it } from 'vitest';
import { between, decodeHeights, destination, directionAt, encodeHeights, fromTile, LocalFrame, projectDirection, rotation, TILE_QUADS, toTile, type Lens, type LonLat, type Orientation, type TerrainManifest } from '../../view/src/terrain/index.ts';
import { openZip } from '../../view/src/formats/terrain.ts';
import { alignToRidges, prepare, workSize } from '../src/align.ts';
import { buildingQuery, parseBuildings } from '../src/buildings.ts';
import { buildTerrain, type TerrainOptions } from '../src/build.ts';
import { Elevation } from '../src/elevation.ts';
import { findRidges, loadSurroundings } from '../src/horizon.ts';
import type { ImageCodec, Pixels } from '../src/images.ts';
import { choosePlaces, findRoute, overpassQuery, joinRings, parseOverpass, parseStreets, parseWater, routeThrough, splitTrips, waterQuery } from '../src/map.ts';
import { mergeTerrains, readTerrain } from '../src/merge.ts';
import { readMetadata } from '../src/metadata.ts';
import { addPictures, removePictures } from '../src/pictures.ts';
import { collectTiles, type TilePlan } from '../src/tiles.ts';
import { toZip } from '../src/zip.ts';

const HOME: LonLat = { lon: 8.07, lat: 46.78 };
const turn = (a: number, b: number) => Math.abs(((a - b + 540) % 360) - 180);

/** Irregular mountains, without a repeating skyline. */
function ground({ lon, lat }: LonLat): number {
  const x = (lon - HOME.lon) * 76000, y = (lat - HOME.lat) * 111200;
  let height = 1500;
  for (const [wave, size, angle] of [[21000, 600, 0.3], [9100, 400, 1.7], [5300, 260, 2.9], [2700, 130, 0.9], [1300, 45, 2.2]]) height += size * Math.sin((x * Math.cos(angle) + y * Math.sin(angle)) / wave * 6.28 + angle * 7) * Math.cos((y * Math.cos(angle) - x * Math.sin(angle)) / wave * 4.1 + angle);
  return height;
}

const pictures = new Map<string, Pixels>(), SOURCE_SIZE = 128;
/** Tiles are named by their address and computed when decoded; photos are named by their first bytes. */
const codec: ImageCodec = {
  async decode(bytes, maxSize = Infinity) {
    const name = new TextDecoder().decode(bytes), tile = /^tile (\d+)\/(\d+)\/(\d+)$/.exec(name);
    if (tile) {
      const [zoom, x, y] = tile.slice(1).map(Number), data = new Uint8Array(SOURCE_SIZE * SOURCE_SIZE * 4);
      for (let row = 0; row < SOURCE_SIZE; row++) for (let column = 0; column < SOURCE_SIZE; column++) {
        const value = Math.round((ground(fromTile(x + (column + 0.5) / SOURCE_SIZE, y + (row + 0.5) / SOURCE_SIZE, zoom)) + 32768) * 256);
        data.set([value >> 16, (value >> 8) & 255, value & 255, 255], (row * SOURCE_SIZE + column) * 4);
      }
      return { width: SOURCE_SIZE, height: SOURCE_SIZE, data };
    }
    const picture = pictures.get(photoKey(bytes))!, scale = Math.min(1, maxSize / Math.max(picture.width, picture.height)), width = Math.round(picture.width * scale), height = Math.round(picture.height * scale), data = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const from = (Math.floor(y / scale) * picture.width + Math.floor(x / scale)) * 4;
      data.set(picture.data.subarray(from, from + 4), (y * width + x) * 4);
    }
    return { width, height, data };
  },
  encodeJpeg: async ({ width, height }) => new TextEncoder().encode(`${width}x${height}`),
};
const photoKey = (bytes: Uint8Array) => { const { position, localTime } = readMetadata(bytes); return `${position?.lon.toFixed(4)} ${localTime}`; };
const tileAddress = (url: string) => /(\d+\/\d+\/\d+)/.exec(url)![1];
const fetchHeights = async (url: string) => new TextEncoder().encode(`tile ${tileAddress(url)}`);
const newElevation = () => new Elevation('heights/{z}/{x}/{y}', 14, fetchHeights, codec);

/** A hazy photograph of the mountains. */
function photograph(place: LonLat, orientation: Orientation, lens: Lens, width: number): Pixels {
  const height = Math.round(width / lens.aspect), data = new Uint8Array(width * height * 4), R = rotation(orientation), eye = ground(place) + 1.7;
  for (let x = 0; x < width; x++) for (let y = height - 1, distance = 3; y >= 0; y--) {
    const [cx, cy, cz] = directionAt(lens, (x + 0.5) / width, (y + 0.5) / height);
    const east = R[0] * cx + R[3] * cy + R[6] * cz, up = R[1] * cx + R[4] * cy + R[7] * cz, south = R[2] * cx + R[5] * cy + R[8] * cz, level = Math.hypot(east, south), bearing = (Math.atan2(east, -south) * 180) / Math.PI;
    // Up a column the visible ground only gets farther away, near enough.
    for (; distance < 60000; distance *= 1.01) if (ground(destination(place, bearing, distance)) - (distance * distance * 0.87) / 2 / 6371000 > eye + (up / level) * distance) break;
    const haze = 1 - Math.exp(-distance / 15000), noise = ((x * 7919 + y * 104729) % 23) - 11;
    data.set(distance >= 60000 ? [150, 190, 240, 255] : [60 + 80 * haze + noise, 85 + 90 * haze + noise, 45 + 160 * haze + noise, 255], (y * width + x) * 4);
  }
  return { width, height, data };
}

/** The smallest JPEG that carries this EXIF data. */
function jpeg(place: LonLat | null, { altitude, heading, time = '2026:07:08 12:00:00', focal35 = 25, subject }: { altitude?: number; heading?: number; time?: string; focal35?: number; subject?: number } = {}): Uint8Array {
  type Entry = [tag: number, type: number, values: number[] | string];
  const bytes: number[] = [0x4d, 0x4d, 0, 42, 0, 0, 0, 8];
  const u16 = (value: number) => [value >> 8, value & 255], u32 = (value: number) => [(value >>> 24) & 255, (value >>> 16) & 255, (value >>> 8) & 255, value & 255];
  const directory = (entries: Entry[]) => {
    const start = bytes.length, body = [...u16(entries.length)], extra: number[] = [], after = start + 2 + entries.length * 12 + 4;
    for (const [tag, type, values] of entries) {
      const data = typeof values === 'string' ? [...new TextEncoder().encode(`${values}\0`)] : values.flatMap((value) => (type === 3 ? u16(value) : type === 1 ? [value] : type === 5 ? [...u32(Math.round(value * 10000)), ...u32(10000)] : u32(value)));
      body.push(...u16(tag), ...u16(type), ...u32(typeof values === 'string' ? data.length : values.length));
      if (data.length <= 4) body.push(...data, ...Array(4 - data.length).fill(0)); else { body.push(...u32(after + extra.length)); extra.push(...data); }
    }
    bytes.push(...body, 0, 0, 0, 0, ...extra);
    return start;
  };
  const degrees = (value: number) => { const whole = Math.floor(Math.abs(value)), minutes = Math.floor((Math.abs(value) - whole) * 60); return [whole, minutes, ((Math.abs(value) - whole) * 60 - minutes) * 60]; };
  // The first directory has a fixed size, so the others can be placed after it.
  const exif = 8 + 2 + 2 * 12 + 4, main: Entry[] = [[0x8769, 4, [exif]], [0x8825, 4, [0]]], times = time.length + 1, zone = '+02:00';
  main[1][2] = [exif + 2 + (subject === undefined ? 3 : 4) * 12 + 4 + times + zone.length + 1 + (subject === undefined ? 0 : 8)];
  directory(main);
  directory([[0x9003, 2, time], [0x9011, 2, zone], ...(subject === undefined ? [] : [[0x9206, 5, [subject]] as Entry]), [0xa405, 3, [focal35]]]);
  directory(place ? [[1, 2, place.lat < 0 ? 'S' : 'N'], [2, 5, degrees(place.lat)], [3, 2, place.lon < 0 ? 'W' : 'E'], [4, 5, degrees(place.lon)], ...(altitude !== undefined ? [[6, 5, [altitude]] as Entry] : []), ...(heading !== undefined ? [[17, 5, [heading]] as Entry] : [])] : []);
  const segment = [...new TextEncoder().encode('Exif\0\0'), ...bytes];
  return Uint8Array.from([0xff, 0xd8, 0xff, 0xe1, ...u16(segment.length + 2), ...segment, 0xff, 0xda, 0, 2]);
}

const LENS: Lens = { projection: 'perspective', aspect: 4 / 3, focal: (25 / 43.27) * 1.25 };

describe('geography', () => {
  it('converts places to tiles, distances and the local frame and back', () => {
    const back = fromTile(...toTile(HOME, 14), 14);
    expect(between(HOME, back).distance).toBeLessThan(0.01);
    const far = destination(HOME, 73, 25000), measured = between(HOME, far);
    expect(measured.distance).toBeCloseTo(25000, 1);
    expect(measured.bearing).toBeCloseTo(73, 5);
    const frame = new LocalFrame(HOME), local = frame.toLocal(far, 1234), there = frame.toGeo(local);
    expect(between(far, there).distance).toBeLessThan(0.01);
    expect(there.height).toBeCloseTo(1234, 6);
    expect(local[0]).toBeGreaterThan(0); // east
    expect(local[2]).toBeLessThan(0); // north
    expect(local[1]).toBeCloseTo(1234 - 42.7, 0); // 25 km away, the Earth curves down by 43 m after refraction
  });

  it('knows which way is east, up and south far from the origin', () => {
    const frame = new LocalFrame(HOME), [east, up, south] = frame.axesAt(destination(HOME, 90, 50000));
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((axis, i) => frame.axesAt(HOME)[i].forEach((value, k) => expect(value).toBeCloseTo(axis[k], 4)));
    expect((Math.asin(up[0]) * 180) / Math.PI).toBeCloseTo((50000 / 6371008.8) * 0.87 * 57.29578, 2); // leaning outwards with the Earth's curve
    expect(east[0] * south[0] + east[1] * south[1] + east[2] * south[2]).toBeCloseTo(0, 3);
  });

  it('projects directions to pictures and back', () => {
    const panorama: Lens = { projection: 'equirectangular', aspect: 4, width: 200, height: 50, top: 30 }, out = [0, 0];
    for (const lens of [LENS, panorama]) for (const [u, v] of [[0.5, 0.5], [0.1, 0.9], [0.8, 0.2]]) {
      expect(projectDirection(lens, ...directionAt(lens, u, v), out)).toBe(true);
      expect(out[0]).toBeCloseTo(u, 9);
      expect(out[1]).toBeCloseTo(v, 9);
    }
    const R = rotation({ heading: 90, pitch: 0, roll: 0 });
    [0, 0, 1, 1, 0, 0].forEach((value, i) => expect(R[i < 3 ? i : i + 3]).toBeCloseTo(value, 9)); // facing east: right is south
  });
});

describe('files', () => {
  it('stores heights to within half a unit', async () => {
    const side = TILE_QUADS + 1, heights = Float32Array.from({ length: side * side }, (_, i) => ground(fromTile(8555 + (i % side) / TILE_QUADS, 5777 + Math.floor(i / side) / TILE_QUADS, 14)));
    const file = await encodeHeights(heights, 0.1), decoded = await decodeHeights(file);
    expect(Math.max(...decoded.map((height, i) => Math.abs(height - heights[i])))).toBeLessThan(0.051);
    expect(file.length).toBeLessThan(side * side);
  });

  it('writes zip archives that the viewer reads', async () => {
    const zip = new Uint8Array(await toZip(new Map([['terrain.json', new TextEncoder().encode('{}')], ['photos/Zürich.jpg', Uint8Array.of(1, 2, 3)]])).arrayBuffer()), files = openZip(zip);
    expect([...files.keys()]).toEqual(['terrain.json', 'photos/Zürich.jpg']);
    expect([...await files.get('photos/Zürich.jpg')!()]).toEqual([1, 2, 3]);
  });

  it('reads position, direction, time and lens from a photo', () => {
    const metadata = readMetadata(jpeg({ lon: -70.5, lat: -33.25 }, { altitude: 2110.5, heading: 271.5, focal35: 14 }));
    expect(metadata.position!.lon).toBeCloseTo(-70.5, 5);
    expect(metadata.position!.lat).toBeCloseTo(-33.25, 5);
    expect(metadata).toMatchObject({ altitude: 2110.5, heading: 271.5, focal35: 14, localTime: '2026-07-08T12:00:00+02:00', time: Date.UTC(2026, 6, 8, 10) });
    expect(readMetadata(jpeg(null)).position).toBeUndefined();
    expect(readMetadata(Uint8Array.of(1, 2, 3))).toEqual({ orientation: 1 });
  });
});

describe('map', () => {
  const at = (east: number, north: number) => destination(destination(HOME, 90, east), 0, north);

  it('follows trails between stops, and goes straight where there are none', () => {
    const detour = [at(0, 0), at(0, 300), at(400, 300), at(400, 0)], route = findRoute([at(5, 0), at(400, 5), at(5000, 0)], [detour, [at(0, 0), at(-500, 0)]]);
    expect(route.length).toBe(7);
    expect(Math.max(...route.map((point) => between(HOME, { lon: HOME.lon, lat: point.lat }).distance))).toBeCloseTo(300, 0);
  });

  it('asks for the surroundings of each hike, not for everything in between', () => {
    const query = overpassQuery([[at(0, 0)], [at(100000, 0)]]), [trails] = query.split('\n').filter((line) => line.includes('highway'));
    const boxes = [...trails.matchAll(/\(([\d.]+),([\d.]+),([\d.]+),([\d.]+)\)/g)].map((match) => match.slice(1).map(Number));
    expect(boxes).toHaveLength(2);
    for (const [, west, , east] of boxes) expect(east - west).toBeLessThan(0.06);
  });

  it('asks for long trips in pieces', () => {
    const trip = [at(0, 0), at(2000, 0), at(90000, 0), at(1000, 500)];
    expect(splitTrips([trip])).toEqual([[trip[0], trip[1], trip[3]], [trip[2]]]);
    expect(splitTrips([trip.slice(0, 2)])).toEqual([trip.slice(0, 2)]);
    expect(buildingQuery([[at(0, 0), at(20, 0), at(600, 0), at(9000, 0)]]).match(/way\[building\]\(around:400,([^)]*)\)/g)!.map((clause) => clause.split(',').length)).toEqual([5, 3]);
  });

  it('tells main streets from others', () => {
    const geometry = [at(0, 0), at(50, 0)], streets = parseStreets({ elements: ['primary', 'trunk_link', 'residential', 'cycleway'].map((highway, id) => ({ type: 'way', id, geometry, tags: { highway } })) });
    expect([streets.main.length, streets.side.length]).toEqual([2, 2]);
  });

  it('knows or guesses how high buildings are', () => {
    const square = (east: number, size: number) => [at(east, 0), at(east + size, 0), at(east + size, size), at(east, size), at(east, 0)], way = (id: number, geometry: LonLat[], tags: Record<string, string>) => ({ type: 'way', id, geometry, tags });
    const buildings = parseBuildings({ elements: [
      way(1, square(0, 12), { building: 'yes', height: '21 m' }), way(2, square(20, 12), { building: 'apartments', 'building:levels': '6' }), way(3, square(40, 12), { building: 'yes', height: '60 ft' }),
      way(4, square(60, 12), { building: 'yes' }), way(5, square(80, 5), { building: 'yes' }), way(6, square(100, 12), { building: 'roof' }), way(1, square(0, 12), { building: 'yes' }),
      { type: 'relation', id: 7, tags: { building: 'yes', height: '9' }, members: [{ role: 'outer', geometry: square(200, 40) }, { role: 'inner', geometry: square(210, 10) }] },
    ] }, ({ lat }) => 500 + (lat - HOME.lat) * 11120); // the ground rises by one metre in ten
    expect(buildings.map(({ height }) => height)).toEqual([21, 19.6, 18.3, 19.6, 3.5, 9]);
    expect(buildings[0].ground).toBeCloseTo(500, 0);
    expect(buildings[5].rings.map((ring) => ring.length)).toEqual([8, 8]);
  });

  it('joins pieces of shore into lakes with islands, and simplifies them', () => {
    const shore = [at(0, 0), at(500, 1), at(1000, 0), at(1000, 1000), at(0, 1000)], island = [at(400, 400), at(600, 400), at(500, 600), at(400, 400)];
    const pieces = [shore.slice(0, 3), [shore[4], shore[3], shore[2]], [shore[4], shore[0]], island];
    expect(joinRings(pieces).map((ring) => ring.length).sort()).toEqual([4, 6]);
    expect(joinRings([shore.slice(0, 3)])).toEqual([]); // cut off
    const relation = { type: 'relation', id: 1, tags: { natural: 'water' }, members: pieces.map((geometry) => ({ geometry })) }, river = { type: 'way', id: 2, tags: { waterway: 'river' }, geometry: shore.slice(0, 3) };
    expect(waterQuery([[HOME]])).not.toContain('out tags'); // relations would come without their members
    const { areas, rivers } = parseWater({ elements: [relation, relation, river] });
    expect(areas).toHaveLength(1);
    expect(areas[0].map((ring) => ring.length / 2).sort()).toEqual([4, 5]); // without the point 1 m off the straight shore
    expect(rivers.map((line) => line.length / 2)).toEqual([2]);
  });

  it('sorts OpenStreetMap elements and spreads places out', () => {
    const { trails, places } = parseOverpass({ elements: [
      { type: 'way', tags: { highway: 'path' }, geometry: [at(0, 0), at(10, 0)] },
      { type: 'node', ...at(9000, 0), tags: { natural: 'peak', name: 'High', ele: '3000' } },
      { type: 'node', ...at(9050, 0), tags: { natural: 'peak', name: 'Beside it', ele: '2990' } },
      { type: 'way', center: at(3000, 0), tags: { natural: 'water', name: 'Lake' } },
      { type: 'node', ...at(1, 1), tags: { natural: 'peak' } },
    ] });
    expect(trails).toHaveLength(1);
    expect(choosePlaces(places, [HOME]).map(({ name }) => name).sort()).toEqual(['High', 'Lake']);
  });
});

describe('choosing tiles', () => {
  const plan: TilePlan = { anchors: [{ ...HOME, zoom: 14 }], areas: [], around: [HOME], radius: 10000, pictures: null };
  const collect = async (changes: Partial<TilePlan>) => {
    const files = new Map<string, Uint8Array>(), tiles = await collectTiles({ ...plan, ...changes }, newElevation(), async () => { throw new Error('No pictures were asked for.'); }, 'webp', files, () => {});
    /** Zoom of the finest tile at a place, or −1 outside the terrain. */
    const zoomAt = (place: LonLat) => Math.max(-1, ...tiles.filter(([zoom, x, y]) => { const [px, py] = toTile(place, zoom); return Math.floor(px) === x && Math.floor(py) === y; }).map(([zoom]) => zoom));
    return { tiles, files, zoomAt };
  };

  it('covers the radius without going far beyond it, and needs no pictures', async () => {
    const { tiles, files, zoomAt } = await collect({});
    for (let bearing = 0; bearing < 360; bearing += 15) {
      expect(zoomAt(destination(HOME, bearing, 9900))).toBeGreaterThan(0);
      expect(zoomAt(destination(HOME, bearing, 18000))).toBe(-1);
    }
    expect(zoomAt(HOME)).toBe(14);
    expect(tiles.every(([, , , , , picture]) => picture === -1)).toBe(true);
    expect([...files.keys()].every((path) => path.startsWith('heights/'))).toBe(true);
  });

  it('makes areas finer or coarser than the rest', async () => {
    const far = destination(HOME, 90, 8000), usual = await collect({}), finer = await collect({ areas: [{ ...far, radius: 500, maxZoom: 15 }] }), coarser = await collect({ areas: [{ ...HOME, radius: 6000, maxZoom: 12 }] });
    expect(usual.zoomAt(far)).toBeLessThan(14);
    for (const bearing of [0, 90, 180, 270]) expect(finer.zoomAt(destination(far, bearing, 490))).toBe(15);
    expect(finer.zoomAt(HOME)).toBe(14);
    expect(coarser.zoomAt(HOME)).toBe(12);
    expect(coarser.tiles.length).toBeLessThan(usual.tiles.length);
  });
});

describe('matching photos to the terrain', () => {
  it.each([[{ heading: 212, pitch: -4, roll: 1.5 }, LENS], [{ heading: 37, pitch: 0.5, roll: -0.5 }, { projection: 'equirectangular', aspect: 150 / 55, width: 150, height: 55, top: 25 } as Lens]])('finds the direction of %o', async (truth, lens) => {
    const elevation = newElevation();
    await loadSurroundings(elevation, HOME);
    const picture = photograph(HOME, truth, lens, Math.round(workSize(lens) / Math.max(1, 1 / lens.aspect)));
    const found = alignToRidges(prepare(picture, lens), findRidges(elevation, HOME, ground(HOME) + 1.7));
    expect(turn(found.heading, truth.heading)).toBeLessThan(0.3);
    expect(Math.abs(found.pitch - truth.pitch)).toBeLessThan(0.3);
    expect(Math.abs(found.roll - truth.roll)).toBeLessThan(0.5);
    expect(found.score - found.runnerUp).toBeGreaterThan(0.06);
  }, 30000);

  it('builds a whole hike, correcting the compass and a position that is kilometres off', async () => {
    const stops = [0, 700, 1400].map((distance) => destination(HOME, 80, distance)), headings = [200, 330, 100];
    const photos = stops.map((stop, i) => {
      // The second photo claims to be somewhere else, with the altitude of where it really was.
      const claimed = i === 1 ? destination(HOME, 200, 9000) : stop, bytes = jpeg(claimed, { altitude: ground(stop) + 48, heading: (headings[i] + 270) % 360, time: `2026:07:08 1${i}:00:00` });
      pictures.set(photoKey(bytes), photograph(stop, { heading: headings[i], pitch: -2, roll: 0 }, LENS, 640));
      return { name: `${i}.jpg`, bytes };
    });
    expect(Math.abs(ground(destination(HOME, 200, 9000)) - ground(stops[1]))).toBeGreaterThan(150);
    const options: TerrainOptions = { maxZoom: 13, radius: 20000, overpass: null, heights: { url: 'heights/{z}/{x}/{y}', maxZoom: 14 }, pictures: { url: 'imagery/{z}/{x}/{y}', type: 'webp' }, fetchBytes: (url) => (url.startsWith('imagery') ? Promise.resolve(Number(tileAddress(url).split('/')[0]) <= 12 ? Uint8Array.of(1) : null) : fetchHeights(url)) };
    const { manifest, files } = await buildTerrain(photos, codec, options);
    manifest.photos.forEach((photo, i) => {
      expect(photo.directionFrom).toBe('terrain');
      expect(turn(photo.orientation.heading, headings[i])).toBeLessThan(1);
      expect(between(photo, stops[i]).distance).toBeLessThan(i === 1 ? 60 : 25);
      expect(Boolean(photo.moved)).toBe(i === 1);
    });
    // Every tile has a height file and a picture of its own or from an ancestor; children come in fours.
    const parents = new Map<string, number>();
    for (const [zoom, x, y, low, high, picture] of manifest.tiles) {
      expect(files.has(`heights/${zoom}/${x}/${y}.bin`)).toBe(true);
      expect(files.has(`imagery/${picture}/${x >> (zoom - picture)}/${y >> (zoom - picture)}.webp`)).toBe(true);
      expect(high).toBeGreaterThan(low);
      if (zoom > manifest.tiles[0][0]) parents.set(`${zoom}/${x >> 1}/${y >> 1}`, (parents.get(`${zoom}/${x >> 1}/${y >> 1}`) ?? 0) + 1);
    }
    expect(new Set(parents.values())).toEqual(new Set([4]));
    const written = JSON.parse(new TextDecoder().decode(files.get('terrain.json'))) as TerrainManifest;
    expect(written.photos.every((photo) => files.has(photo.image) && files.has(photo.thumbnail))).toBe(true);
  }, 60000);

  it('keeps hikes of different days apart, and merges exports', async () => {
    const photo = (name: string, bearing: number, distance: number, day: number, hour: number, hike?: string) => {
      const place = destination(HOME, bearing, distance), bytes = jpeg(place, { altitude: ground(place) + 48, heading: 200, time: `2026:07:0${day} ${hour}:00:00` });
      pictures.set(photoKey(bytes), { width: 64, height: 48, data: new Uint8Array(64 * 48 * 4).fill(128) }); // fog: the compass has to do
      return { name, bytes, hike };
    };
    const options: TerrainOptions = { maxZoom: 13, radius: 20000, overpass: null, heights: { url: 'heights/{z}/{x}/{y}', maxZoom: 14 }, fetchBytes: fetchHeights };
    const a = photo('a.jpg', 0, 0, 8, 10), b = photo('b.jpg', 90, 500, 8, 11), c = photo('c.jpg', 180, 9000, 7, 12), d = photo('d.jpg', 0, 9000, 9, 12, 'Alone');
    const lost = { name: 'lost.jpg', bytes: jpeg(null, { time: '2026:07:09 13:00:00' }), hike: 'Alone' };
    pictures.set(photoKey(lost.bytes), { width: 64, height: 48, data: new Uint8Array(64 * 48 * 4).fill(128) });
    const tall = photo('tall.jpg', 0, 10, 8, 13), warnings: string[] = [];
    pictures.set(photoKey(tall.bytes), { width: 10, height: 70, data: new Uint8Array(2800) });
    pictures.set(photoKey(b.bytes), { width: 192, height: 64, data: new Uint8Array(192 * 64 * 4).fill(128) });
    const [together, second] = await Promise.all([buildTerrain([a, b, c, tall], codec, { ...options, onWarning: (message) => warnings.push(message) }), buildTerrain([d, a, lost], codec, options)]);
    expect(together.manifest.hikes.map(({ title, date }) => [title, date])).toEqual([['2026-07-07', '2026-07-07'], ['2026-07-08', '2026-07-08']]);
    expect(together.manifest.photos.map(({ name, hike }) => [name, hike])).toEqual([['c.jpg', 0], ['a.jpg', 1], ['b.jpg', 1]]);
    expect(together.manifest.hikes[0].route.length).toBe(3);
    expect(together.manifest.hikes[1].route.length).toBeGreaterThan(3);
    expect(together.manifest.title).toBe('2 hikes');
    expect(warnings).toEqual([expect.stringContaining('tall.jpg')]);
    expect(together.manifest.photos[2].lens).toMatchObject({ projection: 'equirectangular', width: 201 });

    const reopened = await readTerrain(together.manifest, async (path) => new Blob([together.files.get(path) as Uint8Array<ArrayBuffer>]));
    expect([...reopened.files.keys()].sort()).toEqual([...together.files.keys()].sort());
    reopened.manifest.photos[0].caption = 'The hut';
    const { manifest, files } = mergeTerrains([reopened, second]);
    expect(manifest.photos.map(({ caption }) => caption).filter(Boolean)).toEqual(['The hut']);
    expect(manifest.hikes.map(({ title }) => title)).toEqual(['2026-07-07', '2026-07-08', 'Alone']);
    expect(manifest.photos.map(({ name, hike }) => [name, hike])).toEqual([['c.jpg', 0], ['a.jpg', 1], ['b.jpg', 1], ['d.jpg', 2], ['lost.jpg', 2]]);
    // Kept beside another photo, to be placed by hand, but not part of the way walked.
    expect(manifest.photos[4]).toMatchObject({ moved: true, directionFrom: 'none', lat: manifest.photos[3].lat });
    expect(manifest.hikes[2].route).toHaveLength(3);
    expect(routeThrough(manifest.photos.slice(1, 3), []).length).toBeGreaterThan(30);
    expect(manifest.photos.every(({ image, thumbnail }) => files.has(image) && files.has(thumbnail))).toBe(true);
    const tiles = new Set(manifest.tiles.map(([zoom, x, y]) => `${zoom}/${x}/${y}`));
    expect(tiles.size).toBe(manifest.tiles.length);
    for (const { manifest: part } of [together, second]) for (const [zoom, x, y] of part.tiles) expect(tiles.has(`${zoom}/${x}/${y}`) && files.has(`heights/${zoom}/${x}/${y}.bin`)).toBe(true);
    for (const [zoom, x, y] of manifest.tiles) if (zoom > manifest.tiles[0][0]) for (const sibling of [0, 1, 2, 3]) expect(tiles.has(`${zoom}/${(x & ~1) + (sibling & 1)}/${(y & ~1) + (sibling >> 1)}`)).toBe(true);
    const other = { ...second, manifest: { ...second.manifest, tiles: second.manifest.tiles.filter(([zoom]) => zoom > second.manifest.tiles[0][0]) } };
    expect(() => mergeTerrains([together, other])).toThrow(/radi/);
  }, 60000);

  it('stands close-ups on the map without looking for the landscape in them, and adds streets and buildings', async () => {
    const LANE: LonLat[] = [HOME, destination(HOME, 90, 300)], house = [0, 90, 180, 270].map((bearing) => destination(HOME, bearing, 10));
    const answers: [RegExp, unknown][] = [
      [/residential/, [{ type: 'way', id: 1, tags: { highway: 'residential' }, geometry: LANE }]],
      [/way\[building\]/, [{ type: 'way', id: 2, tags: { building: 'yes', 'building:levels': '3' }, geometry: [...house, house[0]] }]],
    ];
    const times = ['2026:07:08 10:00:00', '2026:07:08 11:00:00', '2026:07:08 12:00:00'], places = [HOME, destination(HOME, 90, 150), LANE[1]];
    const files = places.map((place, i) => ({ name: `${i}.jpg`, bytes: jpeg(place, { heading: 40, time: times[i], subject: [0.4, 6, 4294967.295][i] }) }));
    // Noise has no ridges to find.
    for (const { bytes } of files) pictures.set(photoKey(bytes), { width: 160, height: 120, data: Uint8Array.from({ length: 160 * 120 * 4 }, (_, i) => (i % 4 === 3 ? 255 : (i * 7919) % 251)) });
    const options: TerrainOptions = {
      maxZoom: 13, radius: 5000, streets: true, buildings: true, heights: { url: 'heights/{z}/{x}/{y}', maxZoom: 14 }, overpass: 'https://overpass',
      fetchBytes: (url) => (url.startsWith('https://overpass') ? Promise.resolve(new TextEncoder().encode(JSON.stringify({ elements: answers.find(([query]) => query.test(decodeURIComponent(url)))?.[1] ?? [] }))) : fetchHeights(url)),
    };
    const result = await buildTerrain(files, codec, options), { manifest } = result;
    expect(manifest.photos.map(({ closeUp }) => closeUp)).toEqual([true, true, undefined]);
    expect(manifest.title).toBe('Trip on 2026-07-08');
    expect(manifest.streets!.side).toHaveLength(1);
    expect(manifest.hikes[0].route.length / 3).toBeGreaterThan(15); // along the street, with a point every 15 m
    const [building] = JSON.parse(new TextDecoder().decode(result.files.get(manifest.buildings!)));
    expect(building.height).toBeGreaterThanOrEqual(10.3);
    expect(building.rings[0]).toHaveLength(8);

    const source = { url: 'imagery/{z}/{x}/{y}', type: 'webp' }, finest = manifest.tiles.at(-1)![0], fetchBytes = async (url: string) => (Number(tileAddress(url).split('/')[0]) < finest ? Uint8Array.of(1) : null);
    const pictured = await addPictures(result, { source, fetchBytes });
    expect(pictured.manifest.tiles.every(([zoom, , , , , picture]) => picture === Math.min(zoom, finest - 1))).toBe(true); // the finest use their parents'
    expect([...pictured.files.keys()].filter((path) => path.startsWith('imagery/'))).toHaveLength(manifest.tiles.filter(([zoom]) => zoom < finest).length);
    expect(manifest.tiles.every((tile) => tile[5] === -1)).toBe(true);
    const plain = removePictures(pictured);
    expect([plain.manifest.tiles, plain.files.size]).toEqual([manifest.tiles, result.files.size]);

    const again = mergeTerrains([await readTerrain(manifest, async (path) => new Blob([result.files.get(path) as Uint8Array<ArrayBuffer>])), result]);
    expect(again.manifest.streets!.side).toHaveLength(1);
    expect(JSON.parse(new TextDecoder().decode(again.files.get(again.manifest.buildings!)))).toHaveLength(1);
    expect(again.manifest.photos.filter(({ closeUp }) => closeUp)).toHaveLength(2);
  }, 60000);

  it('explains what is missing when no photo has a position', async () => {
    const bytes = jpeg(null);
    pictures.set(photoKey(bytes), { width: 4, height: 3, data: new Uint8Array(48) });
    await expect(buildTerrain([{ name: 'a.jpg', bytes }], codec, { overpass: null })).rejects.toThrow(/location/);
  });
});
