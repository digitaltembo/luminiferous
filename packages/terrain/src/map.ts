/** Trails and places from OpenStreetMap, and the likely way walked. */
import { between, type Line, type LonLat, type TerrainPlace, type TerrainWater } from '@luminiferous/view/terrain';

export interface MapData {
  trails: LonLat[][];
  places: (Omit<TerrainPlace, 'height' | 'rank'> & { height?: number })[];
}

export interface Element { type: string; id?: number; members?: { role?: string; geometry?: LonLat[] }[]; lat?: number; lon?: number; center?: LonLat; geometry?: LonLat[]; tags?: Record<string, string> }

export const PLACE_RADIUS = 45000;
const TRAIL_MARGIN = 2000;

export interface Box { west: number; south: number; east: number; north: number }

export function boxAround(places: LonLat[], margin: number): Box {
  const lons = places.map(({ lon }) => lon), lats = places.map(({ lat }) => lat), dLat = margin / 111200, dLon = dLat / Math.cos((lats[0] * Math.PI) / 180);
  return { west: Math.min(...lons) - dLon, south: Math.min(...lats) - dLat, east: Math.max(...lons) + dLon, north: Math.max(...lats) + dLat };
}

/** Trips farther across than this are asked for in pieces, which start where photos are far apart. */
const LONG_TRIP = 25000, NEXT_AREA = 5000;

export function splitTrips(groups: LonLat[][]): LonLat[][] {
  return groups.flatMap((places) => {
    const box = boxAround(places, 0);
    if (between({ lon: box.west, lat: box.south }, { lon: box.east, lat: box.north }).distance < LONG_TRIP) return [places];
    const pieces: LonLat[][] = [];
    for (const place of places) {
      const near = pieces.find((piece) => piece.some((other) => between(other, place).distance < NEXT_AREA));
      if (near) near.push(place); else pieces.push([place]);
    }
    return pieces;
  });
}

/** Clauses that ask for what is around each group of places, each thing once. */
function clausesFor(groups: LonLat[][], radius: number) {
  return (whats: string[], margin: number, output: string) => {
    const areas = groups.map((places) => { const box = boxAround(places, Math.min(margin, radius)); return [box.south, box.west, box.north, box.east].map((value) => value.toFixed(4)).join(','); });
    return `(${areas.flatMap((area) => whats.map((what) => `${what}(${area});`)).join('')});out ${output};`;
  };
}

export function overpassQuery(groups: LonLat[][], radius = PLACE_RADIUS): string {
  const within = clausesFor(groups, radius);
  return ['[out:json][timeout:90];',
    within(['way[highway~"^(path|footway|track|steps|bridleway|pedestrian)$"]'], TRAIL_MARGIN, 'tags geom qt'),
    within(['node[natural=peak][name][ele]'], PLACE_RADIUS, 'qt'),
    within(['node[natural=saddle][name]'], 4000, 'qt'),
    within(['node[place~"^(city|town|village)$"][name]'], 20000, 'qt'),
    within(['nwr[tourism~"^(alpine_hut|wilderness_hut|viewpoint)$"][name]'], 4000, 'tags center qt'),
    within(['nwr[natural=water][name][water=lake]'], 15000, 'tags center qt')].join('\n');
}

const MAIN_STREETS = '(motorway|trunk|primary|secondary)(_link)?';

export function streetQuery(groups: LonLat[][], radius = PLACE_RADIUS): string {
  return `[out:json][timeout:90];\n${clausesFor(groups, radius)([`way[highway~"^(${MAIN_STREETS}|tertiary|tertiary_link|unclassified|residential|living_street|cycleway|busway|road)$"][tunnel!=yes]`], TRAIL_MARGIN, 'tags geom qt')}`;
}

export function parseStreets(json: { elements?: Element[] }): { main: LonLat[][]; side: LonLat[][] } {
  const streets: { main: LonLat[][]; side: LonLat[][] } = { main: [], side: [] }, isMain = new RegExp(`^${MAIN_STREETS}$`);
  for (const { type, geometry, tags = {} } of json.elements ?? []) if (type === 'way' && tags.highway && geometry) streets[isMain.test(tags.highway) ? 'main' : 'side'].push(geometry.map(({ lon, lat }) => ({ lon, lat })));
  return streets;
}

/** Every pond nearby, and what has a name farther away. */
export function waterQuery(groups: LonLat[][], radius = PLACE_RADIUS): string {
  // Not `out tags geom`, which leaves out the shores of lakes that are mapped as relations.
  const within = clausesFor(groups, radius);
  return ['[out:json][timeout:90];',
    within(['way[natural=water]', 'relation[natural=water]'], 4000, 'geom qt'),
    within(['way[natural=water][name]', 'relation[natural=water][name]'], 30000, 'geom qt'),
    within(['way[waterway=river]'], 15000, 'geom qt')].join('\n');
}

/** Outlines are simplified to this many metres. */
const WATER_TOLERANCE = 6;

export function parseWater(json: { elements?: Element[] }): TerrainWater {
  const water: TerrainWater = { areas: [], rivers: [] }, seen = new Set<string>();
  for (const { type, id, geometry, members, tags = {} } of json.elements ?? []) {
    const key = `${type} ${id}`;
    if (seen.has(key)) continue;
    seen.add(key);
    if (tags.waterway) { if (geometry && geometry.length > 1) water.rivers.push(outline(geometry)); continue; }
    const rings = type === 'relation' ? joinRings((members ?? []).flatMap((member) => (member.geometry ? [member.geometry] : []))) : geometry ? [geometry] : [];
    const area = rings.map(outline).filter((ring) => ring.length >= 6);
    if (area.length) water.areas.push(area);
  }
  return water;
}

const outline = (line: LonLat[]) => simplify(line, WATER_TOLERANCE).flatMap(({ lon, lat }) => [Number(lon.toFixed(5)), Number(lat.toFixed(5))]);
const samePlace = (a: LonLat, b: LonLat) => a.lon === b.lon && a.lat === b.lat;

/** Large lakes are mapped as pieces of shore, in any order and direction. */
export function joinRings(pieces: LonLat[][]): LonLat[][] {
  const rings: LonLat[][] = [], open = pieces.filter((piece) => piece.length > 1).map((piece) => [...piece]);
  while (open.length) {
    const ring = open.pop()!;
    while (!samePlace(ring[0], ring[ring.length - 1])) {
      const end = ring[ring.length - 1], next = open.findIndex((piece) => samePlace(piece[0], end) || samePlace(piece[piece.length - 1], end));
      if (next < 0) break;
      const [piece] = open.splice(next, 1);
      if (!samePlace(piece[0], end)) piece.reverse();
      for (const point of piece.slice(1)) ring.push(point);
    }
    if (ring.length > 3 && samePlace(ring[0], ring[ring.length - 1])) rings.push(ring);
  }
  return rings;
}

/** Leaves out points that lie within `tolerance` metres of the line without them (Douglas–Peucker). */
export function simplify(line: LonLat[], tolerance: number): LonLat[] {
  const north = 111200, east = north * Math.cos((line[0].lat * Math.PI) / 180), kept = new Set([0, line.length - 1]), waiting: [number, number][] = [[0, line.length - 1]];
  while (waiting.length) {
    const [from, to] = waiting.pop()!, start = line[from], dx = (line[to].lon - start.lon) * east, dy = (line[to].lat - start.lat) * north, length = dx * dx + dy * dy;
    let farthest = -1, most = tolerance;
    for (let i = from + 1; i < to; i++) {
      const x = (line[i].lon - start.lon) * east, y = (line[i].lat - start.lat) * north, along = length ? Math.max(0, Math.min(1, (x * dx + y * dy) / length)) : 0, distance = Math.hypot(x - along * dx, y - along * dy);
      if (distance > most) { most = distance; farthest = i; }
    }
    if (farthest < 0) continue;
    kept.add(farthest);
    waiting.push([from, farthest], [farthest, to]);
  }
  return line.filter((_, i) => kept.has(i));
}

export function parseOverpass(json: { elements?: Element[] }): MapData {
  const result: MapData = { trails: [], places: [] };
  for (const { type, lat, lon, center, geometry, tags = {} } of json.elements ?? []) {
    if (type === 'way' && tags.highway && geometry) { result.trails.push(geometry.map((point) => ({ lon: point.lon, lat: point.lat }))); continue; }
    const place = center ?? (lat !== undefined && lon !== undefined ? { lat, lon } : null);
    if (!place || !tags.name) continue;
    const kind = tags.natural === 'peak' ? 'peak' : tags.natural === 'saddle' ? 'saddle' : tags.natural === 'water' ? 'water' : tags.place ? 'settlement' : tags.tourism === 'viewpoint' ? 'viewpoint' : 'hut';
    const height = Number.parseFloat(tags.ele ?? '');
    result.places.push({ name: tags.name, kind, lon: place.lon, lat: place.lat, ...(Number.isFinite(height) && { height }) });
  }
  return result;
}

/** The most notable places, spread out more thinly the farther they are from the hike. */
export function choosePlaces(places: MapData['places'], near: LonLat[], most = 220): MapData['places'] {
  const bonus = { water: 1500, settlement: 700, hut: 900, saddle: 200, viewpoint: 200, peak: 0 };
  const rated = places.map((place) => {
    const distance = Math.min(...near.map((point) => between(point, place).distance));
    // Nearby places matter most; far away only the giants do.
    return { place, distance, importance: (place.height ?? 0) + bonus[place.kind] - distance / 12 + 2500 * Math.exp(-distance / 1500) };
  }).sort((a, b) => b.importance - a.importance);
  const chosen: typeof rated = [];
  for (const candidate of rated) {
    if (chosen.length >= most) break;
    if (chosen.every((other) => between(other.place, candidate.place).distance > Math.max(150, 0.05 * candidate.distance))) chosen.push(candidate);
  }
  return chosen.map(({ place }) => place);
}

/** Joins stops along trails where there are any, else in straight lines. */
export function findRoute(stops: LonLat[], trails: LonLat[][]): LonLat[] {
  const points: LonLat[] = [], ids = new Map<string, number>(), links: { to: number; length: number }[][] = [];
  const idOf = (point: LonLat) => {
    const key = `${point.lon.toFixed(7)},${point.lat.toFixed(7)}`;
    let id = ids.get(key);
    if (id === undefined) { id = points.length; ids.set(key, id); points.push(point); links.push([]); }
    return id;
  };
  for (const trail of trails) for (let i = 1; i < trail.length; i++) {
    const from = idOf(trail[i - 1]), to = idOf(trail[i]), length = between(points[from], points[to]).distance;
    links[from].push({ to, length });
    links[to].push({ to: from, length });
  }
  const snap = (stop: LonLat) => {
    let best = -1, closest = 200;
    points.forEach((point, id) => { const { distance } = between(stop, point); if (distance < closest) { closest = distance; best = id; } });
    return best;
  };
  const route: LonLat[] = stops.slice(0, 1);
  for (let i = 1; i < stops.length; i++) {
    const direct = between(stops[i - 1], stops[i]).distance;
    if (direct < 15) continue;
    const from = snap(stops[i - 1]), to = snap(stops[i]);
    if (from >= 0 && to >= 0) route.push(...(shortestPath(links, from, to, 2.5 * direct + 500)?.map((id) => points[id]) ?? []));
    route.push(stops[i]);
  }
  return route;
}

/** The way through some stops, along the trails of a manifest. Afterwards, points are at most 15 m apart. */
export function routeThrough(stops: LonLat[], trails: Line[]): LonLat[] {
  return subdivide(findRoute(stops, trails.map((line) => Array.from({ length: line.length / 3 }, (_, i) => ({ lon: line[i * 3], lat: line[i * 3 + 1] })))), 15);
}

function shortestPath(links: { to: number; length: number }[][], from: number, to: number, longest: number): number[] | null {
  const reached = new Map([[from, 0]]), cameFrom = new Map<number, number>(), heap: [number, number][] = [[0, from]];
  const push = (item: [number, number]) => {
    let at = heap.push(item) - 1;
    for (let up; at > 0 && heap[(up = (at - 1) >> 1)][0] > item[0]; at = up) [heap[at], heap[up]] = [heap[up], heap[at]];
  };
  const pop = (): [number, number] => {
    const top = heap[0], last = heap.pop()!;
    if (!heap.length) return top;
    heap[0] = last;
    for (let at = 0; ;) {
      let least = at;
      for (const child of [2 * at + 1, 2 * at + 2]) if (child < heap.length && heap[child][0] < heap[least][0]) least = child;
      if (least === at) return top;
      [heap[at], heap[least]] = [heap[least], heap[at]];
      at = least;
    }
  };
  while (heap.length) {
    const [length, node] = pop();
    if (node === to) {
      const path = [to];
      while (path[0] !== from) path.unshift(cameFrom.get(path[0])!);
      return path;
    }
    if (length > reached.get(node)!) continue;
    for (const link of links[node]) {
      const total = length + link.length;
      if (total > longest || total >= (reached.get(link.to) ?? Infinity)) continue;
      reached.set(link.to, total);
      cameFrom.set(link.to, node);
      push([total, link.to]);
    }
  }
  return null;
}

/** Points no farther apart than `spacing` metres. */
export function subdivide(line: LonLat[], spacing: number): LonLat[] {
  const result = line.slice(0, 1);
  for (let i = 1; i < line.length; i++) {
    const from = line[i - 1], to = line[i], parts = Math.ceil(between(from, to).distance / spacing);
    for (let part = 1; part <= parts; part++) result.push({ lon: from.lon + ((to.lon - from.lon) * part) / parts, lat: from.lat + ((to.lat - from.lat) * part) / parts });
  }
  return result;
}

export function flatten(line: LonLat[], heightAt: (point: LonLat) => number): Line {
  return line.flatMap((point) => [Number(point.lon.toFixed(6)), Number(point.lat.toFixed(6)), Number(heightAt(point).toFixed(1))]);
}
