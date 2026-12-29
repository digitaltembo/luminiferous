/** Outlines and heights of buildings from OpenStreetMap. */
import { between, type LonLat, type TerrainBuilding } from '@luminiferous/view/terrain';
import { joinRings, type Element } from './map.ts';

/** Buildings are fetched this far, in metres, from the way between photos. */
const REACH = 400;
/** Photos farther apart than this were hardly walked between. */
const LONGEST_WALK = 1500;
/** Usual heights in metres of kinds that seldom say. Others are taken to be as high as their neighbours. */
const USUAL: Record<string, number> = {
  garage: 3, garages: 3, shed: 3, hut: 3, kiosk: 3, toilets: 3, carport: 3, greenhouse: 3, farm_auxiliary: 6, barn: 7, stable: 5, cabin: 4, bungalow: 5,
  house: 7.5, detached: 7.5, semidetached_house: 7.5, terrace: 8, farm: 8, church: 14, chapel: 8, cathedral: 28, tower: 20,
};
const STOREY = 3.1, SMALL_AREA = 45, SMALL_HEIGHT = 3.5, HEIGHT_WITHOUT_NEIGHBOURS = 8, NEIGHBOURS = 9;

/** `walks` are the places of the photos of each hike, in order. */
export function buildingQuery(walks: LonLat[][]): string {
  const runs = walks.flatMap((places) => {
    const pieces: LonLat[][] = [];
    for (const place of places) {
      const piece = pieces[pieces.length - 1], last = piece?.[piece.length - 1], distance = last ? between(last, place).distance : Infinity;
      if (distance > LONGEST_WALK) pieces.push([place]); else if (distance > 50) piece.push(place);
    }
    return pieces;
  });
  const clauses = runs.map((run) => { const around = `(around:${REACH},${run.map(({ lat, lon }) => `${lat.toFixed(4)},${lon.toFixed(4)}`).join(',')})`; return `way[building]${around};relation[building]${around};`; });
  return `[out:json][timeout:90];(${clauses.join('')});out geom qt;`;
}

const metres = (text: string | undefined): number => {
  const value = Number.parseFloat((text ?? '').replace(',', '.'));
  return /'|ft/.test(text ?? '') ? value * 0.3048 : value;
};

export function parseBuildings(json: { elements?: Element[] }, heightAt: (place: LonLat) => number): TerrainBuilding[] {
  const found: { rings: LonLat[][]; middle: LonLat; height?: number }[] = [], seen = new Set<string>();
  for (const { type, id, geometry, members, tags = {} } of json.elements ?? []) {
    const key = `${type} ${id}`;
    // Canopies stand on posts, and what is underground does not show.
    if (seen.has(key) || tags.building === 'roof' || tags.building === 'no' || tags.location === 'underground') continue;
    seen.add(key);
    const pieces = (role: string) => joinRings((members ?? []).flatMap((member) => (member.geometry && (member.role || 'outer') === role ? [member.geometry] : [])));
    const outers = type === 'relation' ? pieces('outer') : joinRings(geometry ? [geometry] : []), inners = type === 'relation' ? pieces('inner') : [];
    const storeys = Number.parseFloat(tags['building:levels'] ?? '') + (Number.parseFloat(tags['roof:levels'] ?? '') || 0);
    for (const outer of outers) {
      const area = areaOf(outer), told = [metres(tags.height), storeys * STOREY + 1].find((value) => value > 1 && value < 900);
      if (area < 6) continue;
      // Courtyards belong to the part of the building that they lie in.
      const rings = [outer, ...inners.filter((inner) => outers.length === 1 || contains(outer, inner[0]))];
      found.push({ rings, middle: middleOf(outer), height: told ?? USUAL[tags.building] ?? (area < SMALL_AREA ? SMALL_HEIGHT : undefined) });
    }
  }
  const known = found.filter(({ height }) => height !== undefined && height > SMALL_HEIGHT);
  return found.map(({ rings, middle, height }) => {
    const levels = rings[0].map(heightAt).filter((value) => !Number.isNaN(value)), ground = levels.length ? Math.min(...levels) : 0;
    const top = Math.max(height ?? usualAround(middle, known), Math.max(ground, ...levels) - ground + 2.5); // clear of the slope behind it
    return { ground: round(ground, 1), height: round(top, 1), rings: rings.map((ring) => ring.slice(0, -1).flatMap(({ lon, lat }) => [round(lon, 6), round(lat, 6)])) };
  });
}

const round = (value: number, decimals: number) => Number(value.toFixed(decimals));

/** The middle height of the nearest buildings that tell. */
function usualAround(place: LonLat, known: { middle: LonLat; height?: number }[]): number {
  const squeeze = Math.cos((place.lat * Math.PI) / 180), nearest: { distance: number; height: number }[] = [];
  for (const { middle, height } of known) {
    const distance = Math.hypot((middle.lon - place.lon) * squeeze, middle.lat - place.lat);
    if (nearest.length === NEIGHBOURS && distance >= nearest[NEIGHBOURS - 1].distance) continue;
    if (nearest.length === NEIGHBOURS) nearest.pop();
    const farther = nearest.findIndex((other) => other.distance > distance);
    nearest.splice(farther < 0 ? nearest.length : farther, 0, { distance, height: height! });
  }
  return nearest.length < 3 ? HEIGHT_WITHOUT_NEIGHBOURS : nearest.map(({ height }) => height).sort((a, b) => a - b)[nearest.length >> 1];
}

const middleOf = (ring: LonLat[]): LonLat => ({ lon: ring.reduce((sum, { lon }) => sum + lon, 0) / ring.length, lat: ring.reduce((sum, { lat }) => sum + lat, 0) / ring.length });

function areaOf(ring: LonLat[]): number {
  const north = 111200, east = north * Math.cos((ring[0].lat * Math.PI) / 180);
  let twice = 0;
  for (let i = 1; i < ring.length; i++) twice += (ring[i - 1].lon - ring[0].lon) * east * (ring[i].lat - ring[0].lat) * north - (ring[i].lon - ring[0].lon) * east * (ring[i - 1].lat - ring[0].lat) * north;
  return Math.abs(twice) / 2;
}

function contains(ring: LonLat[], { lon, lat }: LonLat): boolean {
  let inside = false;
  for (let i = 1; i < ring.length; i++) {
    const a = ring[i - 1], b = ring[i];
    if (a.lat > lat !== b.lat > lat && lon < a.lon + ((lat - a.lat) / (b.lat - a.lat)) * (b.lon - a.lon)) inside = !inside;
  }
  return inside;
}
