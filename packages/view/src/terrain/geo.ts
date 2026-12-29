/** Geography: Web Mercator tiles, and a flat metric frame around the hike. */

export interface LonLat { lon: number; lat: number }

const RAD = Math.PI / 180, EARTH_RADIUS = 6371008.8;
/** Light bends around the Earth a little, so distant peaks look higher than geometry says. The usual correction is a larger Earth. */
const APPARENT_RADIUS = EARTH_RADIUS / (1 - 0.13);

/** Fractional tile coordinates. */
export function toTile({ lon, lat }: LonLat, zoom: number): [number, number] {
  const size = 2 ** zoom;
  return [((lon + 180) / 360) * size, ((1 - Math.asinh(Math.tan(lat * RAD)) / Math.PI) / 2) * size];
}

export function fromTile(x: number, y: number, zoom: number): LonLat {
  const size = 2 ** zoom;
  return { lon: (x / size) * 360 - 180, lat: Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / size))) / RAD };
}

/** Width of a tile on the ground, in metres. */
export const tileMeters = (lat: number, zoom: number): number => (2 * Math.PI * EARTH_RADIUS * Math.cos(lat * RAD)) / 2 ** zoom;

/** Great-circle distance in metres and initial bearing in degrees from north. */
export function between(from: LonLat, to: LonLat): { distance: number; bearing: number } {
  const lat1 = from.lat * RAD, lat2 = to.lat * RAD, dLat = lat2 - lat1, dLon = (to.lon - from.lon) * RAD;
  const chord = Math.sin(dLat / 2) ** 2 + Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLon / 2) ** 2;
  const bearing = Math.atan2(Math.sin(dLon) * Math.cos(lat2), Math.cos(lat1) * Math.sin(lat2) - Math.sin(lat1) * Math.cos(lat2) * Math.cos(dLon)) / RAD;
  return { distance: 2 * EARTH_RADIUS * Math.asin(Math.min(1, Math.sqrt(chord))), bearing: (bearing + 360) % 360 };
}

export function destination({ lon, lat }: LonLat, bearing: number, distance: number): LonLat {
  const angle = distance / EARTH_RADIUS, lat1 = lat * RAD, course = bearing * RAD;
  const lat2 = Math.asin(Math.sin(lat1) * Math.cos(angle) + Math.cos(lat1) * Math.sin(angle) * Math.cos(course));
  return { lon: lon + Math.atan2(Math.sin(course) * Math.sin(angle) * Math.cos(lat1), Math.cos(angle) - Math.sin(lat1) * Math.sin(lat2)) / RAD, lat: lat2 / RAD };
}

/** How far below the tangent plane the surface appears at a distance, in metres. */
export const apparentDrop = (distance: number): number => (distance * distance) / (2 * APPARENT_RADIUS);

/**
 * Metres around an origin: +X east, +Y up, +Z south. Distances and bearings from the origin are true, and heights sink
 * with distance as they appear to, so that horizons are right.
 */
export class LocalFrame {
  readonly origin: LonLat;
  constructor(origin: LonLat) { this.origin = origin; }

  toLocal(place: LonLat, height: number): [number, number, number] {
    const { distance, bearing } = between(this.origin, place), angle = bearing * RAD;
    return [distance * Math.sin(angle), height - apparentDrop(distance), -distance * Math.cos(angle)];
  }

  /** Unit vectors to the east, up and south of a place. Far from the origin they turn with the Earth. */
  axesAt(place: LonLat): [east: [number, number, number], up: [number, number, number], south: [number, number, number]] {
    const across = (bearing: number): [number, number, number] => {
      const from = this.toLocal(destination(place, bearing + 180, 50), 0), to = this.toLocal(destination(place, bearing, 50), 0), step = from.map((value, i) => to[i] - value), length = Math.hypot(...step);
      return [step[0] / length, step[1] / length, step[2] / length];
    };
    const east = across(90), south = across(180);
    return [east, [south[1] * east[2] - south[2] * east[1], south[2] * east[0] - south[0] * east[2], south[0] * east[1] - south[1] * east[0]], south];
  }

  toGeo([x, y, z]: ArrayLike<number> & Iterable<number>): LonLat & { height: number } {
    const distance = Math.hypot(x, z);
    return { ...destination(this.origin, Math.atan2(x, -z) / RAD, distance), height: y + apparentDrop(distance) };
  }
}
