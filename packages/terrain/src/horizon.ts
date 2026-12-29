/** What the terrain looks like from a place: the skyline, and the ridges in front of it. */
import { apparentDrop, destination, toTile, type LonLat } from '@luminiferous/view/terrain';
import type { Elevation } from './elevation.ts';

/** How detailed the ground needs to be at each distance: [up to metres, zoom]. Tiles are 512 px, so zoom 14 is about 3 m per pixel in the Alps. */
export const DETAIL: [number, number][] = [[600, 16], [4000, 14], [22000, 12], [120000, 10]];

export interface Ridges {
  count: number;
  /** The skyline comes last, from this index on. */
  skyline: number;
  /** Radians from north. */
  azimuth: Float32Array;
  /** Radians above the horizontal. */
  elevation: Float32Array;
  distance: Float32Array;
  /** 1 for the skyline; less for ridges whose background is not much farther away. */
  weight: Float32Array;
}

export async function loadSurroundings(elevation: Elevation, place: LonLat): Promise<void> {
  for (const [radius, zoom] of DETAIL) await elevation.loadAround(place, radius, Math.min(zoom, elevation.maxZoom));
}

const NEAREST = 4;

export interface RidgeOptions {
  /** Directions around the full circle, and the growth of distance per step. */
  azimuths?: number;
  step?: number;
  /** Only this part of the circle: its middle and half-width in degrees. */
  heading?: number;
  within?: number;
}

/** Walks outwards in every direction, noting where the ground drops out of sight. `eye` is the camera's height above sea level. */
export function findRidges(elevation: Elevation, place: LonLat, eye: number, { azimuths: around = 3600, step = 1.004, heading = 0, within = 180 }: RidgeOptions = {}): Ridges {
  const directions = Array.from({ length: around }, (_, index) => index).filter((index) => Math.abs((((index / around) * 360 - heading + 900) % 360) - 180) <= within);
  const azimuths: number[] = [], elevations: number[] = [], distances: number[] = [], weights: number[] = [];
  const top = new Float32Array(around).fill(-9), topDistance = new Float32Array(around);
  const add = (index: number, weight: number) => { azimuths.push((index / around) * 2 * Math.PI); elevations.push(top[index]); distances.push(topDistance[index]); weights.push(weight); };
  // On the scale of one step a circle in tile space is accurate enough if its centre and radius come from true positions.
  for (let distance = NEAREST; distance < DETAIL[DETAIL.length - 1][0]; distance *= step) {
    const zoom = Math.min(elevation.maxZoom, DETAIL.find(([radius]) => distance <= radius)![1]), drop = apparentDrop(distance);
    const [west, east, north, south] = [270, 90, 0, 180].map((bearing) => toTile(destination(place, bearing, distance), zoom));
    const centerX = (west[0] + east[0]) / 2, centerY = (north[1] + south[1]) / 2, radiusX = (east[0] - west[0]) / 2, radiusY = (south[1] - north[1]) / 2;
    for (const index of directions) {
      const angle = (index / around) * 2 * Math.PI, height = elevation.heightAtTile(centerX + radiusX * Math.sin(angle), centerY - radiusY * Math.cos(angle), zoom);
      if (!(height > -500)) continue;
      const slope = Math.atan2(height - eye - drop, distance);
      if (slope <= top[index]) continue;
      // The ground comes back into view here. If it had been hidden for a while, the last visible point was a ridge.
      const jump = distance / topDistance[index];
      if (topDistance[index] > 30 && jump > 1.15) add(index, Math.min(0.6, 0.6 * Math.log(jump)));
      top[index] = slope;
      topDistance[index] = distance;
    }
  }
  const skyline = azimuths.length;
  for (const index of directions) if (topDistance[index] > 0) add(index, 1);
  return { count: azimuths.length, skyline, azimuth: Float32Array.from(azimuths), elevation: Float32Array.from(elevations), distance: Float32Array.from(distances), weight: Float32Array.from(weights) };
}
