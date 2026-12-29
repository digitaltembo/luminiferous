/**
 * The part of an address after `#` that says what is on view, for links to share. Its parts are separated by commas:
 * - `64`: at the 64th photo; or `46.71728,8.17546,893`: at a place (latitude, longitude and metres above sea level on terrain, else x, y, z)
 * - `302h`, `-7p`, `40f`: heading (clockwise), pitch and vertical field of view in degrees
 * - `1200d`: distance of the point to orbit around
 * - `50o`: how strongly the photo covers what is behind it, in percent
 * - `xt.2`: hidden things. `c` cameras, `t` trails and streets, `n` names, `b` buildings, and hikes by number
 * What is left out is as usual. An empty text is the starting view.
 */
export interface Link {
  /** Counted from 1. */
  photo?: number;
  place?: [number, number, number];
  heading?: number;
  pitch?: number;
  fov?: number;
  distance?: number;
  /** From 0 to 1. */
  opacity?: number;
  hidden?: string[];
}

const NUMBER = String.raw`-?\d+(?:\.\d+)?`, NUMBERED = new RegExp(`^(${NUMBER})([hpfdo]?)$`);
const FIELDS = { h: 'heading', p: 'pitch', f: 'fov', d: 'distance', o: 'opacity' } as const;

/** Without trailing zeros, exponents or a negative zero. */
const short = (value: number, decimals: number): string => String(Number(value.toFixed(decimals)) + 0);

/** `placeDecimals` is for each coordinate of the place. */
export function formatLink(link: Link, placeDecimals: readonly number[] = [3, 3, 3]): string {
  const parts: string[] = [];
  if (link.photo !== undefined) parts.push(String(link.photo));
  else if (link.place) parts.push(...link.place.map((value, i) => short(value, placeDecimals[i])));
  if (link.heading !== undefined) parts.push(`${short(((link.heading % 360) + 360) % 360, 1).replace(/^360$/, '0')}h`);
  if (link.pitch !== undefined) parts.push(`${short(link.pitch, 1)}p`);
  if (link.fov !== undefined) parts.push(`${short(link.fov, 1)}f`);
  if (link.distance !== undefined) parts.push(`${short(link.distance, decimalsFor(link.distance))}d`);
  if (link.opacity !== undefined) parts.push(`${short(link.opacity * 100, 0)}o`);
  if (link.hidden?.length) parts.push(`x${link.hidden.join('.')}`);
  return parts.join(',');
}

/** Null if the text is not such a link. */
export function parseLink(text: string): Link | null {
  const link: Link = {}, plain: number[] = [];
  for (const part of text.replace(/^#/, '').split(',')) {
    if (!part) continue;
    if (/^x\w+(\.\w+)*$/.test(part)) { link.hidden = part.slice(1).split('.'); continue; }
    const [, digits, unit] = NUMBERED.exec(part) ?? [];
    if (digits === undefined) return null;
    if (unit) link[FIELDS[unit as keyof typeof FIELDS]] = Number(digits); else plain.push(Number(digits));
  }
  if (link.opacity !== undefined) link.opacity /= 100;
  if (link.distance !== undefined && !(link.distance > 0) || link.fov !== undefined && !(link.fov >= 1 && link.fov <= 170) || Math.abs(link.pitch ?? 0) > 90) return null;
  if (plain.length === 3) link.place = plain as [number, number, number];
  else if (plain.length === 1 && Number.isInteger(plain[0]) && plain[0] > 0) [link.photo] = plain;
  else if (plain.length) return null;
  return link;
}

/** Decimals that keep a length to about a thousandth. */
export const decimalsFor = (length: number): number => Math.min(12, Math.max(0, 2 - Math.floor(Math.log10(Math.max(length, 1e-10)))));
