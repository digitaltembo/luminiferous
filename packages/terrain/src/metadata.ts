/** What a photo says about itself: EXIF position, time and lens, and Google Photo Sphere metadata for panoramas. */
import type { LonLat } from '@luminiferous/view/terrain';

export interface PhotoMetadata {
  position?: LonLat;
  altitude?: number;
  /** Compass direction of the view, in degrees from north. Phones are often 10–20° off. */
  heading?: number;
  /** Milliseconds since 1970, as exactly as the photo tells. */
  time?: number;
  /** As written by the camera, in local time: "2026-07-08T12:31:04+02:00". */
  localTime?: string;
  /** Focal length as if on 35 mm film (43.27 mm diagonal). */
  focal35?: number;
  /** How far away the camera focused, in metres; Infinity for the far distance. Phones are often wrong by a factor of two. */
  subjectDistance?: number;
  /** For panoramas: horizontal angle covered and the angle above the horizon of the top edge, both in degrees, and degrees per pixel. */
  panorama?: { width: number; top: number; height: number };
  /** EXIF orientation, 1–8. */
  orientation: number;
}

export function readMetadata(bytes: Uint8Array): PhotoMetadata {
  const result: PhotoMetadata = { orientation: 1 };
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return result;
  let offset = 2;
  while (offset + 4 < bytes.length && bytes[offset] === 0xff) {
    const marker = bytes[offset + 1], length = (bytes[offset + 2] << 8) | bytes[offset + 3];
    if (marker === 0xda) break;
    if (marker === 0xe1) {
      const segment = bytes.subarray(offset + 4, offset + 2 + length), start = new TextDecoder('latin1').decode(segment.subarray(0, 30));
      if (start.startsWith('Exif\0\0')) readExif(segment.subarray(6), result);
      else if (start.startsWith('http://ns.adobe.com/xap/1.0/')) readPanorama(new TextDecoder().decode(segment), result);
    }
    offset += 2 + length;
  }
  return result;
}

function readExif(tiff: Uint8Array, result: PhotoMetadata) {
  const view = new DataView(tiff.buffer, tiff.byteOffset, tiff.byteLength), little = view.getUint16(0) === 0x4949;
  const u16 = (at: number) => view.getUint16(at, little), u32 = (at: number) => view.getUint32(at, little);
  const readDirectory = (at: number) => {
    const entries = new Map<number, { type: number; count: number; at: number }>();
    if (!at || at + 2 > tiff.length) return entries;
    for (let i = 0, count = u16(at); i < count && at + 14 + i * 12 <= tiff.length; i++) {
      const entry = at + 2 + i * 12, type = u16(entry + 2), size = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8][type] ?? 1, length = u32(entry + 4);
      const data = size * length <= 4 ? entry + 8 : u32(entry + 8);
      if (data + size * length <= tiff.length) entries.set(u16(entry), { type, count: length, at: data });
    }
    return entries;
  };
  type Directory = ReturnType<typeof readDirectory>;
  const numbers = (directory: Directory, tag: number): number[] | undefined => {
    const entry = directory.get(tag);
    if (!entry) return undefined;
    return Array.from({ length: entry.count }, (_, i) => {
      if (entry.type === 3) return u16(entry.at + i * 2);
      if (entry.type === 4) return u32(entry.at + i * 4);
      if (entry.type === 5) return u32(entry.at + i * 8) / u32(entry.at + i * 8 + 4);
      return tiff[entry.at + i];
    });
  };
  const text = (directory: Directory, tag: number) => { const entry = directory.get(tag); return entry && new TextDecoder().decode(tiff.subarray(entry.at, entry.at + entry.count)).replace(/\0.*$/s, '').trim(); };

  const main = readDirectory(u32(4)), exif = readDirectory(numbers(main, 0x8769)?.[0] ?? 0), gps = readDirectory(numbers(main, 0x8825)?.[0] ?? 0);
  result.orientation = numbers(main, 0x0112)?.[0] || 1;
  result.focal35 = numbers(exif, 0xa405)?.[0] || undefined;
  const [away] = numbers(exif, 0x9206) ?? [], range = numbers(exif, 0xa40c)?.[0];
  // All bits set means infinity, and 0 means unknown. Some cameras only tell macro (1) or close (2).
  if (away > 0) result.subjectDistance = away > 1e6 ? Infinity : away; else if (range === 1 || range === 2) result.subjectDistance = range;
  const taken = text(exif, 0x9003) ?? text(main, 0x0132), zone = text(exif, 0x9011) ?? '', match = taken && /^(\d{4}):(\d\d):(\d\d) (\d\d:\d\d:\d\d)/.exec(taken);
  if (match) {
    result.localTime = `${match[1]}-${match[2]}-${match[3]}T${match[4]}${/^[+-]\d\d:\d\d$/.test(zone) ? zone : ''}`;
    const time = Date.parse(result.localTime + (result.localTime.length === 19 ? 'Z' : ''));
    if (Number.isFinite(time)) result.time = time;
  }
  const degrees = (tag: number) => { const parts = numbers(gps, tag); return parts?.length === 3 ? parts[0] + parts[1] / 60 + parts[2] / 3600 : NaN; };
  const lat = degrees(2) * (text(gps, 1) === 'S' ? -1 : 1), lon = degrees(4) * (text(gps, 3) === 'W' ? -1 : 1);
  if (Number.isFinite(lat) && Number.isFinite(lon) && (lat || lon) && Math.abs(lat) < 85) result.position = { lon, lat };
  const altitude = numbers(gps, 6)?.[0], heading = numbers(gps, 17)?.[0];
  if (altitude !== undefined && Number.isFinite(altitude)) result.altitude = altitude * (numbers(gps, 5)?.[0] === 1 ? -1 : 1);
  if (heading !== undefined && Number.isFinite(heading)) result.heading = heading % 360;
}

function readPanorama(xmp: string, result: PhotoMetadata) {
  const read = (name: string) => { const match = new RegExp(`GPano:${name}(?:="|>)([\\d.]+)`).exec(xmp); return match ? Number(match[1]) : undefined; };
  const fullWidth = read('FullPanoWidthPixels'), fullHeight = read('FullPanoHeightPixels');
  if (!fullWidth || !fullHeight || !/ProjectionType(="|>)equirectangular/.test(xmp)) return;
  const top = 90 - ((read('CroppedAreaTopPixels') ?? 0) / fullHeight) * 180;
  result.panorama = { width: ((read('CroppedAreaImageWidthPixels') ?? fullWidth) / fullWidth) * 360, top, height: ((read('CroppedAreaImageHeightPixels') ?? fullHeight) / fullHeight) * 180 };
}
