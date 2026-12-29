import { execFileSync } from 'node:child_process';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import type { DecodedPhoto } from '../packages/build/src/types.ts';

/** Decode an image with ffmpeg, scaled so its longer side is at most `maxSize`. */
export function decode(path: string, maxSize = 1600): DecodedPhoto {
  const probe = execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', path]).toString().trim().split(',').map(Number);
  const s = Math.min(1, maxSize / Math.max(probe[0], probe[1]));
  const width = Math.round(probe[0] * s), height = Math.round(probe[1] * s);
  const rgba = execFileSync('ffmpeg', ['-v', 'error', '-i', path, '-vf', `scale=${width}:${height}:flags=area`, '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], { maxBuffer: 1 << 28 });
  return { name: path.split('/').pop()!, width, height, rgba: new Uint8Array(rgba) };
}

export const listImages = (dir: string) => readdirSync(dir).filter((f) => /\.(jpe?g|png)$/i.test(f)).sort().map((f) => join(dir, f));

export interface TruthPose { name: string; R: number[]; C: number[]; f: number; width?: number }

/** Middlebury `*_par.txt`. */
export function middlebury(file: string): TruthPose[] {
  return readFileSync(file, 'utf8').trim().split('\n').slice(1).map((l) => {
    const [name, ...v] = l.trim().split(/\s+/);
    const n = v.map(Number), R = n.slice(9, 18), t = n.slice(18, 21);
    return { name, R, C: [0, 1, 2].map((k) => -(R[k] * t[0] + R[3 + k] * t[1] + R[6 + k] * t[2])), f: n[0] };
  });
}

/** Strecha `*.camera`: K, distortion, camera-to-world rotation, centre, size. */
export function strecha(dir: string): TruthPose[] {
  return readdirSync(dir).sort().map((file) => {
    const n = readFileSync(join(dir, file), 'utf8').trim().split(/\s+/).map(Number);
    const r = n.slice(12, 21);
    return { name: file.replace('.camera', ''), R: [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]], C: n.slice(21, 24), f: n[0], width: n[24] };
  });
}
