/**
 * Reconstruct a folder of images and, when ground truth is given, score the camera poses.
 *   node bench/run.ts <image dir> [--truth <file or dir>] [--dense] [--cpu] [--size 1600] [--focal px] [--out dir]
 */
import { existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { create, globals } from 'webgpu';
import { cameraCenter } from '../packages/build/src/camera.ts';
import { parseExif } from '../packages/build/src/exif.ts';
import { mul3, svd3, transpose3 } from '../packages/build/src/math.ts';
import { reconstruct } from '../packages/build/src/pipeline.ts';
import type { Reconstruction } from '../packages/build/src/types.ts';
import { decode, listImages, middlebury, strecha, type TruthPose } from './load.ts';
import { readFileSync } from 'node:fs';

const { values: o, positionals } = parseArgs({ allowPositionals: true, options: {
  truth: { type: 'string' }, dense: { type: 'boolean' }, cpu: { type: 'boolean' }, size: { type: 'string', default: '1600' },
  focal: { type: 'string' }, out: { type: 'string' }, limit: { type: 'string' }, exif: { type: 'boolean' }, 'dense-size': { type: 'string' },
} });
Object.assign(globalThis, globals);
let api: GPU | undefined = o.cpu ? undefined : (create([]) as unknown as GPU);

const files = listImages(positionals[0]).slice(0, o.limit ? +o.limit : undefined);
const photos = files.map((p) => {
  const d = decode(p, +o.size!);
  const probe = o.exif ? parseExif(readFileSync(p)) : null;
  const long = probe && Math.max(d.width, d.height);
  const focal = probe && long ? probe.focalPixels(d.width, d.height) : undefined;
  return { ...d, focal: o.focal ? +o.focal : focal };
});
console.log(`${photos.length} photos at ${photos[0].width}×${photos[0].height}`);
const t0 = performance.now();
const res = await reconstruct(photos, { gpu: api ?? false, workers: 0, dense: o.dense ? { maxSize: o['dense-size'] ? +o['dense-size'] : undefined } : false });
console.log(`total ${((performance.now() - t0) / 1000).toFixed(1)}s`, Object.fromEntries(Object.entries(res.timings).map(([k, v]) => [k, +(v / 1000).toFixed(2)])), res.gpu ? 'WebGPU' : 'CPU');
console.log(`models: ${res.reconstructions.map((r) => r.photos.length).join(', ') || 'none'}; unregistered: ${res.unregistered.length}`);
const best = res.reconstructions[0];
if (best) {
  console.log(`sparse ${best.sparse.count} points, reprojection error ${best.meanReprojectionError.toFixed(3)} px, dense ${best.dense?.count ?? '-'}`);
  for (const c of best.cameras) console.log(`camera f=${c.f.toFixed(1)} k1=${c.k1.toFixed(4)} k2=${c.k2.toFixed(4)}`);
  if (o.truth) score(best, statSync(o.truth).isDirectory() ? strecha(o.truth) : middlebury(o.truth));
  if (o.out && existsSync(new URL('../packages/build/src/export.ts', import.meta.url))) {
    const { toPly, toLum } = await import('../packages/build/src/export.ts');
    mkdirSync(o.out, { recursive: true });
    writeFileSync(join(o.out, 'sparse.ply'), toPly(best.sparse));
    if (best.dense) writeFileSync(join(o.out, 'dense.ply'), toPly(best.dense));
    for (const p of best.photos) { const f = files[p.index]; p.image = { mime: f.endsWith('png') ? 'image/png' : 'image/jpeg', bytes: readFileSync(f) }; }
    writeFileSync(join(o.out, 'scene.lum'), toLum(best));
  }
}
api = undefined;
process.exit(0);

function score(rec: Reconstruction, truth: TruthPose[]) {
  const both = rec.photos.flatMap((p) => { const t = truth.find((q) => q.name === p.name); return t ? [{ R: p.pose.R, C: cameraCenter(p.pose), t }] : []; });
  // Relative rotation error over all pairs: independent of the choice of world frame.
  const rot: number[] = [];
  for (let i = 0; i < both.length; i++) for (let j = i + 1; j < both.length; j++) {
    const a = mul3(both[j].R, transpose3(both[i].R)), b = mul3(both[j].t.R, transpose3(both[i].t.R)), d = mul3(a, transpose3(b));
    rot.push((Math.acos(Math.min(1, (d[0] + d[4] + d[8] - 1) / 2)) * 180) / Math.PI);
  }
  rot.sort((a, b) => a - b);
  // Similarity-align centres (Umeyama), then report the residual relative to the extent of the camera path.
  const mean = (g: (b: (typeof both)[0]) => ArrayLike<number>) => [0, 1, 2].map((k) => both.reduce((s, b) => s + g(b)[k], 0) / both.length);
  const ma = mean((b) => b.C), mb = mean((b) => b.t.C);
  const H = new Float64Array(9);
  let va = 0;
  for (const b of both) for (let r = 0; r < 3; r++) { va += (b.C[r] - ma[r]) ** 2; for (let c = 0; c < 3; c++) H[r * 3 + c] += (b.t.C[r] - mb[r]) * (b.C[c] - ma[c]); }
  const { U, s, V } = svd3(H);
  const R = mul3(U, transpose3(V)), k = (s[0] + s[1] + s[2]) / va;
  const err = both.map((b) => Math.hypot(...[0, 1, 2].map((r) => k * (R[r * 3] * (b.C[0] - ma[0]) + R[r * 3 + 1] * (b.C[1] - ma[1]) + R[r * 3 + 2] * (b.C[2] - ma[2])) + mb[r] - b.t.C[r])));
  let extent = 0;
  for (const a of both) for (const b of both) extent = Math.max(extent, Math.hypot(a.t.C[0] - b.t.C[0], a.t.C[1] - b.t.C[1], a.t.C[2] - b.t.C[2]));
  const rms = Math.sqrt(err.reduce((q, e) => q + e * e, 0) / err.length);
  console.log(`vs truth (${both.length} cameras): rotation median ${rot[rot.length >> 1].toFixed(3)}° max ${rot[rot.length - 1].toFixed(3)}°; centre RMS ${rms.toFixed(5)} = ${((100 * rms) / extent).toFixed(3)}% of path extent`);
  console.log(`true focal ${(truth[0].f * (truth[0].width ? photos[0].width / truth[0].width : 1)).toFixed(1)}`);
}
