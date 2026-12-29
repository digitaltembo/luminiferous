import { f32, Gpu, u32 } from './gpu.ts';
import {
  EDGE_RATIO, gaussianKernel, initialBlur, levelBlur, LEVELS, MAX_ORIENTATIONS, octaveCount, PEAK_THRESHOLD, shouldUpsample, SIGMA0, upsample2,
  type RawFeatures, type SiftOptions,
} from './sift.ts';

const NL = LEVELS + 3;
const BLUR = /* wgsl */ `
struct Params { w: u32, h: u32, src: u32, dst: u32, radius: i32, vertical: u32, _a: u32, _b: u32, k: array<vec4f, 8> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.w || id.y >= params.h) { return; }
  let c = vec2i(id.xy);
  let hi = vec2i(i32(params.w) - 1, i32(params.h) - 1);
  let d = select(vec2i(1, 0), vec2i(0, 1), params.vertical == 1u);
  let i = id.y * params.w + id.x;
  var s = params.k[0].x * src[params.src + i];
  for (var r = 1; r <= params.radius; r++) {
    let a = max(c - d * r, vec2i(0)); let b = min(c + d * r, hi);
    s += params.k[r / 4][r % 4] * (src[params.src + u32(a.y) * params.w + u32(a.x)] + src[params.src + u32(b.y) * params.w + u32(b.x)]);
  }
  dst[params.dst + i] = s;
}`;

const DOWN = /* wgsl */ `
struct Params { w: u32, h: u32, sw: u32, src: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.w || id.y >= params.h) { return; }
  dst[id.y * params.w + id.x] = src[params.src + id.y * 2u * params.sw + id.x * 2u];
}`;

const MAX_RAW = 1 << 16;
const DETECT = /* wgsl */ `
struct Params { w: i32, h: i32, octave: u32, _p: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> pyramid: array<f32>;
@group(0) @binding(2) var<storage, read_write> count: atomic<u32>;
@group(0) @binding(3) var<storage, read_write> found: array<vec4f>;
const T = ${PEAK_THRESHOLD};
const B = 8;
fn D(x: i32, y: i32, s: i32) -> f32 {
  let n = params.w * params.h; let i = y * params.w + x;
  return pyramid[(s + 1) * n + i] - pyramid[s * n + i];
}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  let x = i32(id.x); let y = i32(id.y);
  if (x < B || y < B || x >= params.w - B || y >= params.h - B) { return; }
  for (var s = 1; s <= ${LEVELS}; s++) {
    let v = D(x, y, s);
    if (abs(v) < 0.8 * T) { continue; }
    let sg = select(-1.0, 1.0, v > 0.0);
    var ext = true;
    for (var k = 0; k < 27 && ext; k++) {
      if (k == 13) { continue; }
      if (sg * D(x + k % 3 - 1, y + (k / 3) % 3 - 1, s + k / 9 - 1) >= sg * v) { ext = false; }
    }
    if (ext) { refine(x, y, s); }
  }
}
fn refine(x: i32, y: i32, s: i32) {
  var c = vec3i(x, y, s);
  for (var it = 0; it < 5; it++) {
    let v0 = D(c.x, c.y, c.z);
    let xp = D(c.x + 1, c.y, c.z); let xm = D(c.x - 1, c.y, c.z);
    let yp = D(c.x, c.y + 1, c.z); let ym = D(c.x, c.y - 1, c.z);
    let sp = D(c.x, c.y, c.z + 1); let sm = D(c.x, c.y, c.z - 1);
    let d = vec3f(xp - xm, yp - ym, sp - sm) * 0.5;
    let xx = xp + xm - 2 * v0; let yy = yp + ym - 2 * v0; let ss = sp + sm - 2 * v0;
    let xy = (D(c.x + 1, c.y + 1, c.z) - D(c.x - 1, c.y + 1, c.z) - D(c.x + 1, c.y - 1, c.z) + D(c.x - 1, c.y - 1, c.z)) / 4;
    let xs = (D(c.x + 1, c.y, c.z + 1) - D(c.x - 1, c.y, c.z + 1) - D(c.x + 1, c.y, c.z - 1) + D(c.x - 1, c.y, c.z - 1)) / 4;
    let ys = (D(c.x, c.y + 1, c.z + 1) - D(c.x, c.y - 1, c.z + 1) - D(c.x, c.y + 1, c.z - 1) + D(c.x, c.y - 1, c.z - 1)) / 4;
    let c0 = yy * ss - ys * ys; let c1 = xs * ys - xy * ss; let c2 = xy * ys - xs * yy; let c3 = xs * xy - xx * ys;
    let det = xx * c0 + xy * c1 + xs * c2;
    if (abs(det) < 1e-20) { return; }
    let o = -vec3f(dot(d, vec3f(c0, c1, c2)), dot(d, vec3f(c1, xx * ss - xs * xs, c3)), dot(d, vec3f(c2, c3, xx * yy - xy * xy))) / det;
    if (all(abs(o) < vec3f(0.6))) {
      let val = v0 + 0.5 * dot(d, o);
      let tr = xx + yy; let de = xx * yy - xy * xy;
      if (abs(val) >= T && de > 0 && tr * tr * ${EDGE_RATIO}.0 < ${(EDGE_RATIO + 1) ** 2}.0 * de) {
        let i = atomicAdd(&count, 1u);
        if (i < ${MAX_RAW}u) { found[i] = vec4f(vec3f(c) + o, f32(params.octave)); }
      }
      return;
    }
    if (it == 4) { return; }
    c += vec3i(clamp(floor(o + 0.5), vec3f(-1), vec3f(1)));
    if (c.z < 1 || c.z > ${LEVELS} || c.x < B || c.y < B || c.x >= params.w - B || c.y >= params.h - B) { return; }
  }
}`;

const SLOT = 34; // valid, angle, 32 packed descriptor words
const DESCRIBE = /* wgsl */ `
struct Params { w: i32, h: i32, first: u32, count: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> pyramid: array<f32>;
@group(0) @binding(2) var<storage, read> kps: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;
const TAU = 6.283185307179586;
fn grad(c: vec2i, base: i32) -> vec2f {
  let i = base + c.y * params.w + c.x;
  return vec2f(pyramid[i + 1] - pyramid[i - 1], pyramid[i + params.w] - pyramid[i - params.w]);
}
fn angleOf(v: vec2f) -> f32 { return select(atan2(v.y, v.x), 0.0, v.x == 0.0 && v.y == 0.0); }
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.count) { return; }
  let slot = params.first + id.x;
  let kp = kps[slot];
  let pos = kp.xy;
  let base = clamp(i32(floor(kp.z + 0.5)), 0, ${NL - 1}) * params.w * params.h;
  let sigma = ${SIGMA0} * exp2(kp.z / ${LEVELS}.0);
  let ci = vec2i(floor(pos + 0.5));
  let hi = vec2i(params.w - 1, params.h - 1);
  var h: array<f32, 36>;
  let sw = 1.5 * sigma;
  let r = i32(floor(3.0 * sw + 0.5));
  for (var j = -r; j <= r; j++) { for (var i = -r; i <= r; i++) {
    let c = ci + vec2i(i, j);
    if (any(c < vec2i(1)) || any(c >= hi)) { continue; }
    let gr = grad(c, base); let d = vec2f(c) - pos;
    let b = u32(floor((angleOf(gr) / TAU + 1.0) * 36.0 + 0.5)) % 36u;
    h[b] += exp(-dot(d, d) / (2.0 * sw * sw)) * length(gr);
  } }
  for (var k = 0; k < 2; k++) {
    var t = h;
    for (var i = 0u; i < 36u; i++) { h[i] = 0.25 * t[(i + 35u) % 36u] + 0.5 * t[i] + 0.25 * t[(i + 1u) % 36u]; }
  }
  var top = 0.0;
  for (var i = 0u; i < 36u; i++) { top = max(top, h[i]); }
  if (top <= 0.0) { return; }
  var used = -1;
  for (var n = 0u; n < ${MAX_ORIENTATIONS}u; n++) {
    var best = 0.0; var bi = -1;
    for (var i = 0; i < 36; i++) {
      let v = h[i];
      if (i != used && v >= 0.8 * top && v > best && v > h[(i + 35) % 36] && v > h[(i + 1) % 36]) { best = v; bi = i; }
    }
    if (bi < 0) { return; }
    used = bi;
    let l = h[(bi + 35) % 36]; let q = h[(bi + 1) % 36];
    describe(pos, ci, hi, base, sigma, (f32(bi) + 0.5 * (l - q) / (l - 2.0 * best + q)) / 36.0 * TAU, (slot * ${MAX_ORIENTATIONS}u + n) * ${SLOT}u);
  }
}
fn describe(pos: vec2f, ci: vec2i, hi: vec2i, base: i32, sigma: f32, angle: f32, at: u32) {
  var h: array<f32, 128>;
  let ca = cos(angle); let sa = sin(angle);
  let hw = 3.0 * sigma;
  let r = i32(floor(hw * 1.4142135 * 2.5 + 0.5));
  for (var j = -r; j <= r; j++) { for (var i = -r; i <= r; i++) {
    let c = ci + vec2i(i, j);
    if (any(c < vec2i(1)) || any(c >= hi)) { continue; }
    let d = vec2f(c) - pos;
    let uv = vec2f(ca * d.x + sa * d.y, ca * d.y - sa * d.x) / hw;
    let b = uv + 1.5;
    if (any(b <= vec2f(-1)) || any(b >= vec2f(4))) { continue; }
    let gr = grad(c, base);
    let m = length(gr) * exp(-dot(uv, uv) / 8.0);
    let o = fract((angleOf(gr) - angle) / TAU) * 8.0;
    let b0 = vec2i(floor(b)); let fb = b - floor(b);
    let o0 = u32(floor(o)); let fo = o - floor(o);
    for (var k = 0; k < 4; k++) {
      let cell = b0 + vec2i(k & 1, k >> 1);
      if (any(cell < vec2i(0)) || any(cell > vec2i(3))) { continue; }
      let w = m * select(1.0 - fb.x, fb.x, (k & 1) == 1) * select(1.0 - fb.y, fb.y, (k >> 1) == 1);
      let e = u32(cell.y * 4 + cell.x) * 8u;
      h[e + (o0 & 7u)] += w * (1.0 - fo);
      h[e + ((o0 + 1u) & 7u)] += w * fo;
    }
  } }
  var n = 0.0;
  for (var i = 0; i < 128; i++) { n += h[i] * h[i]; }
  n = 0.2 * sqrt(n);
  var l1 = 0.0;
  for (var i = 0; i < 128; i++) { h[i] = min(h[i], n); l1 += h[i]; }
  if (l1 <= 0.0) { return; }
  out[at] = 1u;
  out[at + 1u] = bitcast<u32>(angle);
  for (var i = 0u; i < 32u; i++) {
    var word = 0u;
    for (var k = 0u; k < 4u; k++) { word |= u32(min(255.0, floor(512.0 * sqrt(h[i * 4u + k] / l1) + 0.5))) << (8u * k); }
    out[at + 2u + i] = word;
  }
}`;

export async function siftGpu(gpu: Gpu, gray: Float32Array, w: number, h: number, opt: SiftOptions): Promise<RawFeatures> {
  const limit = gpu.device.limits.maxStorageBufferBindingSize;
  const up = shouldUpsample(w, h, opt.upsample) && w * h * 4 * NL * 4 <= limit;
  const W = up ? w * 2 : w, H = up ? h * 2 : h;
  const trash: (GPUBuffer)[] = [];
  const keep = <T extends GPUBuffer>(b: T): T => { trash.push(b); return b; };
  try {
    const octaves: { w: number; h: number; buf: GPUBuffer }[] = [];
    for (let o = 0, ow = W, oh = H; o < octaveCount(W, H); o++, ow >>= 1, oh >>= 1)
      octaves.push({ w: ow, h: oh, buf: keep(gpu.storage(ow * oh * 4 * NL)) });
    const input = keep(gpu.storage(W * H * 4, up ? upsample2(gray, w, h) : gray));
    const tmp = keep(gpu.storage(W * H * 4));
    const count = keep(gpu.storage(16)), found = keep(gpu.storage(MAX_RAW * 16));
    const blurPipeline = gpu.pipeline('sift-blur', BLUR), downPipeline = gpu.pipeline('sift-down', DOWN), detectPipeline = gpu.pipeline('sift-detect', DETECT);

    gpu.compute((pass) => {
      const blur = (src: GPUBuffer, srcOffset: number, dst: GPUBuffer, dstOffset: number, ow: number, oh: number, sigma: number) => {
        const k = gaussianKernel(sigma);
        const ks = Array.from({ length: 32 }, (_, i) => f32(k[i] ?? 0));
        const uni = (s: number, d: number, vertical: number) =>
          keep(gpu.uniform([u32(ow), u32(oh), u32(s), u32(d), u32(k.length - 1), u32(vertical), u32(0), u32(0), ...ks]));
        const groupsX = Math.ceil(ow / 16), groupsY = Math.ceil(oh / 16);
        gpu.dispatch(pass, blurPipeline, [uni(srcOffset, 0, 0), src, tmp], groupsX, groupsY);
        gpu.dispatch(pass, blurPipeline, [uni(0, dstOffset, 1), tmp, dst], groupsX, groupsY);
      };
      octaves.forEach((octave, o) => {
        const n = octave.w * octave.h, groupsX = Math.ceil(octave.w / 16), groupsY = Math.ceil(octave.h / 16);
        if (o === 0) blur(input, 0, octave.buf, 0, octave.w, octave.h, initialBlur(up));
        else {
          const prev = octaves[o - 1];
          gpu.dispatch(pass, downPipeline, [keep(gpu.uniform([u32(octave.w), u32(octave.h), u32(prev.w), u32(LEVELS * prev.w * prev.h)])), prev.buf, octave.buf], groupsX, groupsY);
        }
        // Source and destination levels share a buffer, so every blur goes through `tmp`.
        for (let s = 1; s < NL; s++) blur(octave.buf, (s - 1) * n, octave.buf, s * n, octave.w, octave.h, levelBlur(s));
        gpu.dispatch(pass, detectPipeline, [keep(gpu.uniform([u32(octave.w), u32(octave.h), u32(o), u32(0)])), octave.buf, count, found], groupsX, groupsY);
      });
    });
    const rawCount = Math.min(MAX_RAW, new Uint32Array(await gpu.read(count, 4))[0]);
    if (rawCount === 0) return { count: 0, keypoints: new Float32Array(0), descriptors: new Uint8Array(0) };
    const raw = new Float32Array(await gpu.read(found, rawCount * 16));
    const scale = (i: number) => raw[i * 4 + 3] + raw[i * 4 + 2] / LEVELS;
    // Break ties by position: append order on the GPU is not deterministic.
    const order = Array.from({ length: rawCount }, (_, i) => i)
      .sort((a, b) => scale(b) - scale(a) || raw[a * 4] - raw[b * 4] || raw[a * 4 + 1] - raw[b * 4 + 1])
      .slice(0, opt.maxFeatures);
    // Group by octave for dispatch, remembering each keypoint's rank.
    const byOct = order.map((r, rank) => ({ r, rank })).sort((a, b) => raw[a.r * 4 + 3] - raw[b.r * 4 + 3] || a.rank - b.rank);
    const kps = new Float32Array(byOct.length * 4);
    byOct.forEach((entry, i) => kps.set(raw.subarray(entry.r * 4, entry.r * 4 + 4), i * 4));
    const kpBuf = keep(gpu.storage(kps.byteLength, kps));
    const out = keep(gpu.storage(byOct.length * MAX_ORIENTATIONS * SLOT * 4));
    const describePipeline = gpu.pipeline('sift-describe', DESCRIBE);
    gpu.compute((pass) => {
      let first = 0;
      octaves.forEach((octave, o) => {
        let n = 0;
        while (first + n < byOct.length && kps[(first + n) * 4 + 3] === o) n++;
        if (n) gpu.dispatch(pass, describePipeline, [keep(gpu.uniform([u32(octave.w), u32(octave.h), u32(first), u32(n)])), octave.buf, kpBuf, out], Math.ceil(n / 8));
        first += n;
      });
    });
    const res = await gpu.read(out);
    const words = new Uint32Array(res), floats = new Float32Array(res), bytes = new Uint8Array(res);
    const slots: { rank: number; i: number; slot: number }[] = [];
    byOct.forEach((entry, i) => {
      for (let n = 0; n < MAX_ORIENTATIONS; n++) {
        const slot = (i * MAX_ORIENTATIONS + n) * SLOT;
        if (words[slot]) slots.push({ rank: entry.rank * MAX_ORIENTATIONS + n, i, slot });
      }
    });
    slots.sort((a, b) => a.rank - b.rank);
    const keypoints = new Float32Array(slots.length * 4), descriptors = new Uint8Array(slots.length * 128);
    slots.forEach(({ i, slot }, n) => {
      const k = 2 ** kps[i * 4 + 3] / (up ? 2 : 1), c = up ? 0.25 : 0.5;
      keypoints.set([kps[i * 4] * k + c, kps[i * 4 + 1] * k + c, SIGMA0 * 2 ** (kps[i * 4 + 2] / LEVELS) * k, floats[slot + 1]], n * 4);
      descriptors.set(bytes.subarray((slot + 2) * 4, (slot + SLOT) * 4), n * 128);
    });
    return { count: slots.length, keypoints, descriptors };
  } finally {
    for (const b of trash) b.destroy();
  }
}
