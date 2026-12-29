/**
 * SIFT (Lowe 2004) with RootSIFT descriptors: the CPU reference implementation.
 * `sift-gpu.ts` runs the same algorithm in WGSL; keep the two in step.
 */
export const SIGMA0 = 1.6;
export const LEVELS = 3; // scales sampled per octave
export const PEAK_THRESHOLD = 0.0067;
export const EDGE_RATIO = 10;
export const MAX_ORIENTATIONS = 2;

export interface SiftOptions {
  /** Keep at most this many keypoints, largest scale first. */
  maxFeatures: number;
  /** Double the image first. Finds many more features in small pictures. Default: when both sides ≤ 1200 px. */
  upsample?: boolean;
}

export interface RawFeatures {
  count: number;
  keypoints: Float32Array;
  descriptors: Uint8Array;
}

/** Luma in [0, 1]. */
export function toGray(rgba: ArrayLike<number>, n: number): Float32Array {
  const gray = new Float32Array(n);
  for (let i = 0; i < n; i++) gray[i] = (0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]) / 255;
  return gray;
}

export const shouldUpsample = (w: number, h: number, o?: boolean): boolean => o ?? Math.max(w, h) <= 1200;

export function upsample2(src: Float32Array, w: number, h: number): Float32Array {
  const W = w * 2, H = h * 2, out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const fy = Math.max(0, (y + 0.5) / 2 - 0.5), y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), fracY = fy - y0;
    for (let x = 0; x < W; x++) {
      const fx = Math.max(0, (x + 0.5) / 2 - 0.5), x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), fracX = fx - x0;
      out[y * W + x] = (1 - fracY) * ((1 - fracX) * src[y0 * w + x0] + fracX * src[y0 * w + x1]) + fracY * ((1 - fracX) * src[y1 * w + x0] + fracX * src[y1 * w + x1]);
    }
  }
  return out;
}

export function gaussianKernel(sigma: number): Float32Array {
  const radius = Math.max(1, Math.ceil(3.5 * sigma));
  const kernel = new Float32Array(radius + 1); // symmetric: k[0] is the centre
  let sum = 0;
  for (let i = 0; i <= radius; i++) { kernel[i] = Math.exp(-(i * i) / (2 * sigma * sigma)); sum += i ? 2 * kernel[i] : kernel[i]; }
  return kernel.map((weight) => weight / sum);
}

/** Incremental blur that takes level s−1 to level s. */
export const levelBlur = (s: number): number => {
  const a = SIGMA0 * 2 ** ((s - 1) / LEVELS);
  return a * Math.sqrt(2 ** (2 / LEVELS) - 1);
};
export const initialBlur = (up: boolean): number => Math.sqrt(SIGMA0 ** 2 - (up ? 1 : 0.5) ** 2);
export const octaveCount = (w: number, h: number): number => Math.max(1, Math.floor(Math.log2(Math.min(w, h) / 12)) );

function blur(src: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const kernel = gaussianKernel(sigma), radius = kernel.length - 1;
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let sum = kernel[0] * src[row + x];
      if (x >= radius && x < w - radius) for (let i = 1; i <= radius; i++) sum += kernel[i] * (src[row + x - i] + src[row + x + i]);
      else for (let i = 1; i <= radius; i++) sum += kernel[i] * (src[row + Math.max(0, x - i)] + src[row + Math.min(w - 1, x + i)]);
      tmp[row + x] = sum;
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) out[row + x] = kernel[0] * tmp[row + x];
    for (let i = 1; i <= radius; i++) {
      const above = Math.max(0, y - i) * w, below = Math.min(h - 1, y + i) * w, weight = kernel[i];
      for (let x = 0; x < w; x++) out[row + x] += weight * (tmp[above + x] + tmp[below + x]);
    }
  }
  return out;
}

export function sift(gray: Float32Array, w: number, h: number, opt: SiftOptions): RawFeatures {
  const up = shouldUpsample(w, h, opt.upsample);
  let base = up ? upsample2(gray, w, h) : gray;
  let ow = up ? w * 2 : w, oh = up ? h * 2 : h;
  base = blur(base, ow, oh, initialBlur(up));
  const octaves: { w: number; h: number; g: Float32Array[] }[] = [];
  const found: { o: number; x: number; y: number; s: number; scale: number }[] = [];
  const octaveTotal = octaveCount(ow, oh);
  for (let o = 0; o < octaveTotal; o++) {
    const g = [base];
    for (let s = 1; s < LEVELS + 3; s++) g.push(blur(g[s - 1], ow, oh, levelBlur(s)));
    octaves.push({ w: ow, h: oh, g });
    detect(g, ow, oh, (x, y, s) => found.push({ o, x, y, s, scale: SIGMA0 * 2 ** (o + s / LEVELS) }));
    const nw = ow >> 1, nh = oh >> 1, next = new Float32Array(nw * nh);
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) next[y * nw + x] = g[LEVELS][y * 2 * ow + x * 2];
    base = next; ow = nw; oh = nh;
  }
  found.sort((a, b) => b.scale - a.scale);
  found.length = Math.min(found.length, opt.maxFeatures);
  const kp: number[] = [], desc: Uint8Array[] = [];
  for (const candidate of found) {
    const { w: W, h: H, g } = octaves[candidate.o];
    const blurred = g[Math.min(LEVELS + 2, Math.max(0, Math.round(candidate.s)))];
    const sigma = SIGMA0 * 2 ** (candidate.s / LEVELS);
    for (const a of orientations(blurred, W, H, candidate.x, candidate.y, sigma)) {
      const toImage = 2 ** candidate.o / (up ? 2 : 1);
      kp.push(candidate.x * toImage + (up ? 0.25 : 0.5), candidate.y * toImage + (up ? 0.25 : 0.5), sigma * toImage, a);
      desc.push(describe(blurred, W, H, candidate.x, candidate.y, sigma, a));
    }
  }
  const descriptors = new Uint8Array(desc.length * 128);
  desc.forEach((d, i) => descriptors.set(d, i * 128));
  return { count: desc.length, keypoints: Float32Array.from(kp), descriptors };
}

function detect(g: Float32Array[], w: number, h: number, emit: (x: number, y: number, s: number) => void) {
  const D = (s: number, i: number) => g[s + 1][i] - g[s][i];
  const B = 8;
  for (let s = 1; s <= LEVELS; s++) {
    const lo = g[s], hi = g[s + 1];
    for (let y = B; y < h - B; y++) for (let x = B; x < w - B; x++) {
      const i = y * w + x;
      const v = hi[i] - lo[i];
      if (Math.abs(v) < 0.8 * PEAK_THRESHOLD) continue;
      const sg = v > 0 ? 1 : -1, av = v * sg;
      let ext = true;
      for (let ds = 0; ds <= 2 && ext; ds++) {
        const l = ds === 0 ? s : ds === 1 ? s - 1 : s + 1;
        const a = g[l], b = g[l + 1];
        for (let dy = -w; dy <= w && ext; dy += w)
          for (let dx = -1; dx <= 1; dx++) {
            if (l === s && dy === 0 && dx === 0) continue;
            if (sg * (b[i + dy + dx] - a[i + dy + dx]) >= av) { ext = false; break; }
          }
      }
      if (!ext) continue;
      let cx = x, cy = y, cs = s;
      for (let it = 0; it < 5; it++) {
        const c = cy * w + cx;
        const v0 = D(cs, c);
        const gx = (D(cs, c + 1) - D(cs, c - 1)) / 2, gy = (D(cs, c + w) - D(cs, c - w)) / 2, gs = (D(cs + 1, c) - D(cs - 1, c)) / 2;
        const xx = D(cs, c + 1) + D(cs, c - 1) - 2 * v0, yy = D(cs, c + w) + D(cs, c - w) - 2 * v0, ss = D(cs + 1, c) + D(cs - 1, c) - 2 * v0;
        const xy = (D(cs, c + w + 1) - D(cs, c + w - 1) - D(cs, c - w + 1) + D(cs, c - w - 1)) / 4;
        const xs = (D(cs + 1, c + 1) - D(cs + 1, c - 1) - D(cs - 1, c + 1) + D(cs - 1, c - 1)) / 4;
        const ys = (D(cs + 1, c + w) - D(cs + 1, c - w) - D(cs - 1, c + w) + D(cs - 1, c - w)) / 4;
        const c0 = yy * ss - ys * ys, c1 = xs * ys - xy * ss, c2 = xy * ys - xs * yy;
        const det = xx * c0 + xy * c1 + xs * c2;
        if (Math.abs(det) < 1e-20) break;
        const ox = -(gx * c0 + gy * c1 + gs * c2) / det;
        const oy = -(gx * c1 + gy * (xx * ss - xs * xs) + gs * (xs * xy - xx * ys)) / det;
        const os = -(gx * c2 + gy * (xs * xy - xx * ys) + gs * (xx * yy - xy * xy)) / det;
        if (Math.abs(ox) < 0.6 && Math.abs(oy) < 0.6 && Math.abs(os) < 0.6) {
          const val = v0 + 0.5 * (gx * ox + gy * oy + gs * os);
          const tr = xx + yy, de = xx * yy - xy * xy;
          if (Math.abs(val) >= PEAK_THRESHOLD && de > 0 && tr * tr * EDGE_RATIO < (EDGE_RATIO + 1) ** 2 * de) emit(cx + ox, cy + oy, cs + os);
          break;
        }
        if (it === 4) break;
        cx += Math.max(-1, Math.min(1, Math.round(ox)));
        cy += Math.max(-1, Math.min(1, Math.round(oy)));
        cs += Math.max(-1, Math.min(1, Math.round(os)));
        if (cs < 1 || cs > LEVELS || cx < B || cy < B || cx >= w - B || cy >= h - B) break;
      }
    }
  }
}

const TAU = Math.PI * 2;

function orientations(L: Float32Array, w: number, h: number, x: number, y: number, sigma: number): number[] {
  let hist = new Float32Array(36);
  const windowSigma = 1.5 * sigma, radius = Math.round(3 * windowSigma), xi = Math.round(x), yi = Math.round(y);
  for (let j = -radius; j <= radius; j++) for (let i = -radius; i <= radius; i++) {
    const px = xi + i, py = yi + j;
    if (px < 1 || py < 1 || px >= w - 1 || py >= h - 1) continue;
    const center = py * w + px;
    const gx = L[center + 1] - L[center - 1], gy = L[center + w] - L[center - w];
    const ddx = px - x, ddy = py - y;
    const wgt = Math.exp(-(ddx * ddx + ddy * ddy) / (2 * windowSigma * windowSigma));
    let bin = Math.floor((Math.atan2(gy, gx) / TAU + 1) * 36 + 0.5) % 36;
    if (bin < 0) bin += 36;
    hist[bin] += wgt * Math.sqrt(gx * gx + gy * gy);
  }
  for (let k = 0; k < 2; k++) hist = hist.map((v, i) => 0.25 * hist[(i + 35) % 36] + 0.5 * v + 0.25 * hist[(i + 1) % 36]);
  const max = Math.max(...hist);
  if (max <= 0) return [];
  const peaks: { v: number; a: number }[] = [];
  for (let i = 0; i < 36; i++) {
    const left = hist[(i + 35) % 36], center = hist[i], right = hist[(i + 1) % 36];
    if (center >= 0.8 * max && center > left && center > right) peaks.push({ v: center, a: ((i + (0.5 * (left - right)) / (left - 2 * center + right)) / 36) * TAU });
  }
  return peaks.sort((a, bin) => bin.v - a.v).slice(0, MAX_ORIENTATIONS).map((peak) => peak.a);
}

function describe(L: Float32Array, w: number, h: number, x: number, y: number, sigma: number, angle: number): Uint8Array {
  const hist = new Float32Array(128);
  const ca = Math.cos(angle), sa = Math.sin(angle);
  const cellSize = 3 * sigma, radius = Math.round(cellSize * Math.SQRT2 * 2.5), xi = Math.round(x), yi = Math.round(y);
  for (let j = -radius; j <= radius; j++) for (let i = -radius; i <= radius; i++) {
    const px = xi + i, py = yi + j;
    if (px < 1 || py < 1 || px >= w - 1 || py >= h - 1) continue;
    const dx = px - x, dy = py - y;
    const u = (ca * dx + sa * dy) / cellSize, v = (-sa * dx + ca * dy) / cellSize;
    const bx = u + 1.5, by = v + 1.5;
    if (bx <= -1 || by <= -1 || bx >= 4 || by >= 4) continue;
    const center = py * w + px;
    const gx = L[center + 1] - L[center - 1], gy = L[center + w] - L[center - w];
    const magnitude = Math.sqrt(gx * gx + gy * gy) * Math.exp(-(u * u + v * v) / 8);
    let orientation = ((Math.atan2(gy, gx) - angle) / TAU) * 8;
    orientation -= Math.floor(orientation / 8) * 8;
    const x0 = Math.floor(bx), y0 = Math.floor(by), o0 = Math.floor(orientation);
    const fx = bx - x0, fy = by - y0, fo = orientation - o0;
    for (let a = 0; a < 2; a++) {
      const yy = y0 + a;
      if (yy < 0 || yy > 3) continue;
      for (let b = 0; b < 2; b++) {
        const xx = x0 + b;
        if (xx < 0 || xx > 3) continue;
        const weight = magnitude * (a ? fy : 1 - fy) * (b ? fx : 1 - fx), at = (yy * 4 + xx) * 8;
        hist[at + (o0 & 7)] += weight * (1 - fo);
        hist[at + ((o0 + 1) & 7)] += weight * fo;
      }
    }
  }
  let norm = 0;
  for (let i = 0; i < 128; i++) norm += hist[i] * hist[i];
  norm = 0.2 * Math.sqrt(norm);
  let l1 = 0;
  for (let i = 0; i < 128; i++) { hist[i] = Math.min(hist[i], norm); l1 += hist[i]; }
  const out = new Uint8Array(128);
  if (l1 > 0) for (let i = 0; i < 128; i++) out[i] = Math.min(255, Math.floor(512 * Math.sqrt(hist[i] / l1) + 0.5));
  return out;
}
