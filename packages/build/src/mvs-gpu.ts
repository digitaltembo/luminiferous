import { f32, type Gpu, u32 } from './gpu.ts';
import { BEST_VIEWS, MIN_VARIANCE, PATCH_RADIUS, PATCH_STEP, type DepthMap, type StereoJob } from './mvs.ts';

const SIDE = Math.floor((2 * PATCH_RADIUS) / PATCH_STEP) + 1;
const N = SIDE * SIDE;
/** How far each iteration reaches for hypotheses besides the direct neighbours. Odd, to stay on the other colour. */
const REACH = [15, 9, 5, 11, 7, 3];

/**
 * PatchMatch stereo with red-black propagation (after Galliani et al. 2015): pixels of one checkerboard
 * colour update in parallel, reading only the other colour.
 */
const SHADER = /* wgsl */ `
struct Params { w: i32, h: i32, views: i32, color: i32, iter: u32, seed: u32, reach: i32, _p: u32, f: f32, cx: f32, cy: f32, iMin: f32, iMax: f32, _q: f32, _r: f32, _s: f32 }
struct View { r0: vec4f, r1: vec4f, r2: vec4f, size: vec4f }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> views: array<View>;
@group(0) @binding(2) var images: texture_2d_array<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var<storage, read_write> planes: array<vec4f>; // normal, depth
@group(0) @binding(5) var<storage, read_write> costs: array<f32>;

var<private> rngState: u32;
fn rand() -> f32 {
  let s = rngState;
  rngState = s * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return f32(((w >> 22u) ^ w) >> 8u) / 16777216.0;
}
fn rand3() -> vec3f { return vec3f(rand(), rand(), rand()) * 2.0 - 1.0; }
fn seed(c: vec2i) {
  rngState = (u32(c.y * params.w + c.x) * 1973u + params.iter * 9277u + params.seed * 26699u + u32(params.color) * 13u) | 1u;
  _ = rand(); _ = rand();
}

var<private> patch_: array<f32, ${N}>;
var<private> mean: f32;
var<private> vari: f32;
fn loadPatch(c: vec2i) {
  var s = 0.0; var s2 = 0.0; var k = 0;
  let hi = vec2i(params.w - 1, params.h - 1);
  for (var j = -${PATCH_RADIUS}; j <= ${PATCH_RADIUS}; j += ${PATCH_STEP}) { for (var i = -${PATCH_RADIUS}; i <= ${PATCH_RADIUS}; i += ${PATCH_STEP}) {
    let v = textureLoad(images, clamp(c + vec2i(i, j), vec2i(0), hi), 0, 0).r;
    patch_[k] = v; k++; s += v; s2 += v * v;
  } }
  mean = s / ${N}.0; vari = s2 / ${N}.0 - mean * mean;
}
fn ray(c: vec2i) -> vec3f { return vec3f((vec2f(c) + 0.5 - vec2f(params.cx, params.cy)) / params.f, 1.0); }

fn evaluate(c: vec2i, pl: vec4f) -> f32 {
  let k = pl.w * dot(pl.xyz, ray(c));
  let m = vec3f(pl.xy / params.f, pl.z - (pl.x * params.cx + pl.y * params.cy) / params.f) / k;
  let ctr = vec3f(vec2f(c) + 0.5, 1.0);
  let texel = 1.0 / vec2f(textureDimensions(images));
  var best = vec3f(2.0);
  for (var v = 0; v < params.views; v++) {
    let V = views[v];
    let h0 = V.r0.xyz + V.r0.w * m; let h1 = V.r1.xyz + V.r1.w * m; let h2 = V.r2.xyz + V.r2.w * m;
    let q0 = vec3f(dot(h0, ctr), dot(h1, ctr), dot(h2, ctr));
    let dx = vec3f(h0.x, h1.x, h2.x); let dy = vec3f(h0.y, h1.y, h2.y);
    var ok = true;
    for (var e = 0; e < 4; e++) {
      let q = q0 + dx * f32((e & 1) * ${2 * PATCH_RADIUS} - ${PATCH_RADIUS}) + dy * f32((e >> 1) * ${2 * PATCH_RADIUS} - ${PATCH_RADIUS});
      let uv = q.xy / q.z;
      if (!(q.z > 0.0 && all(uv >= vec2f(0.5)) && all(uv <= V.size.xy - 0.5))) { ok = false; }
    }
    if (!ok) { continue; }
    var s = 0.0; var s2 = 0.0; var sr = 0.0; var n = 0;
    for (var j = 0; j < ${SIDE}; j++) {
      var q = q0 + dy * f32(j * ${PATCH_STEP} - ${PATCH_RADIUS}) - dx * ${PATCH_RADIUS}.0;
      for (var i = 0; i < ${SIDE}; i++) {
        let g = textureSampleLevel(images, samp, q.xy / q.z * texel, v + 1, 0.0).r;
        s += g; s2 += g * g; sr += g * patch_[n]; n++;
        q += dx * ${PATCH_STEP}.0;
      }
    }
    let ms = s / ${N}.0; let vs = s2 / ${N}.0 - ms * ms;
    if (vs < 1e-6) { continue; }
    let cost = 1.0 - (sr / ${N}.0 - ms * mean) / sqrt(vs * vari);
    if (cost < best.x) { best = vec3f(cost, best.xy); } else if (cost < best.y) { best = vec3f(best.x, cost, best.y); } else if (cost < best.z) { best.z = cost; }
  }
  let use_ = min(${BEST_VIEWS}, params.views);
  return select(select(best.x, 0.5 * (best.x + best.y), use_ == 2), (best.x + best.y + best.z) / 3.0, use_ == 3);
}

var<private> cur: vec4f;
var<private> curCost: f32;
fn attempt(c: vec2i, pl: vec4f) {
  if (!(pl.w >= 1.0 / params.iMax && pl.w <= 1.0 / params.iMin)) { return; }
  let e = evaluate(c, pl);
  if (e < curCost) { curCost = e; cur = pl; }
}
fn jitter(c: vec2i, n: vec3f, amount: f32) -> vec3f {
  let r = normalize(n + rand3() * amount);
  // Must face the camera, and not edge-on.
  return select(r, n, dot(r, normalize(ray(c))) > -0.15);
}
fn randomDepth() -> f32 { return 1.0 / mix(params.iMin, params.iMax, rand()); }

@compute @workgroup_size(8, 8) fn init(@builtin(global_invocation_id) id: vec3u) {
  let c = vec2i(id.xy);
  if (c.x >= params.w || c.y >= params.h) { return; }
  let i = c.y * params.w + c.x;
  cur = vec4f(0); curCost = 2.0;
  loadPatch(c);
  if (vari < ${MIN_VARIANCE}) { costs[i] = 3.0; planes[i] = cur; return; }
  seed(c);
  for (var k = 0; k < 4; k++) { attempt(c, vec4f(jitter(c, vec3f(0, 0, -1), 0.7), randomDepth())); }
  planes[i] = cur; costs[i] = curCost;
}

fn propagate(c: vec2i, d: vec2i) {
  let n = c + d;
  if (n.x < 0 || n.y < 0 || n.x >= params.w || n.y >= params.h) { return; }
  let o = planes[n.y * params.w + n.x];
  if (o.w <= 0.0) { return; }
  // Depth where this pixel's ray meets the neighbour's plane.
  attempt(c, vec4f(o.xyz, o.w * dot(o.xyz, ray(n)) / dot(o.xyz, ray(c))));
}

@compute @workgroup_size(8, 8) fn sweep(@builtin(global_invocation_id) id: vec3u) {
  let c = vec2i(i32(id.x) * 2 + ((i32(id.y) + params.color) & 1), i32(id.y));
  if (c.x >= params.w || c.y >= params.h) { return; }
  let i = c.y * params.w + c.x;
  curCost = costs[i];
  if (curCost > 2.5) { return; } // untextured
  cur = planes[i];
  loadPatch(c);
  seed(c);
  let r = params.reach;
  propagate(c, vec2i(1, 0)); propagate(c, vec2i(-1, 0)); propagate(c, vec2i(0, 1)); propagate(c, vec2i(0, -1));
  propagate(c, vec2i(r, 0)); propagate(c, vec2i(-r, 0)); propagate(c, vec2i(0, r)); propagate(c, vec2i(0, -r));
  if (cur.w <= 0.0) {
    attempt(c, vec4f(jitter(c, vec3f(0, 0, -1), 0.7), randomDepth()));
  } else {
    let s = exp2(-f32(params.iter) - 1.0); let span = params.iMax - params.iMin;
    attempt(c, vec4f(cur.xyz, 1.0 / (1.0 / cur.w + (rand() * 2.0 - 1.0) * s * 0.2 * span)));
    attempt(c, vec4f(jitter(c, cur.xyz, s), cur.w));
    attempt(c, vec4f(jitter(c, cur.xyz, s * 0.3), 1.0 / (1.0 / cur.w + (rand() * 2.0 - 1.0) * s * 0.01 * span)));
  }
  planes[i] = cur; costs[i] = curCost;
}`;

export async function patchMatchGpu(gpu: Gpu, job: StereoJob): Promise<DepthMap> {
  const { ref, sources } = job, { width: w, height: h } = ref, pixelCount = w * h;
  const all = [ref, ...sources];
  const textureWidth = Math.max(...all.map((i) => i.width)), textureHeight = Math.max(...all.map((i) => i.height));
  const tex = gpu.grayArray(textureWidth, textureHeight, all.length);
  all.forEach((image, layer) => gpu.device.queue.writeTexture({ texture: tex, origin: [0, 0, layer] }, image.gray as Uint8Array<ArrayBuffer>, { bytesPerRow: image.width, rowsPerImage: image.height }, [image.width, image.height]));
  const viewData = new Float32Array(sources.length * 16);
  sources.forEach(({ A, b, width, height }, i) => viewData.set([A[0], A[1], A[2], b[0], A[3], A[4], A[5], b[1], A[6], A[7], A[8], b[2], width, height, 0, 0], i * 16));
  const views = gpu.storage(viewData.byteLength, viewData), planes = gpu.storage(pixelCount * 16), costs = gpu.storage(pixelCount * 4);
  const samp = gpu.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const view = tex.createView({ dimension: '2d-array' });
  const trash: GPUBuffer[] = [views, planes, costs];
  const pass = (entry: 'init' | 'sweep', iter: number, color: number, columns: number) => {
    const uniforms = gpu.uniform([u32(w), u32(h), u32(sources.length), u32(color), u32(iter), u32(job.seed), u32(REACH[iter % REACH.length]), u32(0),
      f32(ref.f), f32(ref.cx), f32(ref.cy), f32(1 / job.maxDepth), f32(1 / job.minDepth), f32(0), f32(0), f32(0)]);
    trash.push(uniforms);
    gpu.compute((encoder) => gpu.dispatch(encoder, gpu.pipeline('patchmatch', SHADER, entry), [uniforms, views, view, samp, planes, costs], Math.ceil(columns / 8), Math.ceil(h / 8)));
  };
  pass('init', 0, 0, w);
  // One submission per half-sweep keeps each GPU job short, so the page and the display stay responsive.
  for (let it = 0; it < job.iterations; it++) for (const color of [0, 1]) pass('sweep', it, color, Math.ceil(w / 2));
  const [planeData, cost] = await Promise.all([gpu.read(planes), gpu.read(costs)]);
  for (const b of trash) b.destroy();
  tex.destroy();
  const packed = new Float32Array(planeData), depth = new Float32Array(pixelCount), normal = new Float32Array(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    normal[i * 3] = packed[i * 4]; normal[i * 3 + 1] = packed[i * 4 + 1]; normal[i * 3 + 2] = packed[i * 4 + 2];
    depth[i] = packed[i * 4 + 3];
  }
  return { width: w, height: h, depth, normal, cost: new Float32Array(cost).slice(0, pixelCount) };
}
