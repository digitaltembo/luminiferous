import { bundleAdjust } from './bundle.ts';
import { cameraCenter, project, unproject } from './camera.ts';
import { choleskySolve, dot3, eigSym, mul3, mulVec3, normalize3, percentile, rng, transpose3 } from './math.ts';
import { ransacPose, refinePose } from './pnp.ts';
import { buildTracks } from './tracks.ts';
import { focalResidual, poseFromE, ransacE, triangulateTwo } from './twoview.ts';
import type { Camera, PairMatches, Pose, Reconstruction, RegisteredPhoto } from './types.ts';

export interface SfmPhoto {
  name: string;
  width: number;
  height: number;
  focal?: number;
  cameraKey?: string;
  /** x, y, scale, angle per feature. */
  keypoints: Float32Array;
  colors: Uint8Array;
}

export interface SfmOptions {
  /** Reprojection error, in pixels, above which an observation is dropped. */
  maxError?: number;
  /** Points seen under a smaller angle (degrees) than this are too uncertain to keep. */
  minAngle?: number;
  /** Matches with known points needed to register a photo. */
  minPoseInliers?: number;
  /** Disconnected groups smaller than this are discarded. */
  minModelSize?: number;
  /** Optimise focal length and radial distortion. */
  refineIntrinsics?: boolean;
  onProgress?(registered: number, total: number): void;
  /** Called with the partial model as it grows. */
  onModel?(partial: Reconstruction): void;
}

const DEG = Math.PI / 180;

/** Photos with one key and size share a camera; a missing focal length is estimated from the pairs' F matrices. */
export function assignCameras(photos: SfmPhoto[], pairs: PairMatches[]): { cameras: Camera[]; cameraOf: number[]; known: boolean[] } {
  const keys = new Map<string, number>();
  const cameras: Camera[] = [], known: boolean[] = [];
  const cameraOf = photos.map((photo) => {
    // A focal length without a key still separates zoom settings.
    const key = `${photo.cameraKey ?? ''}|${photo.width}x${photo.height}|${photo.focal ? photo.focal.toFixed(1) : ''}`;
    let cameraIndex = keys.get(key);
    if (cameraIndex === undefined) {
      cameraIndex = cameras.length;
      keys.set(key, cameraIndex);
      cameras.push({ width: photo.width, height: photo.height, f: photo.focal ?? 1.2 * Math.max(photo.width, photo.height), cx: photo.width / 2, cy: photo.height / 2, k1: 0, k2: 0 });
      known.push(photo.focal !== undefined);
    }
    return cameraIndex;
  });
  cameras.forEach((camera, index) => {
    if (known[index]) return;
    const own = pairs.filter((pair) => cameraOf[pair.a] === index && cameraOf[pair.b] === index && pair.matches.length >= 60).sort((a, b) => b.matches.length - a.matches.length).slice(0, 200);
    if (own.length < 3) return;
    let best = Infinity, bestF = camera.f;
    const size = Math.max(camera.width, camera.height);
    for (let step = 0; step <= 60; step++) {
      const focal = size * 0.4 * 10 ** (step / 60);
      let residual = 0;
      for (const pair of own) residual += Math.min(0.15, focalResidual(pair.F, focal, [camera.cx, camera.cy], focal, [camera.cx, camera.cy]));
      if (residual < best) { best = residual; bestF = focal; }
      // A minimum at either end of the range means the pairs do not constrain the focal length.
      if (step === 60 && bestF === focal) return;
    }
    if (bestF > size * 0.41) camera.f = bestF;
  });
  return { cameras, cameraOf, known };
}

class Mapper {
  photos: SfmPhoto[];
  cameras: Camera[];
  cameraOf: number[];
  focalKnown: boolean[];
  pairs: PairMatches[];
  opt: Required<Omit<SfmOptions, 'onProgress' | 'onModel'>>;
  tracks: Uint32Array[];
  trackOf: Int32Array[];
  X: Float64Array;
  has: Uint8Array;
  /** Per track: which observations currently support the point. */
  active: Uint8Array[];
  poses: (Pose | null)[];
  order: number[] = [];
  private q = [0, 0];

  constructor(photos: SfmPhoto[], pairs: PairMatches[], opt: SfmOptions) {
    this.photos = photos;
    this.pairs = pairs;
    this.opt = {
      maxError: opt.maxError ?? 4, minAngle: opt.minAngle ?? 1.5, minPoseInliers: opt.minPoseInliers ?? 20,
      minModelSize: opt.minModelSize ?? 3, refineIntrinsics: opt.refineIntrinsics ?? true,
    };
    const assigned = assignCameras(photos, pairs);
    this.cameras = assigned.cameras;
    this.cameraOf = assigned.cameraOf;
    this.focalKnown = assigned.known;
    this.tracks = buildTracks(pairs, photos.map((photo) => photo.keypoints.length / 4)).obs;
    this.trackOf = photos.map((photo) => new Int32Array(photo.keypoints.length / 4).fill(-1));
    this.tracks.forEach((track, trackIndex) => { for (let k = 0; k < track.length; k += 2) this.trackOf[track[k]][track[k + 1]] = trackIndex; });
    this.X = new Float64Array(this.tracks.length * 3);
    this.has = new Uint8Array(this.tracks.length);
    this.active = this.tracks.map((track) => new Uint8Array(track.length / 2));
    this.poses = photos.map(() => null);
  }

  reset() {
    this.has.fill(0);
    this.active.forEach((a) => a.fill(0));
    this.poses.fill(null);
    this.order = [];
  }

  cam(photo: number) { return this.cameras[this.cameraOf[photo]]; }

  /** Squared reprojection error of track t in photo i (Infinity behind the camera). */
  private err2(photo: number, feature: number, X: ArrayLike<number>, offset: number): number {
    if (project(this.cam(photo), this.poses[photo]!, X, offset, this.q) <= 1e-9) return Infinity;
    const keypoints = this.photos[photo].keypoints;
    return (this.q[0] - keypoints[feature * 4]) ** 2 + (this.q[1] - keypoints[feature * 4 + 1]) ** 2;
  }

  /** Try the most promising pairs and start from the one with many well-conditioned points. */
  initialize(allowed: (i: number) => boolean, tried: Set<string>): boolean {
    const candidates = this.pairs.filter((pair) => allowed(pair.a) && allowed(pair.b) && !tried.has(`${pair.a}-${pair.b}`))
      .sort((a, b) => b.matches.length - a.matches.length).slice(0, 50);
    let best: { score: number; pair: PairMatches; pose: Pose } | null = null;
    const normalized = [0, 0];
    for (const pair of candidates) {
      if (best && pair.matches.length / 2 < best.score) break;
      const matchCount = pair.matches.length / 2;
      const corr = new Float64Array(matchCount * 4);
      const cameraA = this.cam(pair.a), cameraB = this.cam(pair.b), keypointsA = this.photos[pair.a].keypoints, keypointsB = this.photos[pair.b].keypoints;
      for (let i = 0; i < matchCount; i++) {
        const offsetA = pair.matches[i * 2] * 4, offsetB = pair.matches[i * 2 + 1] * 4;
        unproject(cameraA, keypointsA[offsetA], keypointsA[offsetA + 1], normalized); corr[i * 4] = normalized[0]; corr[i * 4 + 1] = normalized[1];
        unproject(cameraB, keypointsB[offsetB], keypointsB[offsetB + 1], normalized); corr[i * 4 + 2] = normalized[0]; corr[i * 4 + 3] = normalized[1];
      }
      const essential = ransacE(corr, 2 / Math.min(cameraA.f, cameraB.f), 500);
      if (!essential || essential.inliers.length < 30) continue;
      const { pose, good } = poseFromE(essential.model, corr, essential.inliers);
      const centerB = cameraCenter(pose);
      const angles: number[] = [];
      for (const i of essential.inliers) {
        const point = triangulateTwo(pose, corr[i * 4], corr[i * 4 + 1], corr[i * 4 + 2], corr[i * 4 + 3]);
        if (point[3] > 0) angles.push(angleAt(point, [0, 0, 0], centerB));
      }
      const medianAngle = percentile(angles, 0.5) / DEG;
      if (!(medianAngle > 2)) continue;
      const score = good * Math.min(1, medianAngle / 12);
      if (!best || score > best.score) best = { score, pair, pose };
    }
    if (!best) return false;
    const { a, b } = best.pair;
    tried.add(`${a}-${b}`);
    this.poses[a] = { R: Float64Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1), t: new Float64Array(3) };
    this.poses[b] = best.pose;
    this.order = [a, b];
    this.triangulate([a, b]);
    this.adjust(null, false);
    this.filter();
    return this.countPoints(a) >= 25;
  }

  countPoints(photo: number): number {
    let count = 0;
    for (const track of this.trackOf[photo]) if (track >= 0 && this.has[track]) count++;
    return count;
  }

  /** Visible points, weighted by how evenly they cover the picture (Schönberger & Frahm 2016). */
  private visibility(photo: number): { count: number; score: number } {
    const picture = this.photos[photo];
    const grids = [2, 4, 8].map((side) => ({ side, seen: new Uint8Array(side * side) }));
    let count = 0, score = 0;
    for (let feature = 0; feature < this.trackOf[photo].length; feature++) {
      const track = this.trackOf[photo][feature];
      if (track < 0 || !this.has[track]) continue;
      count++;
      for (const { side, seen } of grids) {
        const cell = Math.min(side - 1, Math.floor((picture.keypoints[feature * 4] / picture.width) * side)) + side * Math.min(side - 1, Math.floor((picture.keypoints[feature * 4 + 1] / picture.height) * side));
        if (!seen[cell]) { seen[cell] = 1; score += side * side; }
      }
    }
    return { count, score };
  }

  nextPhotos(allowed: (photo: number) => boolean): number[] {
    return this.photos.map((_, photo) => photo).filter((photo) => !this.poses[photo] && allowed(photo))
      .map((photo) => ({ photo, ...this.visibility(photo) })).filter((candidate) => candidate.count >= this.opt.minPoseInliers)
      .sort((a, b) => b.score - a.score || b.count - a.count).map((candidate) => candidate.photo);
  }

  register(photo: number): boolean {
    const features: number[] = [];
    for (let feature = 0; feature < this.trackOf[photo].length; feature++) { const track = this.trackOf[photo][feature]; if (track >= 0 && this.has[track]) features.push(feature); }
    const count = features.length, points = new Float64Array(count * 3), pixels = new Float64Array(count * 2), normalized = new Float64Array(count * 2), scratch = [0, 0];
    const keypoints = this.photos[photo].keypoints;
    features.forEach((feature, j) => {
      points.set(this.X.subarray(this.trackOf[photo][feature] * 3, this.trackOf[photo][feature] * 3 + 3), j * 3);
      pixels[j * 2] = keypoints[feature * 4]; pixels[j * 2 + 1] = keypoints[feature * 4 + 1];
    });
    const cam = this.cam(photo);
    const threshold = this.opt.maxError * 2;
    const attempt = (camera: Camera, iters: number) => {
      for (let j = 0; j < count; j++) { unproject(camera, pixels[j * 2], pixels[j * 2 + 1], scratch); normalized[j * 2] = scratch[0]; normalized[j * 2 + 1] = scratch[1]; }
      return ransacPose(points, normalized, threshold / camera.f, iters);
    };
    // First photo from a camera of unknown focal length: let the 2D-3D matches choose it.
    const fresh = !this.focalKnown[this.cameraOf[photo]] && !this.order.some((other) => this.cameraOf[other] === this.cameraOf[photo]);
    if (fresh) {
      let best = { count: attempt(cam, 500)?.inliers.length ?? 0, focal: cam.f };
      for (let step = 0; step < 16; step++) {
        const focal = Math.max(cam.width, cam.height) * 0.5 * 6 ** (step / 15);
        const inlierCount = attempt({ ...cam, f: focal }, 300)?.inliers.length ?? 0;
        if (inlierCount > best.count * 1.05) best = { count: inlierCount, focal };
      }
      cam.f = best.focal;
    }
    const result = attempt(cam, 3000);
    if (!result || result.inliers.length < this.opt.minPoseInliers || result.inliers.length < 0.25 * count) return false;
    this.poses[photo] = refinePose(cam, result.pose, points, pixels, result.inliers);
    this.order.push(photo);
    const errorLimit = this.opt.maxError ** 2;
    let supported = 0;
    for (const feature of features) {
      const track = this.trackOf[photo][feature];
      if (this.err2(photo, feature, this.X, track * 3) < errorLimit) { this.setActive(track, photo, 1); supported++; }
    }
    if (supported < this.opt.minPoseInliers * 0.75) { this.unregister(photo); return false; }
    return true;
  }

  unregister(photo: number) {
    for (const track of this.trackOf[photo]) if (track >= 0) this.setActive(track, photo, 0);
    this.poses[photo] = null;
    this.order = this.order.filter((other) => other !== photo);
  }

  private setActive(track: number, photo: number, value: 0 | 1) {
    const obs = this.tracks[track];
    for (let k = 0; k < obs.length; k += 2) if (obs[k] === photo) this.active[track][k / 2] = value;
  }

  /** Create missing points and extend existing ones, for tracks seen by the given photos (or all). */
  triangulate(photos?: number[]) {
    const todo = new Set<number>();
    if (photos) for (const photo of photos) for (const track of this.trackOf[photo]) { if (track >= 0) todo.add(track); }
    const errorLimit = this.opt.maxError ** 2;
    const each = (track: number) => {
      const obs = this.tracks[track], active = this.active[track];
      if (this.has[track]) {
        for (let k = 0; k < active.length; k++)
          if (!active[k] && this.poses[obs[k * 2]] && this.err2(obs[k * 2], obs[k * 2 + 1], this.X, track * 3) < errorLimit) active[k] = 1;
        return;
      }
      this.triangulateTrack(track);
    };
    if (photos) todo.forEach(each); else for (let track = 0; track < this.tracks.length; track++) each(track);
  }

  private triangulateTrack(track: number) {
    const obs = this.tracks[track];
    const views: { slot: number; photo: number; C: Float64Array; direction: Float64Array }[] = [];
    const normalized = [0, 0];
    for (let k = 0; k < obs.length; k += 2) {
      const photo = obs[k], pose = this.poses[photo];
      if (!pose) continue;
      const keypoints = this.photos[photo].keypoints, offset = obs[k + 1] * 4;
      unproject(this.cam(photo), keypoints[offset], keypoints[offset + 1], normalized);
      views.push({ slot: k / 2, photo, C: cameraCenter(pose), direction: normalize3(mulVec3(transpose3(pose.R), [normalized[0], normalized[1], 1])) });
    }
    const viewCount = views.length;
    if (viewCount < 2) return;
    const errorLimit = this.opt.maxError ** 2, minCos = Math.cos(this.opt.minAngle * DEG);
    const all: [number, number][] = [];
    for (let a = 0; a < viewCount; a++) for (let b = a + 1; b < viewCount; b++) all.push([a, b]);
    if (all.length > 30) { const random = rng(track); for (let k = 0; k < 30; k++) { const j = k + Math.floor(random() * (all.length - k)); [all[k], all[j]] = [all[j], all[k]]; } all.length = 30; }
    let best: number[] = [], bestPoint: Float64Array | null = null, bestError = Infinity;
    for (const [a, b] of all) {
      if (dot3(views[a].direction, views[b].direction) > minCos) continue;
      const point = intersectRays([views[a], views[b]]);
      if (!point) continue;
      const inliers: number[] = [];
      let totalError = 0;
      for (let viewIndex = 0; viewIndex < viewCount; viewIndex++) { const squaredError = this.err2(views[viewIndex].photo, obs[views[viewIndex].slot * 2 + 1], point, 0); if (squaredError < errorLimit) { inliers.push(viewIndex); totalError += squaredError; } }
      if (inliers.includes(a) && inliers.includes(b) && (inliers.length > best.length || (inliers.length === best.length && totalError < bestError))) { best = inliers; bestPoint = point; bestError = totalError; }
    }
    if (!bestPoint || best.length < 2) return;
    if (best.length > 2) {
      const point = intersectRays(best.map((viewIndex) => views[viewIndex]));
      if (point && best.every((viewIndex) => this.err2(views[viewIndex].photo, obs[views[viewIndex].slot * 2 + 1], point, 0) < errorLimit)) bestPoint = point;
    }
    this.X.set(bestPoint, track * 3);
    this.has[track] = 1;
    for (const viewIndex of best) this.active[track][views[viewIndex].slot] = 1;
  }

  /** Drop bad observations, then points left with too few views or too little parallax. Returns the share dropped. */
  filter(): number {
    const errorLimit = this.opt.maxError ** 2, minAngle = this.opt.minAngle * DEG;
    const centers = this.poses.map((pose) => (pose ? cameraCenter(pose) : null));
    let dropped = 0, total = 0;
    for (let track = 0; track < this.tracks.length; track++) {
      if (!this.has[track]) continue;
      const obs = this.tracks[track], active = this.active[track];
      const point = this.X.subarray(track * 3, track * 3 + 3);
      const activeCenters: Float64Array[] = [];
      for (let k = 0; k < active.length; k++) {
        if (!active[k]) continue;
        total++;
        if (this.err2(obs[k * 2], obs[k * 2 + 1], this.X, track * 3) > errorLimit) { active[k] = 0; dropped++; } else activeCenters.push(centers[obs[k * 2]]!);
      }
      let widestAngle = 0;
      for (let a = 0; a < activeCenters.length && widestAngle < minAngle; a++) for (let b = a + 1; b < activeCenters.length && widestAngle < minAngle; b++) widestAngle = Math.max(widestAngle, angleAt(point, activeCenters[a], activeCenters[b]));
      if (widestAngle < minAngle) { this.has[track] = 0; active.fill(0); dropped += activeCenters.length; }
    }
    return total ? dropped / total : 0;
  }

  /** Bundle adjustment over everything (`focus` null) or just around one photo. Returns RMS error in pixels. */
  adjust(focus: number | null, intrinsics: boolean, final = false): number {
    let free: Set<number>;
    if (focus === null) free = new Set(this.order);
    else {
      const shared = new Map<number, number>();
      for (const track of this.trackOf[focus]) if (track >= 0 && this.has[track]) {
        const obs = this.tracks[track];
        for (let k = 0; k < obs.length; k += 2) if (this.active[track][k / 2] && obs[k] !== focus) shared.set(obs[k], (shared.get(obs[k]) ?? 0) + 1);
      }
      free = new Set([focus, ...[...shared].sort((a, b) => b[1] - a[1]).slice(0, 5).map((entry) => entry[0])]);
    }
    const slot = new Int32Array(this.photos.length).fill(-1);
    const used: number[] = [], trackIds: number[] = [], offsets = [0], obsPose: number[] = [], uv: number[] = [];
    for (let track = 0; track < this.tracks.length; track++) {
      if (!this.has[track]) continue;
      const obs = this.tracks[track], active = this.active[track];
      if (focus !== null) {
        let hit = false;
        for (let k = 0; k < active.length && !hit; k++) hit = active[k] === 1 && free.has(obs[k * 2]);
        if (!hit) continue;
      }
      trackIds.push(track);
      for (let k = 0; k < active.length; k++) {
        if (!active[k]) continue;
        const photo = obs[k * 2];
        if (slot[photo] < 0) { slot[photo] = used.length; used.push(photo); }
        obsPose.push(slot[photo]);
        const offset = obs[k * 2 + 1] * 4, keypoints = this.photos[photo].keypoints;
        uv.push(keypoints[offset], keypoints[offset + 1]);
      }
      offsets.push(obsPose.length);
    }
    if (!trackIds.length) return 0;
    const points = new Float64Array(trackIds.length * 3);
    trackIds.forEach((track, j) => points.set(this.X.subarray(track * 3, track * 3 + 3), j * 3));
    const poses = used.map((photo) => ({ camera: this.cameraOf[photo], pose: this.poses[photo]!, free: free.has(photo) }));
    // Fixing the first photo removes most of the gauge freedom; damping takes care of scale.
    if (focus === null && poses.length > 1) { const anchor = used.indexOf(this.order[0]); if (anchor >= 0) poses[anchor].free = false; }
    const freeCameras = new Set<number>();
    if (intrinsics && this.opt.refineIntrinsics) {
      const count = new Map<number, number>();
      for (const photo of used) count.set(this.cameraOf[photo], (count.get(this.cameraOf[photo]) ?? 0) + 1);
      for (const [cam] of count) freeCameras.add(cam);
    }
    const before = this.cameras.map((cam) => ({ ...cam }));
    const rms = bundleAdjust({ cameras: this.cameras, freeCameras, poses, points, offsets: Uint32Array.from(offsets), obsPose: Uint32Array.from(obsPose), uv: Float64Array.from(uv), iterations: focus === null ? 25 : 10, tolerance: final ? 1e-6 : 1e-4 });
    this.cameras.forEach((cam, index) => {
      const size = Math.max(cam.width, cam.height);
      if (!(cam.f > 0.2 * size && cam.f < 15 * size && Math.abs(cam.k1) < 1.5)) Object.assign(cam, before[index]);
    });
    trackIds.forEach((track, j) => this.X.set(points.subarray(j * 3, j * 3 + 3), track * 3));
    used.forEach((photo, j) => { this.poses[photo] = poses[j].pose; });
    return rms;
  }

  /** Alternate global adjustment, outlier removal and re-triangulation until the model settles. */
  settle(rounds: number): number {
    let rms = 0;
    for (let k = 0; k < rounds; k++) {
      this.triangulate();
      rms = this.adjust(null, this.order.length >= 4, rounds >= 5);
      if (this.filter() < 5e-4) break;
    }
    for (const photo of [...this.order]) if (this.order.length > 2 && this.countActive(photo) < 12) this.unregister(photo);
    return rms;
  }

  private countActive(photo: number): number {
    let count = 0;
    for (const track of this.trackOf[photo]) if (track >= 0 && this.has[track]) { const obs = this.tracks[track]; for (let k = 0; k < obs.length; k += 2) if (obs[k] === photo && this.active[track][k / 2]) count++; }
    return count;
  }

  /** How well the model explains the photos: observations count more the closer they reproject. */
  support(): number {
    const errorLimit = this.opt.maxError ** 2;
    let total = 0;
    for (let track = 0; track < this.tracks.length; track++) {
      if (!this.has[track]) continue;
      const obs = this.tracks[track];
      // Two-view points fit almost any geometry, so only longer tracks count as evidence.
      const views = this.active[track].reduce((sum, on) => sum + on, 0);
      if (views < 3) continue;
      for (let k = 0; k < obs.length; k += 2) if (this.active[track][k / 2]) total += Math.max(0, 1 - this.err2(obs[k], obs[k + 1], this.X, track * 3) / errorLimit);
    }
    return total;
  }

  export(): Reconstruction {
    const order = [...this.order].sort((a, b) => a - b);
    const slot = new Map(order.map((photo, k) => [photo, k]));
    const camIds = [...new Set(order.map((photo) => this.cameraOf[photo]))];
    const ids: number[] = [], offsets = [0], obsPhotos: number[] = [], obsFeatures: number[] = [], xy: number[] = [], errors: number[] = [], colors: number[] = [];
    const shared = order.map(() => new Float64Array(order.length));
    let errorTotal = 0;
    for (let track = 0; track < this.tracks.length; track++) {
      if (!this.has[track]) continue;
      const obs = this.tracks[track], active = this.active[track], members: number[] = [], colorSum = [0, 0, 0];
      let error = 0;
      for (let k = 0; k < active.length; k++) {
        if (!active[k]) continue;
        const photo = obs[k * 2], feature = obs[k * 2 + 1], member = slot.get(photo)!;
        error += Math.sqrt(this.err2(photo, feature, this.X, track * 3));
        members.push(member);
        obsPhotos.push(member); obsFeatures.push(feature);
        xy.push(this.photos[photo].keypoints[feature * 4], this.photos[photo].keypoints[feature * 4 + 1]);
        for (let q = 0; q < 3; q++) colorSum[q] += this.photos[photo].colors[feature * 3 + q];
      }
      ids.push(track);
      offsets.push(obsPhotos.length);
      errors.push(error / members.length);
      errorTotal += error;
      colors.push(...colorSum.map((channel) => channel / members.length));
      for (const a of members) for (const b of members) if (a !== b) shared[a][b]++;
    }
    const poses = order.map((photo) => this.poses[photo]!);
    const positions = new Float64Array(ids.length * 3);
    ids.forEach((track, j) => positions.set(this.X.subarray(track * 3, track * 3 + 3), j * 3));
    const align = alignment(poses, positions);
    const photos: RegisteredPhoto[] = order.map((photo, k) => ({
      index: photo, name: this.photos[photo].name, camera: camIds.indexOf(this.cameraOf[photo]), pose: align.pose(poses[k]),
      neighbors: [...shared[k].keys()].filter((j) => shared[k][j] > 0).sort((a, b) => shared[k][b] - shared[k][a]).slice(0, 16),
    }));
    return {
      cameras: camIds.map((cam) => ({ ...this.cameras[cam] })), photos,
      sparse: { count: ids.length, positions: align.points(positions), colors: Uint8Array.from(colors) },
      tracks: { offsets: Uint32Array.from(offsets), photos: Uint32Array.from(obsPhotos), features: Uint32Array.from(obsFeatures), xy: Float32Array.from(xy), errors: Float32Array.from(errors) },
      meanReprojectionError: errorTotal / Math.max(1, obsPhotos.length),
    };
  }
}

function angleAt(point: ArrayLike<number>, a: ArrayLike<number>, b: ArrayLike<number>): number {
  const fromA = normalize3([point[0] - a[0], point[1] - a[1], point[2] - a[2]]), fromB = normalize3([point[0] - b[0], point[1] - b[1], point[2] - b[2]]);
  return Math.acos(Math.min(1, Math.max(-1, dot3(fromA, fromB))));
}

/** Least-squares intersection of rays (centre C, unit direction d). */
function intersectRays(rays: { C: Float64Array; direction: Float64Array }[]): Float64Array | null {
  const A = new Float64Array(9), b = new Float64Array(3);
  for (const { C, direction } of rays) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
    const projector = (r === c ? 1 : 0) - direction[r] * direction[c];
    A[r * 3 + c] += projector;
    b[r] += projector * C[c];
  }
  return choleskySolve(A, b, 3) ? b : null;
}

/** Similarity that puts the scene upright (Y up), centred and at a convenient size. */
function alignment(poses: Pose[], pts: Float64Array) {
  // People hold cameras level, so horizontal image axes span the ground plane and "up" is orthogonal to them.
  const M = new Float64Array(9), up0 = [0, 0, 0];
  for (const { R } of poses) for (let r = 0; r < 3; r++) { up0[r] -= R[3 + r]; for (let c = 0; c < 3; c++) M[r * 3 + c] += R[r] * R[c]; }
  let up = normalize3(up0);
  const { values, vectors } = eigSym(M, 3);
  const levelAxis = vectors.slice(0, 3), agreement = dot3(levelAxis, up);
  if (values[1] > 0.02 * values[2] && Math.abs(agreement) > 0.7) up = levelAxis.map((v) => v * Math.sign(agreement));
  let fwd = [0, 0, 0];
  for (const { R } of poses) for (let r = 0; r < 3; r++) fwd[r] += R[6 + r];
  if (Math.hypot(...fwd) < 1e-3 * poses.length) fwd = Math.abs(up[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
  // Rows: right, up, back → the average photo looks down −Z.
  let k = dot3(fwd, up);
  let z = normalize3([-(fwd[0] - k * up[0]), -(fwd[1] - k * up[1]), -(fwd[2] - k * up[2])]);
  if (!(Math.hypot(...z) > 0.5)) { k = up[0]; z = normalize3([1 - k * up[0], -k * up[1], -k * up[2]]); }
  const x = normalize3([up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]]);
  const G = Float64Array.of(...x, ...up, ...z);
  const count = pts.length / 3;
  const axis = (a: number) => Float64Array.from({ length: count }, (_, i) => pts[i * 3 + a]);
  const mid = count ? [0, 1, 2].map((a) => percentile(axis(a), 0.5)) : [0, 0, 0];
  const radius = count ? percentile(Float64Array.from({ length: count }, (_, i) => Math.hypot(pts[i * 3] - mid[0], pts[i * 3 + 1] - mid[1], pts[i * 3 + 2] - mid[2])), 0.8) : 1;
  const scale = 5 / (radius || 1);
  return {
    points: (input: Float64Array) => {
      const out = new Float32Array(input.length);
      for (let i = 0; i < input.length; i += 3) out.set(mulVec3(G, [(input[i] - mid[0]) * scale, (input[i + 1] - mid[1]) * scale, (input[i + 2] - mid[2]) * scale]), i);
      return out;
    },
    pose: ({ R, t }: Pose): Pose => {
      const rotated = mulVec3(R, mid);
      return { R: mul3(R, transpose3(G)), t: Float64Array.of((rotated[0] + t[0]) * scale, (rotated[1] + t[1]) * scale, (rotated[2] + t[2]) * scale) };
    },
  };
}

/** Add photos until none fits or the model has `limit` photos. */
function grow(mapper: Mapper, allowed: (photo: number) => boolean, limit: number, onAdded: () => void) {
  let lastGlobal = 2;
  const failures = new Map<number, number>();
  // The step cap stops a photo that is repeatedly registered and then rejected from looping forever.
  for (let step = 0; step < mapper.photos.length * 4 && mapper.order.length < limit; step++) {
    let added = -1;
    for (const photo of mapper.nextPhotos(allowed)) {
      if ((failures.get(photo) ?? 0) >= 3) continue;
      if (mapper.register(photo)) { added = photo; break; }
      failures.set(photo, (failures.get(photo) ?? 0) + 1);
    }
    if (added < 0) {
      // Stuck: a settled model may let the stragglers in.
      const registered = mapper.order.length;
      if (lastGlobal === registered) break;
      mapper.settle(3);
      lastGlobal = registered;
      continue;
    }
    mapper.triangulate([added]);
    mapper.adjust(added, false);
    mapper.filter();
    if (mapper.order.length < 8 || mapper.order.length >= lastGlobal * 1.15) { mapper.settle(2); lastGlobal = mapper.order.length; }
    onAdded();
  }
}

/** Trial focal lengths, as multiples of the longer image side: from ultra-wide to short telephoto. */
const FOCAL_TRIALS = [0.6, 0.85, 1.2, 1.7, 2.4, 3.4];
const TRIAL_PHOTOS = 6;

/**
 * Pick starting focal lengths for cameras without EXIF by growing a small model from each candidate.
 * Pairwise geometry alone cannot settle this when a camera orbits an object, because all viewing axes then meet.
 */
function chooseFocals(mapper: Mapper, allowed: (photo: number) => boolean) {
  if (mapper.focalKnown.every(Boolean)) return;
  const start = mapper.cameras.map((cam) => ({ ...cam }));
  const restore = () => mapper.cameras.forEach((cam, index) => Object.assign(cam, start[index]));
  let best = { score: -1, focals: start.map((cam) => cam.f) };
  for (const trial of [null, ...FOCAL_TRIALS]) {
    restore();
    if (trial !== null) mapper.cameras.forEach((cam, index) => { if (!mapper.focalKnown[index]) cam.f = trial * Math.max(cam.width, cam.height); });
    mapper.reset();
    if (!mapper.initialize(allowed, new Set())) continue;
    grow(mapper, allowed, TRIAL_PHOTOS, () => {});
    const score = mapper.support();
    if (score <= best.score) continue;
    const used = new Set(mapper.order.map((photo) => mapper.cameraOf[photo]));
    // Cameras the trial did not reach inherit its typical refinement.
    const refined = [...used].filter((index) => !mapper.focalKnown[index]).map((index) => mapper.cameras[index].f / Math.max(start[index].width, start[index].height));
    const typical = refined.length ? percentile(refined, 0.5) : null;
    best = { score, focals: mapper.cameras.map((cam, index) => (used.has(index) || mapper.focalKnown[index] || typical === null ? cam.f : typical * Math.max(cam.width, cam.height))) };
  }
  restore();
  mapper.cameras.forEach((cam, index) => { if (!mapper.focalKnown[index]) cam.f = best.focals[index]; });
}

/** Incremental structure from motion. Returns one model per connected group of photos, largest first. */
export function reconstructSparse(photos: SfmPhoto[], pairs: PairMatches[], opt: SfmOptions = {}): Reconstruction[] {
  const mapper = new Mapper(photos, pairs, opt);
  const models: Reconstruction[] = [];
  const done = new Set<number>(), tried = new Set<string>();
  const minSize = Math.min(photos.length, mapper.opt.minModelSize);
  const allowed = (photo: number) => !done.has(photo);
  chooseFocals(mapper, allowed);
  for (let failures = 0; failures < 5 && photos.length - done.size >= minSize;) {
    mapper.reset();
    const start = mapper.cameras.map((cam) => ({ ...cam }));
    if (mapper.initialize(allowed, tried)) {
      grow(mapper, allowed, photos.length, () => {
        opt.onProgress?.(done.size + mapper.order.length, photos.length);
        opt.onModel?.(mapper.export());
      });
      mapper.settle(5);
    } else if (!mapper.order.length) break; // no usable starting pair left
    if (mapper.order.length < minSize) {
      failures++;
      mapper.cameras.forEach((cam, index) => Object.assign(cam, start[index]));
      continue;
    }
    models.push(mapper.export());
    for (const photo of mapper.order) done.add(photo);
  }
  return models.sort((a, b) => b.photos.length - a.photos.length);
}
