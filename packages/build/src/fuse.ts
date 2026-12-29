import { cameraCenter } from './camera.ts';
import type { DepthMap } from './mvs.ts';
import type { Camera, PointCloud, Pose } from './types.ts';

export interface FuseView {
  /** Pinhole camera at depth-map resolution. */
  cam: Camera;
  pose: Pose;
  map: DepthMap;
  rgb: Uint8Array;
  /** Views to check against. */
  sources: number[];
}

export interface FuseInput {
  views: FuseView[];
  /** Other views that must agree before a point is kept. */
  minConsistent: number;
  maxCost: number;
  maxPoints: number;
}

/** Relative depth difference, reprojection distance (px) and normal angle (cosine) for two views to agree. */
const MAX_DEPTH_DIFF = 0.01, MAX_REPROJECTION = 1.5, MIN_NORMAL_COS = 0.8;

/** Merge depth maps into one cloud, keeping only surface points on which several views agree. */
export function fuseDepthMaps({ views, minConsistent, maxCost, maxPoints }: FuseInput): PointCloud {
  const used = views.map((view) => new Uint8Array(view.map.width * view.map.height));
  const keptPositions: number[] = [], keptColors: number[] = [], keptNormals: number[] = [];
  views.forEach((view, viewIndex) => {
    const { width: w, height: h, depth, normal, cost } = view.map;
    const { R, t } = view.pose, { f, cx, cy } = view.cam;
    const usable = view.sources.filter((source) => views[source]);
    const need = Math.min(minConsistent, usable.length);
    const C = cameraCenter(view.pose);
    if (!need) return;
    const hits: number[] = [];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const pixel = y * w + x, pixelDepth = depth[pixel];
      if (!pixelDepth || used[viewIndex][pixel] || cost[pixel] > maxCost) continue;
      const camX = ((x + 0.5 - cx) / f) * pixelDepth - t[0], camY = ((y + 0.5 - cy) / f) * pixelDepth - t[1], camZ = pixelDepth - t[2];
      const X = R[0] * camX + R[3] * camY + R[6] * camZ, Y = R[1] * camX + R[4] * camY + R[7] * camZ, Z = R[2] * camX + R[5] * camY + R[8] * camZ;
      const camNx = normal[pixel * 3], camNy = normal[pixel * 3 + 1], camNz = normal[pixel * 3 + 2];
      const nx = R[0] * camNx + R[3] * camNy + R[6] * camNz, ny = R[1] * camNx + R[4] * camNy + R[7] * camNz, nz = R[2] * camNx + R[5] * camNy + R[8] * camNz;
      let sumX = X, sumY = Y, sumZ = Z, sumR = view.rgb[pixel * 3], sumG = view.rgb[pixel * 3 + 1], sumB = view.rgb[pixel * 3 + 2], count = 0;
      hits.length = 0;
      for (const source of usable) {
        const other = views[source], otherPose = other.pose, otherMap = other.map, otherCam = other.cam;
        const otherZ = otherPose.R[6] * X + otherPose.R[7] * Y + otherPose.R[8] * Z + otherPose.t[2];
        if (otherZ <= 0) continue;
        const otherU = (otherCam.f * (otherPose.R[0] * X + otherPose.R[1] * Y + otherPose.R[2] * Z + otherPose.t[0])) / otherZ + otherCam.cx, otherV = (otherCam.f * (otherPose.R[3] * X + otherPose.R[4] * Y + otherPose.R[5] * Z + otherPose.t[1])) / otherZ + otherCam.cy;
        const otherCol = Math.floor(otherU), otherRow = Math.floor(otherV);
        if (otherCol < 0 || otherRow < 0 || otherCol >= otherMap.width || otherRow >= otherMap.height) continue;
        const otherPixel = otherRow * otherMap.width + otherCol, otherDepth = otherMap.depth[otherPixel];
        if (!otherDepth || otherMap.cost[otherPixel] > maxCost || Math.abs(otherDepth - otherZ) > MAX_DEPTH_DIFF * otherZ) continue;
        const otherCamNx = otherMap.normal[otherPixel * 3], otherCamNy = otherMap.normal[otherPixel * 3 + 1], otherCamNz = otherMap.normal[otherPixel * 3 + 2];
        const otherNx = otherPose.R[0] * otherCamNx + otherPose.R[3] * otherCamNy + otherPose.R[6] * otherCamNz, otherNy = otherPose.R[1] * otherCamNx + otherPose.R[4] * otherCamNy + otherPose.R[7] * otherCamNz, otherNz = otherPose.R[2] * otherCamNx + otherPose.R[5] * otherCamNy + otherPose.R[8] * otherCamNz;
        if (otherNx * nx + otherNy * ny + otherNz * nz < MIN_NORMAL_COS) continue;
        // Back-project the other view's estimate and see where it lands here.
        const otherCamX = ((otherCol + 0.5 - otherCam.cx) / otherCam.f) * otherDepth - otherPose.t[0], otherCamY = ((otherRow + 0.5 - otherCam.cy) / otherCam.f) * otherDepth - otherPose.t[1], otherCamZ = otherDepth - otherPose.t[2];
        const X2 = otherPose.R[0] * otherCamX + otherPose.R[3] * otherCamY + otherPose.R[6] * otherCamZ, Y2 = otherPose.R[1] * otherCamX + otherPose.R[4] * otherCamY + otherPose.R[7] * otherCamZ, Z2 = otherPose.R[2] * otherCamX + otherPose.R[5] * otherCamY + otherPose.R[8] * otherCamZ;
        const backZ = R[6] * X2 + R[7] * Y2 + R[8] * Z2 + t[2];
        const du = (f * (R[0] * X2 + R[1] * Y2 + R[2] * Z2 + t[0])) / backZ + cx - x - 0.5, dv = (f * (R[3] * X2 + R[4] * Y2 + R[5] * Z2 + t[1])) / backZ + cy - y - 0.5;
        if (du * du + dv * dv > MAX_REPROJECTION ** 2) continue;
        count++;
        sumX += X2; sumY += Y2; sumZ += Z2;
        sumR += other.rgb[otherPixel * 3]; sumG += other.rgb[otherPixel * 3 + 1]; sumB += other.rgb[otherPixel * 3 + 2];
        hits.push(source, otherPixel);
      }
      if (count < need) continue;
      for (let k = 0; k < hits.length; k += 2) used[hits[k]][hits[k + 1]] = 1;
      const k = 1 / (count + 1);
      keptPositions.push(sumX * k, sumY * k, sumZ * k);
      keptColors.push(sumR * k, sumG * k, sumB * k);
      const flip = nx * (C[0] - X) + ny * (C[1] - Y) + nz * (C[2] - Z) < 0 ? -1 : 1;
      keptNormals.push(nx * flip, ny * flip, nz * flip);
    }
  });
  const total = keptPositions.length / 3, stride = Math.max(1, total / maxPoints), count = Math.floor(total / stride);
  const positions = new Float32Array(count * 3), colors = new Uint8Array(count * 3), normals = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const from = Math.floor(i * stride) * 3;
    for (let k = 0; k < 3; k++) { positions[i * 3 + k] = keptPositions[from + k]; colors[i * 3 + k] = keptColors[from + k]; normals[i * 3 + k] = keptNormals[from + k]; }
  }
  return { count, positions, colors, normals };
}
