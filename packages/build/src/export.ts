import { rotationToQuat } from './math.ts';
import type { PointCloud, Reconstruction } from './types.ts';

/** Binary little-endian PLY with colours, and normals when present. */
export function toPly(cloud: PointCloud): Uint8Array<ArrayBuffer> {
  const normalProps = cloud.normals ? 'property float nx\nproperty float ny\nproperty float nz\n' : '';
  const head = new TextEncoder().encode(`ply\nformat binary_little_endian 1.0\ncomment luminiferous\nelement vertex ${cloud.count}\nproperty float x\nproperty float y\nproperty float z\n${normalProps}property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n`);
  const stride = cloud.normals ? 27 : 15;
  const out = new Uint8Array(head.length + cloud.count * stride), view = new DataView(out.buffer);
  out.set(head);
  for (let i = 0, offset = head.length; i < cloud.count; i++, offset += stride) {
    for (let k = 0; k < 3; k++) {
      view.setFloat32(offset + k * 4, cloud.positions[i * 3 + k], true);
      if (cloud.normals) view.setFloat32(offset + 12 + k * 4, cloud.normals[i * 3 + k], true);
      out[offset + stride - 3 + k] = cloud.colors[i * 3 + k];
    }
  }
  return out;
}

/** Everything a viewer needs in one file: clouds, cameras and pictures. See docs/lum-format.md. */
export function toLum(rec: Reconstruction): Uint8Array<ArrayBuffer> {
  const views: { offset: number; length: number }[] = [], chunks: Uint8Array[] = [];
  let cursor = 0;
  const add = (array: ArrayBufferView) => {
    chunks.push(new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
    views.push({ offset: cursor, length: array.byteLength });
    cursor += (array.byteLength + 3) & ~3;
    return views.length - 1;
  };
  const describeCloud = (name: string, cloud: PointCloud) => ({ name, count: cloud.count, position: add(cloud.positions), color: add(cloud.colors), normal: cloud.normals && add(cloud.normals) });
  const json = {
    generator: 'luminiferous',
    clouds: [...(rec.dense ? [describeCloud('dense', rec.dense)] : []), describeCloud('sparse', rec.sparse)],
    cameras: rec.cameras,
    photos: rec.photos.map((photo) => ({
      name: photo.name, camera: photo.camera, R: [...photo.pose.R], t: [...photo.pose.t], neighbors: photo.neighbors,
      image: photo.image && { mime: photo.image.mime, view: add(photo.image.bytes) },
    })),
    views,
  };
  let text = new TextEncoder().encode(JSON.stringify(json));
  const pad = (4 - (text.length % 4)) % 4;
  if (pad) { const padded = new Uint8Array(text.length + pad).fill(32); padded.set(text); text = padded; }
  const out = new Uint8Array(12 + text.length + cursor), header = new DataView(out.buffer);
  out.set([0x4c, 0x55, 0x4d, 0x49]); // "LUMI"
  header.setUint32(4, 1, true);
  header.setUint32(8, text.length, true);
  out.set(text, 12);
  chunks.forEach((chunk, i) => out.set(chunk, 12 + text.length + views[i].offset));
  return out;
}

/** COLMAP text model, for handing the result to other tools (e.g. Gaussian-splat trainers). */
export function toColmap(rec: Reconstruction): { 'cameras.txt': string; 'images.txt': string; 'points3D.txt': string } {
  const cameras = rec.cameras.map((cam, i) => `${i + 1} RADIAL ${cam.width} ${cam.height} ${cam.f} ${cam.cx} ${cam.cy} ${cam.k1} ${cam.k2}`);
  const { offsets, photos, xy, errors } = rec.tracks;
  const obs: { x: number; y: number; point: number }[][] = rec.photos.map(() => []);
  const points: string[] = [];
  for (let pointIndex = 0; pointIndex < rec.sparse.count; pointIndex++) {
    const track: string[] = [];
    for (let obsIndex = offsets[pointIndex]; obsIndex < offsets[pointIndex + 1]; obsIndex++) {
      const list = obs[photos[obsIndex]];
      track.push(`${photos[obsIndex] + 1} ${list.length}`);
      list.push({ x: xy[obsIndex * 2], y: xy[obsIndex * 2 + 1], point: pointIndex + 1 });
    }
    const xyz = rec.sparse.positions, rgb = rec.sparse.colors;
    points.push(`${pointIndex + 1} ${xyz[pointIndex * 3]} ${xyz[pointIndex * 3 + 1]} ${xyz[pointIndex * 3 + 2]} ${rgb[pointIndex * 3]} ${rgb[pointIndex * 3 + 1]} ${rgb[pointIndex * 3 + 2]} ${errors[pointIndex]} ${track.join(' ')}`);
  }
  const images = rec.photos.map((photo, i) => `${i + 1} ${rotationToQuat(photo.pose.R).join(' ')} ${[...photo.pose.t].join(' ')} ${photo.camera + 1} ${photo.name}\n${obs[i].map((obsIndex) => `${obsIndex.x} ${obsIndex.y} ${obsIndex.point}`).join(' ')}`);
  return {
    'cameras.txt': `# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n${cameras.join('\n')}\n`,
    'images.txt': `# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as X Y POINT3D_ID\n${images.join('\n')}\n`,
    'points3D.txt': `# POINT3D_ID X Y Z R G B ERROR TRACK[] as IMAGE_ID POINT2D_IDX\n${points.join('\n')}\n`,
  };
}
