import type { CameraData, PhotoData, PhotoSceneData, SourceFile } from '../types.ts';

const baseName = (path: string) => path.split(/[\\/]/).pop()!.toLowerCase();
const PART = /^(cameras|images|points3d)\.(bin|txt)$/;

export const isColmap = (files: SourceFile[]): boolean => {
  const parts = new Set(files.map((file) => PART.exec(baseName(file.name))?.[1]));
  return parts.has('cameras') && parts.has('images') && parts.has('points3d');
};

/** COLMAP camera models by id: name and parameter count. */
const MODELS: [string, number][] = [
  ['SIMPLE_PINHOLE', 3], ['PINHOLE', 4], ['SIMPLE_RADIAL', 4], ['RADIAL', 5], ['OPENCV', 8], ['OPENCV_FISHEYE', 8], ['FULL_OPENCV', 12],
  ['FOV', 5], ['SIMPLE_RADIAL_FISHEYE', 4], ['RADIAL_FISHEYE', 5], ['THIN_PRISM_FISHEYE', 12],
];

function camera(model: string, width: number, height: number, params: number[]): CameraData {
  // Models with one focal length start f, cx, cy; the others fx, fy, cx, cy.
  const single = /^(SIMPLE_|RADIAL)/.test(model);
  const [f, fy, cx, cy] = single ? [params[0], params[0], params[1], params[2]] : params;
  const radial = /FISHEYE|FOV/.test(model) ? [] : params.slice(single ? 3 : 4);
  return { width, height, f, fy, cx, cy, k1: radial[0] ?? 0, k2: model === 'SIMPLE_RADIAL' ? 0 : radial[1] ?? 0 };
}

function rotation(w: number, x: number, y: number, z: number): number[] {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}

class Reader {
  private view: DataView;
  private bytes: Uint8Array;
  private at = 0;
  constructor(bytes: Uint8Array) { this.bytes = bytes; this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength); }
  u8() { return this.view.getUint8(this.at++); }
  i32() { this.at += 4; return this.view.getInt32(this.at - 4, true); }
  u64() { this.at += 8; return Number(this.view.getBigUint64(this.at - 8, true)); }
  f64() { this.at += 8; return this.view.getFloat64(this.at - 8, true); }
  skip(count: number) { this.at += count; }
  text() { const end = this.bytes.indexOf(0, this.at), value = new TextDecoder().decode(this.bytes.subarray(this.at, end)); this.at = end + 1; return value; }
}

/** Read a COLMAP sparse model (binary or text). Other files are matched to photos by name. */
export function parseColmap(files: SourceFile[]): PhotoSceneData {
  const part = (name: string) => files.find((file) => PART.exec(baseName(file.name))?.[1] === name)!;
  const isText = (file: SourceFile) => file.name.toLowerCase().endsWith('.txt');
  const lines = (file: SourceFile, keepEmpty = false) => new TextDecoder().decode(file.bytes).split(/\r?\n/).filter((line) => !line.startsWith('#') && (keepEmpty || line.trim()));
  const cameras: CameraData[] = [], cameraIndex = new Map<number, number>();
  const addCamera = (id: number, value: CameraData) => { cameraIndex.set(id, cameras.length); cameras.push(value); };
  const pictures = new Map(files.filter((file) => !PART.test(baseName(file.name))).map((file) => [baseName(file.name), file]));
  const photos: PhotoData[] = [], photoIndex = new Map<number, number>();
  const addPhoto = (id: number, pose: number[], cameraId: number, name: string) => {
    const picture = pictures.get(baseName(name));
    photoIndex.set(id, photos.length);
    photos.push({
      name, camera: cameraIndex.get(cameraId)!, R: rotation(pose[0], pose[1], pose[2], pose[3]), t: pose.slice(4, 7),
      image: picture && new Blob([picture.bytes], { type: picture.type }),
    });
  };
  const xyz: number[] = [], rgb: number[] = [], tracks: number[][] = [];

  const cameraFile = part('cameras');
  if (isText(cameraFile)) for (const line of lines(cameraFile)) {
    const [id, model, width, height, ...params] = line.trim().split(/\s+/);
    addCamera(Number(id), camera(model, Number(width), Number(height), params.map(Number)));
  } else {
    const reader = new Reader(cameraFile.bytes);
    for (let remaining = reader.u64(); remaining > 0; remaining--) {
      const id = reader.i32(), [model, paramCount] = MODELS[reader.i32()] ?? [];
      if (!model) throw new Error('Unknown COLMAP camera model.');
      const width = reader.u64(), height = reader.u64();
      addCamera(id, camera(model, width, height, Array.from({ length: paramCount! }, () => reader.f64())));
    }
  }

  const imageFile = part('images');
  if (isText(imageFile)) {
    // Two lines per image; the second (its 2D points) may be empty.
    const all = lines(imageFile, true);
    for (let i = 0; i + 1 <= all.length; i += 2) {
      if (!all[i].trim()) break;
      const words = all[i].trim().split(/\s+/);
      addPhoto(Number(words[0]), words.slice(1, 8).map(Number), Number(words[8]), words.slice(9).join(' '));
    }
  } else {
    const reader = new Reader(imageFile.bytes);
    for (let remaining = reader.u64(); remaining > 0; remaining--) {
      const id = reader.i32(), pose = Array.from({ length: 7 }, () => reader.f64()), cameraId = reader.i32(), name = reader.text();
      reader.skip(reader.u64() * 24);
      addPhoto(id, pose, cameraId, name);
    }
  }

  const pointFile = part('points3d');
  if (isText(pointFile)) for (const line of lines(pointFile)) {
    const values = line.trim().split(/\s+/).map(Number);
    xyz.push(values[1], values[2], values[3]);
    rgb.push(values[4], values[5], values[6]);
    tracks.push(values.slice(8).filter((_, i) => i % 2 === 0));
  } else {
    const reader = new Reader(pointFile.bytes);
    for (let remaining = reader.u64(); remaining > 0; remaining--) {
      reader.skip(8);
      xyz.push(reader.f64(), reader.f64(), reader.f64());
      rgb.push(reader.u8(), reader.u8(), reader.u8());
      reader.skip(8);
      tracks.push(Array.from({ length: reader.u64() }, () => { const id = reader.i32(); reader.skip(4); return id; }));
    }
  }

  const shared = photos.map(() => new Map<number, number>());
  for (const track of tracks) {
    const members = [...new Set(track.map((id) => photoIndex.get(id)!))];
    for (const a of members) for (const b of members) if (a !== b) shared[a]?.set(b, (shared[a].get(b) ?? 0) + 1);
  }
  photos.forEach((photo, i) => { photo.neighbors = [...shared[i]].sort((a, b) => b[1] - a[1]).slice(0, 16).map(([index]) => index); });
  const scene = { clouds: [{ name: 'sparse', count: xyz.length / 3, positions: Float32Array.from(xyz), colors: Uint8Array.from(rgb) }], cameras, photos };
  makeUpright(scene);
  return scene;
}

/** COLMAP's world axes are arbitrary; rotate so that the cameras' average "up" is +Y. */
function makeUpright({ clouds, photos }: PhotoSceneData) {
  const up = [0, 0, 0];
  for (const { R } of photos) for (let axis = 0; axis < 3; axis++) up[axis] -= R[3 + axis];
  const length = Math.hypot(...up);
  if (length < 1e-6) return;
  const [x, y, z] = up.map((value) => value / length);
  // Shortest rotation taking `up` to +Y (a half turn about X when they are opposite).
  const G = y < -0.999999 ? [1, 0, 0, 0, -1, 0, 0, 0, -1]
    : [1 - (x * x) / (1 + y), -x, (-x * z) / (1 + y), x, y, z, (-x * z) / (1 + y), -z, 1 - (z * z) / (1 + y)];
  for (const { positions } of clouds) for (let i = 0; i < positions.length; i += 3) {
    const [a, b, c] = [positions[i], positions[i + 1], positions[i + 2]];
    for (let row = 0; row < 3; row++) positions[i + row] = G[row * 3] * a + G[row * 3 + 1] * b + G[row * 3 + 2] * c;
  }
  for (const photo of photos) {
    const { R } = photo;
    // New rotation = R · Gᵀ
    photo.R = Array.from({ length: 9 }, (_, i) => { const row = Math.floor(i / 3) * 3, col = (i % 3) * 3; return R[row] * G[col] + R[row + 1] * G[col + 1] + R[row + 2] * G[col + 2]; });
  }
}
