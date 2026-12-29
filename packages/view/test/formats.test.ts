import type { Mesh } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import { toColmap, toLum, toPly } from '../../build/src/export.ts';
import type { Reconstruction } from '../../build/src/types.ts';
import { builtInFormats } from '../src/formats/index.ts';
import { parseColmap } from '../src/formats/colmap.ts';
import { parseLum } from '../src/formats/lum.ts';
import { detectShape, readGPano } from '../src/formats/pano-metadata.ts';
import { parsePlyCloud } from '../src/formats/ply.ts';
import { PanoramaLayer, type PanoramaShape } from '../src/layers/panorama.ts';
import type { PhotoSceneData, SourceFile } from '../src/types.ts';

const encode = (text: string) => new TextEncoder().encode(text);
const file = (name: string, bytes: Uint8Array<ArrayBuffer> = encode('?'), type = ''): SourceFile => ({ name, bytes, type });
const detect = (...files: SourceFile[]) => builtInFormats.find((format) => format.matches(files))?.id;

/** Two cameras 1 apart looking down world −Z at three points, exactly as `reconstruct` would return them. */
const reconstruction: Reconstruction = {
  cameras: [{ width: 100, height: 80, f: 90, cx: 50, cy: 40, k1: 0.1, k2: 0.01 }],
  photos: [0, 1].map((index) => ({
    index, name: `photo ${index}.jpg`, camera: 0, neighbors: [1 - index],
    pose: { R: Float64Array.of(1, 0, 0, 0, -1, 0, 0, 0, -1), t: Float64Array.of(-index, 0, 0) },
    image: { mime: 'image/jpeg', bytes: Uint8Array.of(1, 2, 3, index) },
  })),
  sparse: { count: 3, positions: Float32Array.of(0, 0, -5, 1, 0.5, -6, -1, 2, -7), colors: Uint8Array.of(255, 0, 0, 0, 255, 0, 1, 2, 3) },
  dense: { count: 1, positions: Float32Array.of(0.5, 1.5, -5), colors: Uint8Array.of(9, 8, 7), normals: Float32Array.of(0, 0, 1) },
  tracks: {
    offsets: Uint32Array.of(0, 2, 4, 6), photos: Uint32Array.of(0, 1, 0, 1, 0, 1), features: new Uint32Array(6),
    xy: new Float32Array(12).fill(5), errors: Float32Array.of(0.1, 0.2, 0.3),
  },
  meanReprojectionError: 0.2,
};

function pixel(scene: PhotoSceneData, photo: number, point: number, cloud: number) {
  const { R, t, camera } = scene.photos[photo], { f, cx, cy } = scene.cameras[camera];
  const X = scene.clouds[cloud].positions.subarray(point * 3, point * 3 + 3);
  const [x, y, z] = [0, 1, 2].map((row) => R[row * 3] * X[0] + R[row * 3 + 1] * X[1] + R[row * 3 + 2] * X[2] + t[row]);
  return [(f * x) / z + cx, (f * y) / z + cy, z];
}

describe('files written by reconstruct open in the viewer', () => {
  it('.lum', async () => {
    const scene = parseLum(toLum(reconstruction));
    expect(scene.clouds.map(({ name, count }) => [name, count])).toEqual([['dense', 1], ['sparse', 3]]);
    expect(scene.clouds[1].positions).toEqual(reconstruction.sparse.positions);
    expect(scene.clouds[1].colors).toEqual(reconstruction.sparse.colors);
    expect(scene.cameras[0]).toEqual(reconstruction.cameras[0]);
    expect(new Uint8Array(await scene.photos[1].image!.arrayBuffer())).toEqual(Uint8Array.of(1, 2, 3, 1));
    expect(parseLum(Buffer.from(toLum(reconstruction))).clouds[1].positions).toEqual(reconstruction.sparse.positions);
    expect(() => parseLum(toLum(reconstruction).slice(0, -20))).toThrow(/truncated/);
  });
  it('.ply, with and without normals', () => {
    expect(parsePlyCloud(toPly(reconstruction.dense!))).toMatchObject({ count: 1, positions: reconstruction.dense!.positions, colors: reconstruction.dense!.colors });
    expect(parsePlyCloud(toPly(reconstruction.sparse))).toMatchObject({ count: 3, positions: reconstruction.sparse.positions });
  });
  it('normals, from both formats', () => {
    expect(parseLum(toLum(reconstruction)).clouds.map((cloud) => cloud.normals)).toEqual([reconstruction.dense!.normals, undefined]);
    expect(parsePlyCloud(toPly(reconstruction.dense!)).normals).toEqual(reconstruction.dense!.normals);
  });
  it('COLMAP text', () => {
    const files = Object.entries(toColmap(reconstruction)).map(([name, text]) => file(name, encode(text)));
    const scene = parseColmap([...files, file('photo 1.jpg', Uint8Array.of(7))]);
    expect(scene.photos.map((photo) => [photo.name, photo.neighbors, !!photo.image])).toEqual([['photo 0.jpg', [1], false], ['photo 1.jpg', [0], true]]);
    expect(scene.cameras[0]).toMatchObject({ f: 90, cx: 50, cy: 40, k1: 0.1, k2: 0.01 });
    // The world frame may turn, but what each camera sees must not change.
    const original = parseLum(toLum(reconstruction));
    for (const photo of [0, 1]) for (const point of [0, 1, 2]) {
      const before = pixel(original, photo, point, 1);
      pixel(scene, photo, point, 0).forEach((value, i) => expect(value).toBeCloseTo(before[i], 3));
    }
  });
});

describe('PLY', () => {
  it('reads ASCII with extra properties', () => {
    const text = 'ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty float quality\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n1 2 3 9 10 20 30\n4 5 6 9 40 50 60\n';
    expect(parsePlyCloud(encode(text))).toEqual({ count: 2, positions: Float32Array.of(1, 2, 3, 4, 5, 6), colors: Uint8Array.of(10, 20, 30, 40, 50, 60) });
  });
  it('reads big-endian doubles', () => {
    const head = encode('ply\nformat binary_big_endian 1.0\nelement vertex 1\nproperty double x\nproperty double y\nproperty double z\nend_header\n');
    const bytes = new Uint8Array(head.length + 24), view = new DataView(bytes.buffer);
    bytes.set(head);
    [1.5, -2, 3].forEach((value, i) => view.setFloat64(head.length + i * 8, value));
    expect([...parsePlyCloud(bytes).positions]).toEqual([1.5, -2, 3]);
    expect(() => parsePlyCloud(bytes.slice(0, -1))).toThrow(/truncated/);
  });
});

describe('format detection', () => {
  const ply = (properties: string) => encode(`ply\nformat ascii 1.0\nelement vertex 0\n${properties}end_header\n`);
  it('tells splats from points, by content rather than extension', () => {
    expect(detect(file('a.ply', ply('property float x\n')))).toBe('ply');
    expect(detect(file('a.ply', ply('property float f_dc_0\nproperty float rot_0\n')))).toBe('splat-ply');
    expect(detect(file('download', toLum(reconstruction)))).toBe('lum');
  });
  it('recognises the rest', () => {
    expect(detect(file('a.spz'))).toBe('spz');
    expect(detect(file('a.SPLAT'))).toBe('splat');
    expect(detect(file('cameras.bin'), file('sparse/0/images.bin'), file('points3D.bin'), file('x.jpg'))).toBe('colmap');
    expect(detect(...['px', 'nx', 'py', 'ny', 'pz', 'nz'].map((face) => file(`sky_${face}.jpg`)))).toBe('cubemap');
    expect(detect(file('', Uint8Array.of(0xff, 0xd8, 0xff)))).toBe('panorama');
    expect(detect(file('notes.txt'))).toBeUndefined();
  });
});

describe('panoramas', () => {
  it('reads crop metadata', () => {
    const meta = readGPano(encode('<x GPano:ProjectionType="equirectangular" GPano:FullPanoWidthPixels="4000" GPano:FullPanoHeightPixels="2000" GPano:CroppedAreaImageWidthPixels="2000" GPano:CroppedAreaImageHeightPixels="500" GPano:CroppedAreaTopPixels="750"/>'));
    const shape = detectShape(1000, 250, meta) as Extract<PanoramaShape, { projection: 'equirectangular' }>;
    expect(shape.width).toBeCloseTo(Math.PI);
    expect(shape.height).toBeCloseTo(Math.PI / 4);
    expect(shape.top).toBeCloseTo((Math.PI * 3) / 8);
  });
  it('falls back on the aspect ratio', () => {
    expect(detectShape(4096, 2048, new Map()).projection).toBe('equirectangular');
    expect(detectShape(6000, 1000, new Map()).projection).toBe('cylindrical');
    expect(detectShape(3000, 2000, new Map()).projection).toBe('flat');
  });
  for (const shape of [
    { projection: 'equirectangular', width: 2 * Math.PI, height: Math.PI, top: 0 },
    { projection: 'equirectangular', width: Math.PI / 2, height: Math.PI / 2, top: Math.PI / 4 },
    { projection: 'cylindrical', width: Math.PI }, { projection: 'flat', width: 1 },
  ] as PanoramaShape[]) it(`puts the middle of a ${shape.projection} picture straight ahead, unmirrored`, () => {
    const geometry = (PanoramaLayer.fromImage({ width: 200, height: 100 } as HTMLCanvasElement, shape).object.children[0] as Mesh).geometry;
    const position = geometry.getAttribute('position'), uv = geometry.getAttribute('uv');
    const bearings = Array.from({ length: uv.count }, (_, i) => ({ u: uv.getX(i), v: uv.getY(i), bearing: Math.atan2(position.getX(i), -position.getZ(i)), y: position.getY(i), axis: Math.hypot(position.getX(i), position.getZ(i)) })).filter(({ axis }) => axis > 1);
    for (const { u, bearing } of bearings) if (Math.abs(u - 0.5) > 0.01 && u > 0.01 && u < 0.99) expect(Math.sign(bearing)).toBe(Math.sign(u - 0.5));
    const top = bearings.filter(({ v }) => v > 0.9).map(({ y }) => y), bottom = bearings.filter(({ v }) => v < 0.1).map(({ y }) => y);
    expect(Math.min(...top)).toBeGreaterThan(Math.max(...bottom));
  });
});
