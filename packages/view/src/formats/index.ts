import type { BufferGeometry } from 'three/webgpu';
import { PanoramaLayer } from '../layers/panorama.ts';
import { PhotoSceneLayer } from '../layers/photo-scene.ts';
import { PointCloudLayer } from '../layers/point-cloud.ts';
import { SplatLayer } from '../layers/splats.ts';
import type { Format, SourceFile } from '../types.ts';
import { isColmap, parseColmap } from './colmap.ts';
import { isLum, parseLum } from './lum.ts';
import { detectShape, readGPano } from './pano-metadata.ts';
import { terrainFormat } from './terrain.ts';
import { isSplatPly, parsePlyCloud, parsePlyHeader } from './ply.ts';

const extension = (file: SourceFile) => /\.([a-z0-9]+)$/i.exec(file.name)?.[1].toLowerCase() ?? '';
const single = (test: (file: SourceFile) => boolean) => (files: SourceFile[]) => files.length === 1 && test(files[0]);
const splatPly = (file: SourceFile) => { const header = parsePlyHeader(file.bytes); return header !== null && isSplatPly(header); };

const isImage = (file: SourceFile): boolean => {
  const [a, b, c, d] = file.bytes;
  return file.type.startsWith('image/') || ['jpg', 'jpeg', 'png', 'webp', 'avif'].includes(extension(file))
    || (a === 0xff && b === 0xd8) || (a === 0x89 && b === 0x50 && c === 0x4e && d === 0x47);
};

const MAX_TEXTURE = 8192; // the size every WebGPU device supports

async function decodeImage(file: SourceFile) {
  const blob = new Blob([file.bytes], { type: file.type });
  const full = await createImageBitmap(blob).catch(() => { throw new Error(`Cannot decode the picture "${file.name}".`); });
  const { width, height } = full;
  full.close();
  const scale = Math.min(1, MAX_TEXTURE / Math.max(width, height));
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'flipY', resizeWidth: Math.round(width * scale), resizeHeight: Math.round(height * scale), resizeQuality: 'high' });
  return { bitmap, width, height };
}

const CUBE_FACES = [['px', 'posx', 'right'], ['nx', 'negx', 'left'], ['py', 'posy', 'top', 'up'], ['ny', 'negy', 'bottom', 'down'], ['pz', 'posz', 'back'], ['nz', 'negz', 'front']];
const cubeOrder = (files: SourceFile[]) => CUBE_FACES.map((names) => files.find((file) => names.includes(/([a-z]+)\.[a-z0-9]+$/i.exec(file.name)?.[1].toLowerCase() ?? '')));

/** Built-in formats, most specific first. */
export const builtInFormats: Format[] = [
  { id: 'lum', matches: single((file) => isLum(file.bytes)), load: async ([file]) => new PhotoSceneLayer(parseLum(file.bytes)) },
  terrainFormat,
  { id: 'colmap', matches: isColmap, load: async (files) => new PhotoSceneLayer(parseColmap(files)) },
  {
    id: 'splat-ply',
    matches: single(splatPly),
    async load([file]) {
      const { GaussianSplatPLYLoader } = await import('three/addons/loaders/GaussianSplatPLYLoader.js');
      return new SplatLayer(new GaussianSplatPLYLoader().parse(file.bytes.buffer));
    },
  },
  {
    id: 'splat',
    matches: single((file) => extension(file) === 'splat'),
    async load([file]) {
      const { SPLATLoader } = await import('three/addons/loaders/SPLATLoader.js');
      return new SplatLayer(new SPLATLoader().parse(file.bytes.buffer));
    },
  },
  {
    id: 'ksplat',
    matches: single((file) => extension(file) === 'ksplat'),
    async load([file]) {
      const { KSPLATLoader } = await import('three/addons/loaders/KSPLATLoader.js');
      return new SplatLayer(new KSPLATLoader().parse(file.bytes.buffer));
    },
  },
  {
    id: 'spz',
    matches: single((file) => extension(file) === 'spz'),
    async load([file]) {
      const { SPZLoader } = await import('three/addons/loaders/SPZLoader.js');
      // SPZ is defined as Y-up.
      return new SplatLayer(await new Promise<BufferGeometry>((resolve, reject) => { void new SPZLoader().parse(file.bytes.buffer, resolve, reject); }), false);
    },
  },
  { id: 'ply', matches: single((file) => parsePlyHeader(file.bytes) !== null), load: async ([file]) => new PointCloudLayer(parsePlyCloud(file.bytes)) },
  {
    id: 'cubemap',
    matches: (files) => files.length === 6 && files.every(isImage) && cubeOrder(files).every(Boolean),
    async load(files) {
      const faces = files.every((file) => file.name) && cubeOrder(files).every(Boolean) ? (cubeOrder(files) as SourceFile[]) : files;
      return PanoramaLayer.fromCube(await Promise.all(faces.map(async (file) => (await decodeImage(file)).bitmap)));
    },
  },
  {
    id: 'panorama',
    matches: single(isImage),
    async load([file], options) {
      const { bitmap, width, height } = await decodeImage(file);
      return PanoramaLayer.fromImage(bitmap, detectShape(width, height, readGPano(file.bytes), options));
    },
  },
];
