import type { CameraData, PhotoSceneData } from '../types.ts';

export const isLum = (bytes: Uint8Array): boolean => bytes[0] === 0x4c && bytes[1] === 0x55 && bytes[2] === 0x4d && bytes[3] === 0x49;

/** Read a `.lum` scene, as written by `toLum` in `@luminiferous/build`. See docs/lum-format.md. */
export function parseLum(bytes: Uint8Array): PhotoSceneData {
  if (!isLum(bytes)) throw new Error('Not a .lum file.');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint32(4, true), jsonLength = view.getUint32(8, true);
  if (version !== 1) throw new Error(`Unsupported .lum version ${version}.`);
  const json = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + jsonLength))) as {
    clouds: { name: string; count: number; position: number; color: number; normal?: number }[];
    cameras: CameraData[];
    photos: { name: string; camera: number; R: number[]; t: number[]; neighbors: number[]; image?: { mime: string; view: number } }[];
    views: { offset: number; length: number }[];
  };
  const chunk = (index: number) => {
    const { offset, length } = json.views[index], start = 12 + jsonLength + offset;
    if (start + length > bytes.length) throw new Error('.lum file is truncated.');
    return new Uint8Array(bytes.subarray(start, start + length)); // a copy, even when given a Node Buffer
  };
  return {
    clouds: json.clouds.map((cloud) => ({ name: cloud.name, count: cloud.count, positions: new Float32Array(chunk(cloud.position).buffer), colors: chunk(cloud.color), ...(cloud.normal !== undefined && { normals: new Float32Array(chunk(cloud.normal).buffer) }) })),
    cameras: json.cameras,
    photos: json.photos.map((photo) => ({ ...photo, image: photo.image && new Blob([chunk(photo.image.view)], { type: photo.image.mime }) })),
  };
}
