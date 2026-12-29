import { TerrainLayer } from '../layers/terrain.ts';
import { inflate, TERRAIN_FORMAT, type TerrainManifest } from '../terrain/format.ts';
import type { Format, SourceFile } from '../types.ts';

const isZip = (bytes: Uint8Array) => bytes[0] === 0x50 && bytes[1] === 0x4b && bytes[2] === 3 && bytes[3] === 4;
const isManifest = (file: SourceFile) => /\.json$/i.test(file.name.split('?')[0]) && new TextDecoder().decode(file.bytes.subarray(0, 200)).includes(TERRAIN_FORMAT);

/** Lists a zip archive. Each file is only unpacked when asked for. */
export function openZip(bytes: Uint8Array): Map<string, () => Promise<Uint8Array<ArrayBuffer>>> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), files = new Map<string, () => Promise<Uint8Array<ArrayBuffer>>>();
  let end = bytes.length - 22;
  while (end >= 0 && view.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) throw new Error('The zip archive is damaged or incomplete.');
  for (let i = 0, count = view.getUint16(end + 10, true), at = view.getUint32(end + 16, true); i < count; i++) {
    if (view.getUint32(at, true) !== 0x02014b50) throw new Error('The zip archive is damaged.');
    const method = view.getUint16(at + 10, true), size = view.getUint32(at + 20, true), nameLength = view.getUint16(at + 28, true), local = view.getUint32(at + 42, true);
    const name = new TextDecoder().decode(bytes.subarray(at + 46, at + 46 + nameLength));
    files.set(name, async () => {
      const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true), data = bytes.subarray(start, start + size);
      if (method === 0) return new Uint8Array(data);
      if (method === 8) return inflate(data);
      throw new Error(`${name} is compressed in an unsupported way.`);
    });
    at += 46 + nameLength + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
  }
  return files;
}

/** A terrain directory from `@luminiferous/terrain`: its `terrain.json` by address, all of its files, or a zip archive of them. */
export const terrainFormat: Format = {
  id: 'terrain',
  matches: (files) => (files.length === 1 && isZip(files[0].bytes) && [...openZip(files[0].bytes).keys()].some((name) => /(^|\/)terrain\.json$/.test(name))) || files.some(isManifest),
  async load(files, { signal }) {
    const [first] = files, contents = files.length === 1 && isZip(first.bytes) ? openZip(first.bytes) : new Map(files.map((file) => [file.name, async () => file.bytes] as const));
    const path = [...contents.keys()].find((name) => /(^|\/)terrain\.json$/.test(name)) ?? files.find(isManifest)!.name;
    const manifest = JSON.parse(new TextDecoder().decode(await contents.get(path)!())) as TerrainManifest;
    const folder = path.slice(0, path.lastIndexOf('/') + 1), { url } = first;
    return new TerrainLayer(manifest, async (name) => {
      const file = contents.get(folder + name);
      if (file) return new Blob([await file()]);
      if (files.length > 1 || !url) throw new Error(`${name} is missing. Open the whole folder or its zip archive.`);
      const response = await fetch(new URL(name, url), { signal });
      if (!response.ok) throw new Error(`Could not load ${name}: ${response.status}`);
      return response.blob();
    });
  },
};
