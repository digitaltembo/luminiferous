#!/usr/bin/env node
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import type { TerrainManifest } from '@luminiferous/view/terrain';
import { homedir } from 'node:os';
import { basename, dirname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { buildTerrain, BUILDINGS_PATH, type TerrainExport, type TerrainOptions } from './build.ts';
import { download, maxAge } from './download.ts';
import { sharpCodec } from './sharp-codec.ts';
import { mergeTerrains, readTerrain } from './merge.ts';
import { addPictures } from './pictures.ts';
import { toZip } from './zip.ts';

const USAGE = `Usage: luminiferous-terrain <folder or photos…> [options]

Photos in different folders become separate hikes, named after their folders.
Within a single folder, each day is a hike.

  -o, --out <folder>    Where to write the site (default: terrain)
      --zip             Also write <folder>.zip
      --with <folder>   Also show the hikes of an earlier export; can be repeated
      --title <text>    Title of the page (default: the date, or the number of hikes)
      --pictures        Drape aerial pictures over the terrain (several times larger),
                        also over that of --with
      --streets         Show streets, and let routes follow them
      --buildings       Show the buildings along the way
      --radius <km>     How far the terrain extends from the photos (default: 30)
      --max-zoom <n>    Finest map tiles, around the photos (default: 16)
      --detail=<latitude,longitude,km,zoom>
                        Finest tiles within so many km of a place, finer or coarser
                        than elsewhere; can be repeated
      --photo-size <px> Longer side of the photos (default: 3072)
      --no-map          Leave out trails and place names from OpenStreetMap
      --no-site         Only the data, without the page that shows it
      --cache <folder>  Where to keep downloaded map data for the next build
                        (default: ~/.cache/luminiferous-terrain)
      --no-cache        Do not keep or reuse downloads
`;
/** Cloudflare Pages does not accept larger files. */
const LARGEST_FILE = 25 * 1024 * 1024;
const FOLDERS = ['heights', 'imagery', 'photos'];

function listFiles(path: string): string[] {
  return statSync(path).isDirectory() ? readdirSync(path, { recursive: true, encoding: 'utf8' }).map((name) => join(path, name)).filter((file) => statSync(file).isFile()) : [path];
}

/** Names each photo's hike after its folder, if there are several. */
function hikeNames(photos: string[]): (string | undefined)[] {
  const folders = photos.map((photo) => dirname(resolve(photo)).split(sep));
  let shared = 0;
  while (folders.length && folders.every((folder) => folder.length > shared && folder[shared] === folders[0][shared])) shared++;
  return folders.map((folder) => folder.slice(shared).join(' / ') || undefined);
}

/** A single day from a single folder also takes the folder's name, which says more than the date when hikes are added later. */
function nameAfterFolder(photos: string[], result: TerrainExport): TerrainExport {
  const { manifest, files } = result, [hike, ...others] = manifest.hikes, folders = new Set(photos.map((photo) => dirname(resolve(photo))));
  if (others.length || folders.size > 1 || hike.title !== hike.date) return result;
  hike.title = basename([...folders][0]);
  files.set('terrain.json', new TextEncoder().encode(JSON.stringify(manifest)));
  return result;
}

function openExport(folder: string) {
  const manifest = JSON.parse(readFileSync(join(folder, 'terrain.json'), 'utf8')) as TerrainManifest;
  if (!manifest.hikes) throw new Error(`${folder} was made by an older version. Build it again.`);
  return readTerrain(manifest, async (path) => new Blob([new Uint8Array(readFileSync(join(folder, path)))]));
}

function cached(folder: string): NonNullable<TerrainOptions['fetchBytes']> {
  mkdirSync(folder, { recursive: true });
  return async (url) => {
    const file = join(folder, createHash('sha256').update(url).digest('hex')), known = statSync(file, { throwIfNoEntry: false });
    // An empty file stands for one that the server does not have.
    if (known && Date.now() - known.mtimeMs < maxAge(url)) return known.size ? new Uint8Array(readFileSync(file)) : null;
    const bytes = await download(url), unfinished = `${file}.${process.pid}`;
    writeFileSync(unfinished, bytes ?? '');
    renameSync(unfinished, file);
    return bytes;
  };
}

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      out: { type: 'string', short: 'o', default: 'terrain' }, zip: { type: 'boolean' }, title: { type: 'string' }, with: { type: 'string', multiple: true }, 'max-zoom': { type: 'string' }, radius: { type: 'string' },
      pictures: { type: 'boolean' }, streets: { type: 'boolean' }, buildings: { type: 'boolean' }, detail: { type: 'string', multiple: true }, 'photo-size': { type: 'string' }, 'no-map': { type: 'boolean' }, 'no-site': { type: 'boolean' }, cache: { type: 'string' }, 'no-cache': { type: 'boolean' }, help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help || !(positionals.length || values.with)) { console.log(USAGE); return; }
  const number = (name: 'max-zoom' | 'radius' | 'photo-size') => {
    if (values[name] === undefined) return undefined;
    const value = Number(values[name]);
    if (!(value > 0)) throw new Error(`--${name} needs a number.`);
    return value;
  };
  const areas = (values.detail ?? []).map((text) => {
    const [lat, lon, kilometers, maxZoom] = text.split(',').map(Number);
    if (!(Math.abs(lat) <= 85 && Math.abs(lon) <= 180 && kilometers > 0 && maxZoom > 0)) throw new Error('--detail needs latitude,longitude,km,zoom, such as --detail=46.787,8.047,1.5,17.');
    return { lat, lon, radius: kilometers * 1000, maxZoom };
  });
  const { out } = values, inside = positionals.flatMap(listFiles), photos = inside.filter((file) => /\.jpe?g$/i.test(file)).sort();
  const others = inside.filter((file) => /\.(heic|heif|png|webp|avif|dng)$/i.test(file));
  if (others.length) console.warn(`Skipping ${others.length} pictures that are not JPEG, such as ${basename(others[0])}.`);
  if (!photos.length && positionals.length) throw new Error('No JPEG photos found.');
  if (existsSync(out) && readdirSync(out).length && !existsSync(join(out, 'terrain.json'))) throw new Error(`${out} already holds something else. Choose another folder with --out.`);

  let line = '';
  const status = (text: string) => { if (process.stderr.isTTY) process.stderr.write(`\r\x1b[K${text}`); else if (text.split(' ')[0] !== line.split(' ')[0]) console.error(text.split(' ')[0]); line = text; };
  const radius = number('radius');
  const parts = await Promise.all((values.with ?? []).map(openExport)), names = hikeNames(photos);
  if (photos.length) parts.push(nameAfterFolder(photos, await buildTerrain(photos.map((file, index) => ({ name: basename(file), bytes: new Uint8Array(readFileSync(file)), hike: names[index] })), sharpCodec, {
    coarsestZoom: parts[0]?.manifest.tiles[0][0],
    title: values.title, maxZoom: number('max-zoom'), areas, pictures: values.pictures, streets: values.streets, buildings: values.buildings, radius: radius && radius * 1000, photoSize: number('photo-size'), ...(values['no-map'] && { overpass: null }), ...(!values['no-cache'] && { fetchBytes: cached(values.cache ?? join(process.env.XDG_CACHE_HOME || join(homedir(), '.cache'), 'luminiferous-terrain')) }),
    onProgress: ({ stage, done, total }) => status(`${stage} ${done}/${total}`), onWarning: (message) => { status(''); console.warn(message); },
  })));
  const cache = values['no-cache'] ? undefined : cached(values.cache ?? join(process.env.XDG_CACHE_HOME || join(homedir(), '.cache'), 'luminiferous-terrain'));
  let result = parts.length > 1 ? mergeTerrains(parts, values.title) : parts[0];
  // Hikes of earlier exports may have come without.
  if (values.pictures && values.with) result = await addPictures(result, { fetchBytes: cache, onProgress: (done, total) => status(`pictures ${done}/${total}`) });
  const { manifest, files } = result;
  status('');
  if (!values['no-site']) {
    const site = fileURLToPath(new URL('../site', import.meta.url));
    for (const name of readdirSync(site)) files.set(name, new Uint8Array(readFileSync(join(site, name))));
  }

  // Remove tiles and photos of an earlier build that this one does not have.
  for (const folder of FOLDERS) if (existsSync(join(out, folder))) for (const file of listFiles(join(out, folder))) if (!files.has(relative(out, file).split(sep).join('/'))) rmSync(file);
  if (!files.has(BUILDINGS_PATH)) rmSync(join(out, BUILDINGS_PATH), { force: true });
  for (const [path, bytes] of files) {
    mkdirSync(dirname(join(out, path)), { recursive: true });
    writeFileSync(join(out, path), bytes);
    if (bytes.length > LARGEST_FILE) console.warn(`${path} is larger than the 25 MB that Cloudflare Pages accepts.`);
  }
  if (values.zip) writeFileSync(`${out.replace(/[\\/]+$/, '')}.zip`, new Uint8Array(await toZip(files).arrayBuffer()));

  const matched = manifest.photos.filter((photo) => photo.directionFrom === 'terrain').length, moved = manifest.photos.filter((photo) => photo.moved).length;
  const size = [...files.values()].reduce((sum, bytes) => sum + bytes.length, 0);
  console.log(`${out}: ${files.size} files, ${(size / 1e6).toFixed(0)} MB. ${manifest.photos.length} photos${manifest.hikes.length > 1 ? ` of ${manifest.hikes.length} hikes` : ''}, ${matched} matched to the terrain${moved ? `, ${moved} moved because the position did not fit` : ''}.`);
}

main().catch((error: Error) => { console.error(`\n${error.message}`); process.exitCode = 1; });
