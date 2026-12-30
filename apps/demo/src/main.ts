import { findNoise, reconstruct, removePoints, toColmap, toLum, toPly, type Reconstruction, type Stage } from '@luminiferous/build';
import { addPictures, buildTerrainInWorker, mergeTerrains, removePictures, readTerrain, titleOf, toZip, type TerrainExport, type TerrainStage } from '@luminiferous/terrain';
import sitePage from '@luminiferous/terrain/site/index.html?raw';
import siteIcon from '@luminiferous/terrain/site/favicon.ico?inline';
import siteHeaders from '@luminiferous/terrain/site/_headers?raw';
import { createEditor } from './editor.ts';
import { describePhoto, listHikes, syncHikes } from '../../../packages/terrain/page/hikes.ts';
import { tellSpots } from '../../../packages/terrain/page/spot.ts';
import { PhotoSceneLayer, PointCloudLayer, TerrainLayer, Viewer, type Layer } from '@luminiferous/view';

const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const parameters = new URLSearchParams(location.search);
/** `?open=address` shows a scene from the web. The page is then only a viewer, without ways to open, edit or save. */
const address = parameters.get('open');
const viewer = await Viewer.create(element('stage'), { forceWebGL: parameters.has('webgl') });

const STAGE_NAMES: Record<Stage, string> = {
  features: 'Finding details', matching: 'Comparing photos', mapping: 'Placing cameras', stereo: 'Measuring surfaces', fusion: 'Merging surfaces',
};

const HIKE_STAGES: Record<TerrainStage, string> = {
  photos: 'Reading photos', map: 'Looking up trails', aligning: 'Matching photos to the terrain', tiles: 'Loading terrain', pictures: 'Preparing photos',
};

let current: Reconstruction | null = null;
let hike: TerrainExport | null = null;
let job: AbortController | null = null;
/** The cloud the De-noise button acts on, and its stray points once found. */
let surface: { cloud: PointCloudLayer; noise?: Uint8Array } | null = null;
let baseSizes: { cloud: PointCloudLayer; size: number }[] = [];

function say(text: string, seconds = 8) {
  const message = element('message');
  message.textContent = text;
  message.hidden = !text;
  if (text) setTimeout(() => { if (message.textContent === text) message.hidden = true; }, seconds * 1000);
}

function show(layer: Layer) {
  editor.close();
  const scene = layer instanceof PhotoSceneLayer ? layer : null, terrain = layer instanceof TerrainLayer ? layer : null;
  const clouds = scene ? scene.clouds : layer instanceof PointCloudLayer ? [layer] : [];
  baseSizes = clouds.map((cloud) => ({ cloud, size: cloud.pointSize.value }));
  // A sparse cloud has no surfaces to tell noise from.
  surface = scene ? (scene.clouds.length > 1 ? { cloud: scene.clouds[0] } : null) : clouds.length ? { cloud: clouds[0] } : null;
  element('denoise').hidden = !surface;
  element('denoise').ariaPressed = 'false';
  element('welcome').hidden = true;
  element('tools').hidden = false;
  element('photo-tools').hidden = !scene && !terrain;
  element('terrain-tools').hidden = !terrain;
  element('photo-strength').hidden = true;
  listHikes(element('hikes'), terrain);
  element('about').hidden = !terrain;
  element('caption').hidden = terrain !== null;
  if (terrain) describe(terrain);
  element('credits').hidden = !terrain;
  element('credits').replaceChildren(...(terrain?.manifest.attribution ?? []).map(({ text, url }) => Object.assign(document.createElement('a'), { textContent: text, href: url, target: '_blank', rel: 'noopener' })));
  element('sparse-label').hidden = !scene || scene.clouds.length < 2;
  element('size-label').hidden = clouds.length === 0;
  const viewing = address !== null;
  for (const id of ['menu-open', 'import', 'satellite', 'edit']) element(id).hidden = viewing;
  // Maps have a menu. Where one can only look, it is just the list of hikes, if there are several.
  element('open').hidden = viewing || terrain !== null;
  element('menu').hidden = !terrain || (viewing && element('hikes').hidden);
  element<HTMLDetailsElement>('menu').open = false;
  element('menu-name').textContent = !viewing ? 'Menu' : terrain?.manifest.streets ? 'Trips' : 'Hikes';
  if (terrain) labelSatellite(terrain);
  element('save').hidden = address !== null || (current === null && !terrain);
  for (const option of element<HTMLSelectElement>('save').options) option.hidden = option.value !== '' && (option.value === 'hike') !== Boolean(terrain);
  element<HTMLInputElement>('size').value = '0';
  element<HTMLInputElement>('cameras').checked = true;
  element<HTMLInputElement>('sparse').checked = false;
  element('caption').textContent = scene ? `${scene.photoCount} photos` : '';
  element('trails-name').textContent = terrain?.manifest.streets ? 'Streets' : 'Trails';
  element('buildings-label').hidden = !terrain?.hasBuildings;
  for (const id of ['trails', 'names', 'buildings']) element<HTMLInputElement>(id).checked = true;
  element<HTMLInputElement>('strength').value = '1';
}

const photoScene = () => viewer.layers.find((layer): layer is PhotoSceneLayer | TerrainLayer => layer instanceof PhotoSceneLayer || layer instanceof TerrainLayer);
const terrainLayer = () => viewer.layers.find((layer): layer is TerrainLayer => layer instanceof TerrainLayer);

/** Shows the title of a map, and the photo one is at. */
function describe(terrain: TerrainLayer) {
  const index = terrain.currentPhoto, title = element<HTMLInputElement>('title');
  if (document.activeElement !== title) title.value = terrain.manifest.title;
  element('photo-caption').textContent = terrain.manifest.photos[index]?.caption ?? '';
  element('photo-name').textContent = index < 0 ? `${terrain.photoCount} photos` : terrain.photoName(index);
  element('photo-facts').textContent = index < 0 ? '' : describePhoto(terrain, index);
}
const describeCurrent = () => { const terrain = terrainLayer(); if (terrain) describe(terrain); };

const titleInput = element<HTMLInputElement>('title');
titleInput.readOnly = address !== null;
// Kept as it is typed, so that saving cannot miss it.
titleInput.oninput = () => { const terrain = terrainLayer(), title = titleInput.value.trim(); if (terrain && title) terrain.manifest.title = title; };
let titleBefore = '';
titleInput.onfocus = () => { titleBefore = titleInput.value; };
titleInput.onblur = () => describeCurrent();
titleInput.onkeydown = ({ key, isComposing }) => {
  if (isComposing || (key !== 'Enter' && key !== 'Escape')) return;
  const terrain = terrainLayer();
  if (key === 'Escape' && terrain) terrain.manifest.title = titleBefore;
  titleInput.blur();
};

const editor = createEditor(viewer, terrainLayer, describeCurrent, () => { element<HTMLInputElement>('strength').value = String(terrainLayer()?.photoOpacity ?? 1); });
element('edit').onclick = () => editor.toggle();

type Mode = 'build' | 'hike' | 'add-hike' | 'view' | 'auto';

/** `auto` builds from several photos and views anything else. */
async function open(files: File[], mode: Mode = 'auto') {
  if (!files.length) return;
  job?.abort();
  say('');
  const images = files.filter((file) => file.type.startsWith('image/') || /\.(jpe?g|png|webp|avif|heic)$/i.test(file.name));
  const isCubeMap = files.length === 6 && files.every((file) => /(^|[_-])[pn][xyz]\.\w+$/i.test(file.name));
  try {
    if (mode === 'build' && images.length < 2) throw new Error('Choose at least two overlapping photos to build from.');
    if (mode === 'hike') await mapHike(images);
    else if (mode === 'add-hike') await mapHike(images, terrainLayer());
    else if (mode === 'build' || (mode === 'auto' && images.length === files.length && images.length > 1 && !isCubeMap)) await rebuild(images);
    else { const layer = await viewer.load(files); current = null; hike = null; show(layer); }
  } catch (error) {
    if ((error as Error).name === 'AbortError') return;
    console.error(error);
    say((error as Error).message);
  }
}

/** Maps new photos, together with the hikes of `onto` if given. */
async function mapHike(files: File[], onto?: TerrainLayer) {
  const controller = job = new AbortController(), warnings: string[] = [];
  element('progress').hidden = false;
  element('welcome').hidden = true;
  try {
    const added = await buildTerrainInWorker(files, {
      coarsestZoom: onto?.manifest.tiles[0][0],
      radius: Number(element<HTMLSelectElement>('hike-radius').value) * 1000,
      maxZoom: Number(element<HTMLSelectElement>('hike-zoom').value),
      pictures: element<HTMLInputElement>('hike-pictures').checked,
      streets: element<HTMLInputElement>('hike-streets').checked,
      buildings: element<HTMLInputElement>('hike-buildings').checked,
      signal: controller.signal,
      onProgress({ stage, done, total }) {
        element('stage-name').textContent = `${HIKE_STAGES[stage]} ${done}/${total}`;
        element<HTMLProgressElement>('bar').value = total ? done / total : 0;
      },
      onWarning: (message) => { warnings.push(message); },
    });
    const { title, hikes, streets } = onto?.manifest ?? added.manifest, named = title !== titleOf(hikes, Boolean(streets));
    const result = onto ? mergeTerrains([await exportOf(onto), added], named ? title : undefined) : added;
    controller.signal.throwIfAborted();
    viewer.clear();
    current = null;
    hike = result;
    const layer = new TerrainLayer(result.manifest, async (path) => new Blob([result.files.get(path) as Uint8Array<ArrayBuffer>]));
    viewer.add(layer);
    show(layer);
    const { photos } = added.manifest, matched = photos.filter((photo) => photo.directionFrom === 'terrain').length, size = [...result.files.values()].reduce((sum, bytes) => sum + bytes.length, 0);
    say(`${matched} of ${photos.length} photos matched to the terrain. ${(size / 1e6).toFixed(0)} MB to save. ${warnings.join(' ')} Click a camera to see its photo.`, 12);
  } catch (error) {
    if (!viewer.layers.length) element('welcome').hidden = false;
    throw error;
  } finally {
    if (job === controller) { job = null; element('progress').hidden = true; }
  }
}

/** The files of the terrain on show, with corrections. Those of an opened one are fetched first. */
async function exportOf(layer: TerrainLayer): Promise<TerrainExport> {
  hike ??= await readTerrain(layer.manifest, layer.read);
  hike.files.set('terrain.json', new TextEncoder().encode(JSON.stringify(layer.manifest)));
  return hike;
}

const hasPictures = ({ manifest }: TerrainLayer) => manifest.tiles.some((tile) => tile[5] >= 0);

const labelSatellite = (terrain: TerrainLayer) => { element('satellite').textContent = hasPictures(terrain) ? 'Remove satellite photography' : 'Add satellite photography'; };

/** Adds aerial pictures to the map on show or takes them away, without touching photos, corrections or the view. */
async function toggleSatellite(layer: TerrainLayer) {
  job?.abort();
  const controller = job = new AbortController(), adding = !hasPictures(layer);
  element('progress').hidden = false;
  element('stage-name').textContent = 'Reading the map';
  element<HTMLProgressElement>('bar').value = 0;
  try {
    const before = await exportOf(layer);
    const after = adding ? await addPictures(before, { signal: controller.signal, onProgress(done, total) {
      element('stage-name').textContent = `Loading satellite photography ${done}/${total}`;
      element<HTMLProgressElement>('bar').value = done / total;
    } }) : removePictures(before);
    controller.signal.throwIfAborted();
    if (terrainLayer() !== layer) return;
    const { tiles, imageType } = after.manifest;
    if (adding && !tiles.some((tile) => tile[5] >= 0)) throw new Error('There is no satellite photography of this area.');
    hike = { manifest: layer.manifest, files: after.files };
    layer.setTiles(tiles, imageType, async (path) => new Blob([after.files.get(path) as Uint8Array<ArrayBuffer>]));
    labelSatellite(layer);
    say(`The map is now ${([...after.files.values()].reduce((sum, bytes) => sum + bytes.length, 0) / 1e6).toFixed(0)} MB to save.`);
  } catch (error) {
    if ((error as Error).name === 'AbortError') return;
    console.error(error);
    say((error as Error).message);
  } finally {
    if (job === controller) { job = null; element('progress').hidden = true; }
  }
}

async function saveHike(layer: TerrainLayer) {
  await editor.finish();
  const { files } = await exportOf(layer), encoder = new TextEncoder();
  download('hike.zip', toZip(new Map([...files, ['index.html', encoder.encode(sitePage)], ['favicon.ico', Uint8Array.from(atob(siteIcon.split(',')[1]), (letter) => letter.charCodeAt(0))], ['_headers', encoder.encode(siteHeaders)]])));
  const corrected = layer.manifest.photos.filter((photo) => photo.directionFrom === 'manual').length;
  say(`Saved ${layer.photoCount} photos${corrected ? `, ${corrected} corrected by hand` : ''}.`, 8);
}

async function rebuild(files: File[]) {
  const controller = job = new AbortController();
  const progress = element('progress');
  progress.hidden = false;
  element('welcome').hidden = true;
  current = null;
  hike = null;
  let previewed = false, lastPreview = 0;
  try {
    const result = await reconstruct(files, {
      signal: controller.signal,
      onProgress({ stage, done, total }) {
        element('stage-name').textContent = `${STAGE_NAMES[stage]} ${done}/${total}`;
        element<HTMLProgressElement>('bar').value = total ? done / total : 0;
      },
      onModel(partial) {
        if (performance.now() - lastPreview < 400) return;
        lastPreview = performance.now();
        const layer = PhotoSceneLayer.fromReconstruction(partial);
        for (const old of [...viewer.layers]) viewer.remove(old);
        viewer.add(layer, { keepView: previewed });
        previewed = true;
      },
    });
    const [best] = result.reconstructions;
    if (!best) throw new Error('These photos could not be connected. Use sharp photos of one scene, each overlapping the next by more than half.');
    current = best;
    viewer.clear();
    const layer = PhotoSceneLayer.fromReconstruction(best);
    viewer.add(layer);
    show(layer);
    const seconds = Object.values(result.timings).reduce((sum, time) => sum + time, 0) / 1000;
    const missing = files.length - best.photos.length;
    say(`${best.photos.length} photos, ${(best.dense?.count || best.sparse.count).toLocaleString()} points in ${seconds.toFixed(0)} s${result.gpu ? '' : ' without WebGPU'}.${missing ? ` ${missing} did not connect.` : ''} Click a camera to step into its photo.`, 12);
  } catch (error) {
    if (!viewer.layers.length || !current) { viewer.clear(); element('welcome').hidden = false; element('tools').hidden = true; }
    throw error;
  } finally {
    if (job === controller) { job = null; progress.hidden = true; }
  }
}

async function toggleNoise() {
  const target = surface, button = element<HTMLButtonElement>('denoise');
  if (!target) return;
  const { cloud } = target;
  if (!target.noise) {
    button.disabled = true;
    button.textContent = 'De-noising…';
    try {
      target.noise = await findNoise(cloud.data);
      if (surface !== target) return;
      cloud.setNoise(target.noise);
      const stray = target.noise.reduce((sum, value) => sum + value, 0);
      say(`Hid ${stray.toLocaleString()} stray points (${((100 * stray) / cloud.count).toFixed(1)}%). Press De-noise again to show them.`);
    } catch (error) {
      console.error(error);
      say((error as Error).message);
      return;
    } finally {
      button.disabled = false;
      button.textContent = 'De-noise';
    }
  }
  cloud.hideNoise = !cloud.hideNoise;
  button.ariaPressed = String(cloud.hideNoise);
  viewer.requestRender();
}

/** The scene as shown, without stray points while they are hidden. */
function shown(scene: Reconstruction): Reconstruction {
  return surface?.noise && surface.cloud.hideNoise && scene.dense ? { ...scene, dense: removePoints(scene.dense, surface.noise) } : scene;
}

function download(name: string, content: BlobPart) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([content]));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

const picker = element<HTMLInputElement>('files');
let pickerMode: Mode = 'auto';
function choose(mode: Mode) {
  pickerMode = mode;
  picker.accept = mode === 'build' ? 'image/*' : mode === 'hike' || mode === 'add-hike' ? 'image/jpeg' : '';
  picker.click();
}
element('choose-build').onclick = () => choose('build');
element('choose-hike').onclick = () => choose('hike');
const fromMenu = (id: string, act: () => void) => { element(id).onclick = () => { element<HTMLDetailsElement>('menu').open = false; act(); }; };
fromMenu('menu-open', () => choose('auto'));
fromMenu('import', () => choose('add-hike'));
fromMenu('satellite', () => { const terrain = terrainLayer(); if (terrain) void toggleSatellite(terrain); });
element('choose-view').onclick = () => choose('view');
element('open').onclick = () => choose('auto');
picker.onchange = () => { void open([...picker.files!], pickerMode); picker.value = ''; };
element('cancel').onclick = () => job?.abort();
element('previous').onclick = () => void photoScene()?.step('left');
element('next').onclick = () => void photoScene()?.step('right');
element('overview').onclick = () => { const scene = photoScene(); if (scene && scene.currentPhoto >= 0) scene.leave(); else void viewer.resetView(); };
element('cameras').onchange = (event) => { const scene = photoScene(); if (scene) scene.showCameras = (event.target as HTMLInputElement).checked; };
element('sparse').onchange = (event) => { const scene = photoScene(); if (scene instanceof PhotoSceneLayer) scene.showCloud((event.target as HTMLInputElement).checked ? scene.clouds.length - 1 : 0); };
element('denoise').onclick = () => void toggleNoise();
element('size').oninput = (event) => {
  for (const { cloud, size } of baseSizes) cloud.pointSize.value = size * 2 ** Number((event.target as HTMLInputElement).value);
  viewer.requestRender();
};
element('save').onchange = (event) => {
  const select = event.target as HTMLSelectElement;
  if (current && select.value === 'lum') download('scene.lum', toLum(shown(current)));
  if (current && select.value === 'ply') download('points.ply', toPly(shown(current).dense ?? current.sparse));
  if (current && select.value === 'colmap') for (const [name, text] of Object.entries(toColmap(current))) download(name, text);
  const terrain = terrainLayer();
  if (terrain && select.value === 'hike') saveHike(terrain).catch((error: Error) => say(error.message));
  select.value = '';
};
element('trails').onchange = (event) => { const terrain = terrainLayer(); if (terrain) terrain.showTrails = (event.target as HTMLInputElement).checked; };
element('names').onchange = (event) => { const terrain = terrainLayer(); if (terrain) terrain.showNames = (event.target as HTMLInputElement).checked; };
element('buildings').onchange = (event) => { const terrain = terrainLayer(); if (terrain) terrain.showBuildings = (event.target as HTMLInputElement).checked; };
element('strength').oninput = (event) => { const terrain = terrainLayer(); if (terrain) terrain.photoOpacity = Number((event.target as HTMLInputElement).value); };
tellSpots(viewer.canvas, element('spot'), terrainLayer);
viewer.on('photochange', ({ index }) => { element('photo-strength').hidden = index < 0 || !terrainLayer(); });
viewer.on('photochange', ({ index, name }) => { if (terrainLayer()) describeCurrent(); else element('caption').textContent = index < 0 ? `${photoScene()?.photoCount ?? 0} photos` : name; });

viewer.on('viewchange', () => {
  const scene = photoScene(), terrain = terrainLayer();
  if (scene) element<HTMLInputElement>('cameras').checked = scene.showCameras;
  if (!terrain) return;
  syncHikes(element('hikes'), terrain);
  element<HTMLInputElement>('trails').checked = terrain.showTrails;
  element<HTMLInputElement>('names').checked = terrain.showNames;
  element<HTMLInputElement>('buildings').checked = terrain.showBuildings;
  element<HTMLInputElement>('strength').value = String(terrain.photoOpacity);
});

if (address === null) {
  addEventListener('dragover', (event) => { event.preventDefault(); document.body.classList.add('dragging'); });
  addEventListener('dragleave', (event) => { if (!event.relatedTarget) document.body.classList.remove('dragging'); });
  addEventListener('drop', (event) => { event.preventDefault(); document.body.classList.remove('dragging'); void open([...(event.dataTransfer?.files ?? [])]); });
}

if (address !== null) {
  element('welcome').hidden = true;
  viewer.load(address).then((layer) => { show(layer); viewer.followAddress(); }, (error: Error) => { console.error(error); say(error.message, 3600); });
}

Object.assign(globalThis, { viewer, openFiles: open }); // for the browser tests and the console
