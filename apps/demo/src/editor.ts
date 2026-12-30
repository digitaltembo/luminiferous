/** The panel for correcting where photos were taken and how they point. */
import type { TerrainLayer, Viewer } from '@luminiferous/view';
import type { TerrainPhoto } from '@luminiferous/view/terrain';
import { routeThrough } from '@luminiferous/terrain';

const FIELDS = [
  { id: 'heading', label: 'Direction', unit: '°', step: 0.1 }, { id: 'pitch', label: 'Up or down', unit: '°', step: 0.1 }, { id: 'roll', label: 'Tilt', unit: '°', step: 0.1 },
  { id: 'width', label: 'Angle of view', unit: '°', step: 0.5 }, { id: 'height', label: 'Height', unit: 'm', step: 0.5 }, { id: 'lat', label: 'Latitude', unit: '', step: 0.00005 }, { id: 'lon', label: 'Longitude', unit: '', step: 0.00005 },
] as const;
type Field = (typeof FIELDS)[number]['id'];

const STYLE = `
#editor { position: fixed; top: 16px; right: 16px; width: 17rem; box-sizing: border-box; padding: 12px; display: grid; gap: 10px; max-height: calc(100dvh - 120px); overflow: auto; background: #1c1f25ee; border: 1px solid #343944; border-radius: 10px; }
#editor[hidden] { display: none; }
@media (max-width: 760px) { #editor { top: 100px; max-height: calc(100dvh - 330px); } }
#editor p { margin: 0; font-size: 0.85rem; color: #b9c0cc; }
#editor label { display: grid; grid-template-columns: 1fr 7rem 1rem; gap: 6px; align-items: center; }
#editor .caption { grid-template-columns: 1fr; gap: 4px; }
#editor textarea { resize: vertical; min-height: 2.8em; }
#editor input, #editor select, #editor textarea { font: inherit; color: inherit; background: #2a2e36; border: 1px solid #414753; border-radius: 6px; padding: 3px 6px; min-width: 0; width: 100%; box-sizing: border-box; }
#editor .row { display: flex; flex-wrap: wrap; gap: 8px; }
`;
const degrees = (radians: number) => (radians * 180) / Math.PI;
const VIEW_KEY = /Mac|iPhone|iPad/.test(navigator.platform) ? 'Cmd' : 'Ctrl';
const isUncertain = ({ directionFrom, closeUp }: TerrainPhoto) => !closeUp && (directionFrom === 'compass' || directionFrom === 'none');

export interface Editor { readonly open: boolean; /** Applies a number that is still being typed. */ finish(): Promise<void>; toggle(): void; close(): void }

/** `onChange` is told after every correction, and `onToggle` when the panel opens or closes, which changes how strongly photos are shown. */
export function createEditor(viewer: Viewer, terrainOf: () => TerrainLayer | undefined, onChange: () => void, onToggle: () => void): Editor {
  const panel = document.createElement('section'), make = <K extends keyof HTMLElementTagNameMap>(tag: K, properties: object = {}): HTMLElementTagNameMap[K] => Object.assign(document.createElement(tag), properties);
  panel.id = 'editor';
  panel.hidden = true;
  panel.setAttribute('aria-label', 'Correct photos');
  const choice = make('select', { ariaLabel: 'Photo' }), help = make('p'), inputs = new Map<Field, HTMLInputElement>();
  const fields = make('div');
  fields.style.cssText = 'display: grid; gap: 6px';
  for (const { id, label, unit, step } of FIELDS) {
    const row = make('label'), input = make('input', { type: 'number', step: String(step), oninput: () => { if (terrain) typing = { field: id, index: terrain.currentPhoto }; }, onchange: () => void finish() });
    inputs.set(id, input);
    row.append(label, input, unit);
    fields.append(row);
  }
  const closeUp = make('input', { type: 'checkbox', onchange: () => { if (terrain && current()) terrain.adjustPhoto(terrain.currentPhoto, { closeUp: closeUp.checked }); } }), closeUpRow = make('label', { title: 'Shows something nearby rather than the landscape. It then stands on the map as a card.' });
  closeUpRow.append('Close-up', closeUp);
  fields.append(closeUpRow);
  // Kept as it is typed, so that saving cannot miss it.
  const caption = make('textarea', { rows: 2, placeholder: 'Shown with the photo', oninput: () => {
    const photo = current(), text = caption.value.trim() || undefined;
    if (!terrain || !photo) return;
    const original = originals.get(photo);
    if (original) original.caption = text; // Undo is for the position and direction
    terrain.adjustPhoto(terrain.currentPhoto, { caption: text });
  } }), captionRow = make('label', { className: 'caption' });
  captionRow.append('Caption', caption);
  fields.prepend(captionRow);
  const place = make('button', { type: 'button', textContent: 'Place on map', onclick: () => void placeOnMap() });
  const undo = make('button', { type: 'button', textContent: 'Undo', title: 'Put this photo back as it was', onclick: () => restore() }), done = make('button', { type: 'button', textContent: 'Done', onclick: () => editor.close() });
  const row = make('div', { className: 'row' });
  row.append(place, undo, done);
  panel.append(choice, help, fields, row);
  document.head.append(make('style', { textContent: STYLE }));
  document.body.append(panel);

  let terrain: TerrainLayer | undefined, strengthBefore = 1, routeTimer = 0;
  /** The field being typed in, and the photo it is meant for, which may no longer be the current one. */
  let typing: { field: Field; index: number } | null = null;
  const originals = new Map<TerrainPhoto, TerrainPhoto>();
  const current = () => (terrain && terrain.currentPhoto >= 0 ? terrain.manifest.photos[terrain.currentPhoto] : undefined);
  const name = (photo: TerrainPhoto, index: number) => `${isUncertain(photo) ? '⚠ ' : ''}${index + 1}. ${photo.time?.slice(0, 16).replace('T', ' ') ?? photo.name}${photo.directionFrom === 'manual' ? ' ✎' : ''}`;

  function refresh() {
    if (!terrain) return;
    const photo = current(), { photos } = terrain.manifest;
    choice.replaceChildren(new Option('Choose a photo…', '-1'), ...photos.map((item, index) => new Option(name(item, index), String(index))));
    choice.value = String(terrain.currentPhoto);
    const uncertain = photos.filter(isUncertain).length;
    help.textContent = photo ? `Drag the photo until it fits the terrain. Shift + drag tilts it, ${VIEW_KEY} + drag looks around, the wheel changes its size, and W A S D walk (with Shift faster).`
      : uncertain ? `${uncertain} photo${uncertain > 1 ? 's' : ''} marked ⚠ could not be matched to the terrain.` : 'All photos were matched to the terrain.';
    fields.style.display = photo ? 'grid' : 'none';
    place.hidden = !photo;
    undo.hidden = !photo || JSON.stringify(photo) === JSON.stringify(originals.get(photo) ?? photo);
    if (!photo) return;
    closeUp.checked = Boolean(photo.closeUp);
    if (document.activeElement !== caption) caption.value = photo.caption ?? '';
    const { orientation, lens } = photo, width = lens.projection === 'perspective' ? 2 * degrees(Math.atan(0.5 / lens.focal!)) : lens.width!;
    const values: Record<Field, string> = { heading: orientation.heading.toFixed(1), pitch: orientation.pitch.toFixed(1), roll: orientation.roll.toFixed(1), width: width.toFixed(1), height: photo.height.toFixed(1), lat: photo.lat.toFixed(5), lon: photo.lon.toFixed(5) };
    for (const [id, input] of inputs) if (document.activeElement !== input) input.value = values[id];
  }

  /** Remember how a photo was before its first correction. */
  function remember(photo: TerrainPhoto) {
    if (!originals.has(photo)) originals.set(photo, structuredClone(photo));
    if (!before.has(photo)) before.set(photo, `${photo.lon} ${photo.lat}`);
  }

  async function finish() {
    if (!typing) return;
    const { field, index } = typing;
    typing = null;
    await apply(field, inputs.get(field)!.valueAsNumber, index);
  }

  async function apply(field: Field, value: number, index: number) {
    const photo = terrain?.manifest.photos[index];
    if (!terrain || !photo || !Number.isFinite(value)) return refresh();
    const { orientation, lens } = photo;
    if (field === 'lat' || field === 'lon') await terrain.movePhoto(index, { lon: photo.lon, lat: photo.lat, [field]: value }).catch((error: Error) => { help.textContent = error.message; });
    else if (field === 'height') terrain.adjustPhoto(index, { height: value });
    else if (field !== 'width') terrain.adjustPhoto(index, { orientation: { ...orientation, [field]: field === 'heading' ? ((value % 360) + 360) % 360 : value } });
    else if (lens.projection === 'perspective' && value > 1 && value < 170) terrain.adjustPhoto(index, { lens: { ...lens, focal: 0.5 / Math.tan((value * Math.PI) / 360) } });
    else if (lens.projection === 'equirectangular' && value > 1 && value <= 360) { const scale = value / lens.width!; terrain.adjustPhoto(index, { lens: { ...lens, width: value, height: lens.height! * scale, top: lens.top! * scale } }); }
  }

  async function placeOnMap() {
    const layer = terrain, index = layer?.currentPhoto ?? -1;
    if (!layer || index < 0) return;
    layer.leave();
    help.textContent = 'Click where the photo was taken. You can move the map first. Escape cancels.';
    const chosen = await layer.pickPlace();
    if (layer !== terrain) return;
    if (chosen) await layer.movePhoto(index, chosen).catch((error: Error) => { help.textContent = error.message; });
    await layer.goTo(index);
  }

  function restore() {
    const photo = current(), original = photo && originals.get(photo);
    if (!terrain || !original) return;
    terrain.adjustPhoto(terrain.currentPhoto, { closeUp: false, ...structuredClone(original) });
    refresh();
  }

  /** Walks the route again through the photos of a hike. */
  async function redrawRoute(layer: TerrainLayer, hike: number) {
    const { photos, trails, streets } = layer.manifest, stops = photos.filter((photo) => photo.hike === hike), points = routeThrough(stops, [...trails, ...(streets?.main ?? []), ...(streets?.side ?? [])]);
    const heights = await Promise.all(points.map((point) => layer.groundAt(point)));
    layer.setRoute(hike, points.flatMap(({ lon, lat }, i) => [Number(lon.toFixed(6)), Number(lat.toFixed(6)), Number((heights[i] || 0).toFixed(1))]));
    onChange();
  }

  const before = new Map<TerrainPhoto, string>();
  const edited = (index: number) => {
    const layer = terrain!, photo = layer.manifest.photos[index], where = `${photo.lon} ${photo.lat}`;
    if (before.get(photo) !== where) {
      before.set(photo, where);
      clearTimeout(routeTimer);
      routeTimer = setTimeout(() => void redrawRoute(layer, photo.hike), 600) as unknown as number;
    }
    refresh();
    onChange();
  };

  choice.onchange = () => { const index = Number(choice.value); if (index >= 0) void terrain?.goTo(index); else terrain?.leave(); };
  viewer.on('photochange', () => {
    void finish();
    if (document.activeElement instanceof HTMLElement && fields.contains(document.activeElement)) document.activeElement.blur(); // to show what the next photo has
    const photo = current();
    if (terrain && photo) { remember(photo); before.set(photo, `${photo.lon} ${photo.lat}`); }
    refresh();
  });

  const editor: Editor = {
    get open() { return !panel.hidden; },
    finish,
    toggle() {
      if (editor.open) return editor.close();
      terrain = terrainOf();
      if (!terrain) return;
      strengthBefore = terrain.photoOpacity;
      terrain.photoOpacity = 0.55;
      terrain.editing = true;
      terrain.onEdit = edited;
      const photo = current();
      if (photo) remember(photo);
      panel.hidden = false;
      refresh();
      onToggle();
    },
    close() {
      void finish();
      panel.hidden = true;
      if (!terrain) return;
      terrain.photoOpacity = strengthBefore;
      terrain.editing = false;
      terrain.onEdit = () => {};
      terrain = undefined;
      originals.clear();
      onToggle();
    },
  };
  return editor;
}
