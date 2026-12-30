/** The page exported with every hike. It only shows; the part of its address after `#` follows the view, for sharing. */
import { describePhoto, listHikes, syncHikes } from './hikes.ts';
import { tellSpots } from './spot.ts';

const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

try {
  // Loaded here rather than at the top, so that failing to is reported.
  const { TerrainLayer, Viewer } = await import('@luminiferous/view').catch((cause) => { throw new Error('Could not load the viewer. Check your internet connection and reload.', { cause }); });
  const [viewer, terrain] = await Promise.all([Viewer.create(element('stage')), TerrainLayer.open('terrain.json')]);
  const { manifest } = terrain, summary = `${terrain.photoCount} photos. Choose a camera to see its photo.`;
  document.title = element('title').textContent = manifest.title;
  element('caption').textContent = summary;
  element('credits').append(...manifest.attribution.map(({ text, url }) => Object.assign(document.createElement('a'), { textContent: text, href: url, target: '_blank', rel: 'noopener' })));
  element('tools').hidden = false;
  listHikes(element('hikes'), terrain);
  element('menu').hidden = element('hikes').hidden;
  element('menu-name').textContent = manifest.streets ? 'Trips' : 'Hikes';
  viewer.on('photochange', ({ index }) => {
    element('strength-label').hidden = index < 0;
    element('words').textContent = manifest.photos[index]?.caption ?? '';
    element('caption').textContent = index < 0 ? summary : describePhoto(terrain, index);
  });
  element('previous').onclick = () => void terrain.step('left');
  element('next').onclick = () => void terrain.step('right');
  element('overview').onclick = () => { if (terrain.currentPhoto >= 0) terrain.leave(); else void viewer.resetView(); };
  element('cameras').onchange = (event) => { terrain.showCameras = (event.target as HTMLInputElement).checked; };
  element('trails').onchange = (event) => { terrain.showTrails = (event.target as HTMLInputElement).checked; };
  element('trails-name').textContent = manifest.streets ? 'Streets' : 'Trails';
  element('buildings-label').hidden = !terrain.hasBuildings;
  element('buildings').onchange = (event) => { terrain.showBuildings = (event.target as HTMLInputElement).checked; };
  element('names').onchange = (event) => { terrain.showNames = (event.target as HTMLInputElement).checked; };
  element('strength').oninput = (event) => { terrain.photoOpacity = Number((event.target as HTMLInputElement).value); };
  viewer.on('viewchange', () => {
    syncHikes(element('hikes'), terrain);
    element<HTMLInputElement>('cameras').checked = terrain.showCameras;
    element<HTMLInputElement>('trails').checked = terrain.showTrails;
    element<HTMLInputElement>('names').checked = terrain.showNames;
    element<HTMLInputElement>('buildings').checked = terrain.showBuildings;
    element<HTMLInputElement>('strength').value = String(terrain.photoOpacity);
  });
  tellSpots(viewer.canvas, element('spot'), () => terrain);
  viewer.add(terrain);
  viewer.followAddress();
  Object.assign(globalThis, { viewer, terrain });
} catch (error) {
  console.error(error);
  element('caption').textContent = location.protocol === 'file:' ? 'Browsers cannot show this from a file. Serve the folder, for example with: npx serve' : (error as Error).message;
}
