/** The list of hikes, with a checkbox to show each and a button that flies to it, and when pressed again to its first photo. Hidden if there is only one. */
import type { TerrainLayer } from '@luminiferous/view';

export function listHikes(list: HTMLElement, terrain: TerrainLayer | null): void {
  list.hidden = !terrain || terrain.hikes.length < 2;
  if (!terrain || list.hidden) { list.replaceChildren(); return; }
  list.replaceChildren(...terrain.hikes.map((hike, index) => {
    const item = document.createElement('li'), show = document.createElement('input'), name = document.createElement('button');
    Object.assign(show, { type: 'checkbox', checked: terrain.isHikeVisible(index), onchange: () => terrain.setHikeVisible(index, show.checked) });
    show.setAttribute('aria-label', `Show ${hike.title}`);
    show.style.accentColor = `#${terrain.hikeColor(index).toString(16).padStart(6, '0')}`;
    Object.assign(name, { type: 'button', textContent: hike.title, title: `${hike.date && hike.date !== hike.title ? `${hike.date}. ` : ''}Click to see all of it, and again for its first photo` });
    name.style.borderLeft = `5px solid ${show.style.accentColor}`;
    name.onclick = () => { if (!show.checked) show.click(); if (terrain.viewedHike === index) void terrain.goTo(terrain.manifest.photos.findIndex((photo) => photo.hike === index)); else void terrain.viewHike(index); };
    item.append(show, name);
    return item;
  }));
}

/** Bring the checkboxes in step after a link has hidden or shown hikes. */
export function syncHikes(list: HTMLElement, terrain: TerrainLayer): void {
  list.querySelectorAll('input').forEach((show, index) => { show.checked = terrain.isHikeVisible(index); });
}

/** What to say about a photo: its number, when it was taken and how high. */
export function describePhoto({ manifest: { photos, hikes } }: TerrainLayer, index: number): string {
  const { time, height } = photos[index];
  return [`${index + 1} of ${photos.length}`, time && `${hikes.length > 1 ? `${time.slice(0, 10)} ` : ''}${time.slice(11, 16)}`, `${Math.round(height)} m`].filter(Boolean).join(' · ');
}
