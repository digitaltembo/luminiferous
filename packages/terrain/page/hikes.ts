/** The list of hikes, with a checkbox to show each and a button to fly to it. Hidden if there is only one. */
import type { TerrainLayer } from '@luminiferous/view';

export function listHikes(list: HTMLElement, terrain: TerrainLayer | null): void {
  list.hidden = !terrain || terrain.hikes.length < 2;
  if (!terrain || list.hidden) { list.replaceChildren(); return; }
  list.replaceChildren(...terrain.hikes.map((hike, index) => {
    const item = document.createElement('li'), show = document.createElement('input'), name = document.createElement('button');
    Object.assign(show, { type: 'checkbox', checked: terrain.isHikeVisible(index), onchange: () => terrain.setHikeVisible(index, show.checked) });
    show.setAttribute('aria-label', `Show ${hike.title}`);
    show.style.accentColor = `#${terrain.hikeColor(index).toString(16).padStart(6, '0')}`;
    Object.assign(name, { type: 'button', textContent: hike.title, title: hike.date && hike.date !== hike.title ? hike.date : 'Fly to this hike' });
    name.style.borderLeft = `5px solid ${show.style.accentColor}`;
    name.onclick = () => { if (!show.checked) show.click(); void terrain.viewHike(index); };
    item.append(show, name);
    return item;
  }));
}

/** Bring the checkboxes in step after a link has hidden or shown hikes. */
export function syncHikes(list: HTMLElement, terrain: TerrainLayer): void {
  list.querySelectorAll('input').forEach((show, index) => { show.checked = terrain.isHikeVisible(index); });
}
