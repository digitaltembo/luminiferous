/** Right-click the terrain to see how high and how far away it is there. */
import type { TerrainLayer } from '@luminiferous/view';

const IS_MAC = /Mac/.test(navigator.platform), STILL = 5, MARGIN = 8;

export function tellSpots(canvas: HTMLElement, box: HTMLElement, terrainOf: () => TerrainLayer | undefined): void {
  const close = () => { box.hidden = true; };
  const tell = ({ clientX, clientY }: MouseEvent) => {
    const place = terrainOf()?.probe(clientX, clientY);
    if (!place) return; // the sky
    const { height, distance } = place;
    box.textContent = `${height.toFixed(0)} m above sea level\n${distance < 1000 ? `${distance.toFixed(0)} m` : `${(distance / 1000).toFixed(1)} km`} away`;
    box.hidden = false;
    box.style.left = `${Math.max(MARGIN, Math.min(clientX, innerWidth - box.offsetWidth - MARGIN))}px`;
    box.style.top = `${Math.max(MARGIN, clientY + box.offsetHeight + MARGIN > innerHeight ? clientY - box.offsetHeight : clientY)}px`;
  };

  // Dragging with the right button moves the map, so wait to see whether it is a click.
  let pressed: { x: number; y: number } | null = null;
  canvas.addEventListener('pointerdown', (event) => { pressed = event.button === 2 || (IS_MAC && event.button === 0 && event.ctrlKey) ? { x: event.clientX, y: event.clientY } : null; }, { capture: true });
  canvas.addEventListener('pointerup', (event) => {
    if (pressed && Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y) <= STILL) tell(event);
    pressed = null;
  });
  canvas.addEventListener('contextmenu', (event) => {
    if (!terrainOf()) return;
    event.preventDefault();
    if ((event as PointerEvent).pointerType === 'touch') tell(event); // held down
  });
  for (const type of ['pointerdown', 'wheel', 'keydown', 'resize', 'blur']) addEventListener(type, close, { capture: true, passive: true });
}
