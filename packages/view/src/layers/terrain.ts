import {
  Box3, BufferAttribute, BufferGeometry, CanvasTexture, Color, DoubleSide, FogExp2, Group, MathUtils, Matrix4, Mesh, MeshBasicMaterial, MeshBasicNodeMaterial,
  Object3D, Quaternion, Raycaster, Sprite, SpriteMaterial, SRGBColorSpace, Texture, Vector2, Vector3, type PerspectiveCamera,
} from 'three/webgpu';
import { attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, color, float, mix, normalize, normalWorldGeometry, screenSize, select, smoothstep, vec2, vec4 } from 'three/tsl';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { directionAt, rotation, type Lens, type Orientation } from '../terrain/camera.ts';
import { TERRAIN_FORMAT, type Line, type TerrainHike, type TerrainManifest, type TerrainBuilding, type TerrainPhoto, type TerrainPlace, type TileEntry } from '../terrain/format.ts';
import { destination, LocalFrame, type LonLat } from '../terrain/geo.ts';
import type { FrameInfo, Layer, View, PhotoVisit } from '../types.ts';
import type { Link } from '../link.ts';
import type { Viewer } from '../viewer.ts';
import { buildingMeshes } from './buildings.ts';
import { TerrainTiles, type ReadFile } from './terrain-tiles.ts';

/** For the hikes in turn. Yellow is left for photos of uncertain direction. */
const HIKE_COLORS = [0xff5a36, 0x2f6bff, 0xd93ad0, 0x12c4d6, 0x7a2fe0, 0xff94b4, 0x1c3a8a, 0xffffff];

const HAZE = 0xafcbe8, ZENITH = 0x2f6fbd;
/** Distance in metres at which haze hides about two thirds. */
const HAZE_DISTANCE = 75000;
const FADE_SECONDS = 0.5;
/** Where photos are shown, in metres from the eye. Any distance looks the same from there. */
const PICTURE_DISTANCE = 100;
/** Size of the camera symbols relative to their distance, and their limits in metres. */
const SYMBOL_ANGLE = 0.07, SMALLEST_SYMBOL = 1.5, LARGEST_SYMBOL = 900;
/** Ground closer than this is not drawn under a photo: a few metres' error would let a crest hide the view that the photo shows. */
const PHOTO_CLEARANCE = 60;
/** A photo shown more strongly than this hides the cameras behind it. */
const OPAQUE = 0.85;
/** Full-size photos to keep in memory. Others load again when they are visited. */
const MOST_PICTURES = 4;
/** A close-up fills less of the view than other photos, to leave room for where it was taken. */
const CLOSE_UP_ROOM = 1.45;
const PANORAMA_FOV = 65, LABEL_PIXELS = 15;

interface Station {
  photo: TerrainPhoto;
  position: Vector3;
  quaternion: Quaternion;
  symbol: Group;
  head: Group;
  wire: MeshBasicMaterial;
  face: Mesh<BufferGeometry, MeshBasicMaterial>;
  /** What can be clicked: the whole pyramid, as the face alone is thin from the side. Never drawn. */
  target: Mesh<BufferGeometry, MeshBasicMaterial>;
  picture?: Mesh<BufferGeometry, MeshBasicMaterial>;
  loading?: Promise<void>;
  opacity: number;
  /** Rises with each visit. */
  visited: number;
}

interface Label { place: TerrainPlace; anchor: Vector3; sprite: Sprite; width: number; height: number; /** Behind a mountain when last checked. */ hidden: boolean; checked: boolean }

/** One or more hikes: terrain, trails and place names, with every photo where and how it was taken. */
export class TerrainLayer implements Layer {
  readonly kind = 'terrain';
  readonly navigation = 'orbit' as const;
  readonly object = new Group();
  readonly bounds: Box3;
  readonly initialView: View;
  readonly manifest: TerrainManifest;
  private frame: LocalFrame;
  private tiles: TerrainTiles;
  /** Gives the files named by the manifest. */
  read: ReadFile;
  private stations: Station[] = [];
  private symbols = new Group();
  private trails = new Group();
  private buildings = new Group();
  /** Tiles that take over once they are loaded. */
  private nextTiles: TerrainTiles | null = null;
  private routes: Object3D[] = [];
  private hidden = new Set<number>();
  private names = new Group();
  private labels: Label[] = [];
  private viewer?: Viewer;
  private currentIndex = -1;
  private viewedIndex = -1;
  private hovered = -1;
  private strength = 1;
  private isEditing = false;
  /** While a photo is dragged: where from, and how it was turned then. */
  private grabbed: { x: number; y: number; orientation: Orientation } | null = null;
  private placing: ((place: LonLat | null) => void) | null = null;
  /** Called after each change to a photo in editing mode. */
  onEdit: (index: number) => void = () => {};
  private disposed = false;
  private visits = 0;
  private cleanup: (() => void)[] = [];
  private lastEye = new Vector3(Infinity, 0, 0);
  private unchecked = false;

  /** `read` gives the files named by the manifest. */
  constructor(manifest: TerrainManifest, read: ReadFile) {
    if (manifest.format !== TERRAIN_FORMAT) throw new Error('Not a terrain manifest.');
    if (manifest.version !== 1) throw new Error(`Unsupported terrain version ${manifest.version}.`);
    this.manifest = manifest;
    this.read = read;
    this.frame = new LocalFrame(manifest.origin);
    this.tiles = new TerrainTiles(manifest, this.frame, read);
    this.tiles.onLoad = this.onTile;
    if (manifest.streets?.side.length) this.trails.add(this.ribbon(manifest.streets.side, 0xe9e7df, 1.3, 1, 4, 5));
    if (manifest.streets?.main.length) this.trails.add(this.ribbon(manifest.streets.main, 0xffffff, 2.4, 1, 4.5, 9));
    if (manifest.trails.length) this.trails.add(this.ribbon(manifest.trails, 0xf5e9c8, 1.4, 0.55));
    this.routes = manifest.hikes.map((_, index) => this.routeRibbon(index));
    if (this.routes.length) this.trails.add(...this.routes);
    for (const place of manifest.places) this.labels.push(this.label(place));
    this.stations = manifest.photos.map((photo, index) => this.station(photo, index));
    this.object.add(this.tiles.object, this.buildings, this.trails, this.names, this.symbols);

    this.bounds = this.stations.length ? new Box3().setFromPoints(this.stations.map(({ position }) => position)) : new Box3(new Vector3(-1000, 0, -1000), new Vector3(1000, 1000, 1000));
    this.initialView = viewOver(this.bounds).view;
    void this.loadThumbnails();
    if (manifest.buildings) this.loadBuildings(manifest.buildings).catch(console.warn);
  }

  private onTile = () => { for (const label of this.labels) label.checked = false; this.viewer?.requestRender(); };

  /** Draw other tiles, such as the same ones with aerial pictures. Photos, corrections and the view stay. `read` replaces the way to get files. */
  setTiles(tiles: TileEntry[], imageType: string, read: ReadFile): void {
    Object.assign(this.manifest, { tiles, imageType });
    this.read = read;
    this.dropNextTiles();
    this.nextTiles = new TerrainTiles(this.manifest, this.frame, read);
    this.nextTiles.object.visible = false;
    this.nextTiles.onLoad = this.onTile;
    this.object.add(this.nextTiles.object);
    this.viewer?.requestRender();
  }

  private dropNextTiles() {
    if (!this.nextTiles) return;
    this.object.remove(this.nextTiles.object);
    this.nextTiles.dispose();
    this.nextTiles = null;
  }

  /** Open a terrain directory by the address of its `terrain.json`. Tiles and photos load as they are needed. */
  static async open(url: string | URL, signal?: AbortSignal): Promise<TerrainLayer> {
    const base = new URL(url, globalThis.location?.href), get = async (address: URL) => {
      const response = await fetch(address, { signal });
      if (!response.ok) throw new Error(`Could not load ${address.pathname}: ${response.status}`);
      return response;
    };
    return new TerrainLayer(await (await get(base)).json() as TerrainManifest, async (path) => (await get(new URL(path, base))).blob());
  }

  get photoCount(): number { return this.stations.length; }
  /** Index of the photo being viewed, or −1. */
  get currentPhoto(): number { return this.currentIndex; }
  photoName(index: number): string { return this.stations[index].photo.name; }

  /**
   * Whether photos can be corrected. While one is shown, dragging then turns it over the terrain, with Shift tilts it sideways, with Ctrl or Cmd turns the view instead,
   * the wheel changes its angle of view, and W, A, S and D walk (with Shift in larger steps).
   */
  get editing(): boolean { return this.isEditing; }
  set editing(on: boolean) { this.isEditing = on; this.grabbed = null; if (!on) this.finishPlacing(null); }

  /** Correct a photo. The manifest changes with it, so save that to keep the correction. */
  adjustPhoto(index: number, { closeUp, ...change }: Omit<Partial<TerrainPhoto>, 'closeUp'> & { closeUp?: boolean }): void {
    if (closeUp !== undefined && closeUp !== Boolean(this.stations[index].photo.closeUp)) this.setCloseUp(index, closeUp);
    const station = this.stations[index], { photo } = station, moves = change.lon !== undefined || change.lat !== undefined || change.height !== undefined;
    if (moves) delete photo.moved;
    Object.assign(photo, (change.orientation || change.lens) && { directionFrom: 'manual' }, change);
    const { position, quaternion } = this.poseOf(photo), { symbol, head, wire, picture } = station;
    station.position.copy(position);
    station.quaternion.copy(quaternion);
    symbol.position.copy(position);
    head.quaternion.copy(quaternion);
    wire.color.set(this.wireColor(photo));
    if (picture) {
      picture.position.copy(position);
      picture.quaternion.copy(quaternion);
      if (change.lens) { picture.geometry.dispose(); picture.geometry = pictureSurface(photo.lens); }
    }
    const { viewer } = this;
    if (moves && viewer && index === this.currentIndex) void viewer.flyTo({ position: position.clone(), quaternion: viewer.camera.quaternion.clone(), fov: viewer.camera.fov }, { look: true, seconds: 0.2 });
    viewer?.requestRender();
    this.onEdit(index);
  }

  private setCloseUp(index: number, closeUp: boolean) {
    const old = this.stations[index], { photo } = old;
    if (closeUp) photo.closeUp = true; else delete photo.closeUp;
    this.symbols.remove(old.symbol);
    const station = this.station(photo, index), { map } = old.face.material;
    Object.assign(station, { picture: old.picture, loading: old.loading, opacity: old.opacity, visited: old.visited });
    if (map) { station.face.material.map = map; station.face.material.color.set(0xffffff); }
    old.symbol.traverse((node) => { if (node instanceof Mesh) { node.geometry.dispose(); (node.material as MeshBasicMaterial).dispose(); } });
    this.stations[index] = station;
    if (index === this.currentIndex) void this.viewer?.flyTo(this.viewOf(station), { look: true, seconds: 0.4 });
  }

  /** Put a photo elsewhere, as high above the ground as it was. */
  async movePhoto(index: number, place: LonLat): Promise<void> {
    const { photo } = this.stations[index], [before, after] = await Promise.all([this.groundAt(photo), this.groundAt(place)]);
    if (Number.isNaN(after)) throw new Error('That is outside the terrain.');
    const above = photo.height - before;
    this.adjustPhoto(index, { lon: place.lon, lat: place.lat, height: after + (above > 0.5 && above < 500 ? above : 1.7) });
  }

  /** Height above sea level from the finest terrain there is, loading it if necessary. */
  groundAt(place: LonLat): Promise<number> { return this.tiles.groundAt(place); }

  /** Wait for a click on the terrain. Escape, or another call, gives null. */
  pickPlace(): Promise<LonLat | null> {
    this.finishPlacing(null);
    if (this.viewer) this.viewer.canvas.style.cursor = 'crosshair';
    return new Promise((resolve) => { this.placing = resolve; });
  }

  private finishPlacing(place: LonLat | null) {
    const { placing } = this;
    if (!placing) return;
    this.placing = null;
    if (this.viewer) this.viewer.canvas.style.cursor = '';
    placing(place);
  }

  /** Replace the way walked on a hike, for example after moving its photos. */
  setRoute(index: number, route: Line): void {
    this.manifest.hikes[index].route = route;
    const old = this.routes[index], ribbon = this.routeRibbon(index);
    ribbon.visible = old.visible;
    this.trails.remove(old);
    if (old instanceof Mesh) { old.geometry.dispose(); (old.material as MeshBasicNodeMaterial).dispose(); }
    this.trails.add(ribbon);
    this.routes[index] = ribbon;
    this.viewer?.requestRender();
  }

  get hikes(): readonly TerrainHike[] { return this.manifest.hikes; }
  /** Colour of a hike's route, as 0xrrggbb. */
  hikeColor(index: number): number { return HIKE_COLORS[index % HIKE_COLORS.length]; }
  isHikeVisible(index: number): boolean { return !this.hidden.has(index); }
  /** Show or hide a hike's route and photos. */
  setHikeVisible(index: number, visible: boolean): void {
    if (visible) this.hidden.delete(index); else this.hidden.add(index);
    this.routes[index].visible = visible;
    if (!visible && this.stations[this.currentIndex]?.photo.hike === index) this.leave();
    this.viewer?.requestRender();
  }
  /** Index of the hike that `viewHike` went to last, or −1 after visiting a photo or going back to the start. */
  get viewedHike(): number { return this.viewedIndex; }
  /** Fly to where a whole hike can be seen. */
  async viewHike(index: number): Promise<void> {
    const box = new Box3().setFromPoints(this.stations.filter(({ photo }) => photo.hike === index).map(({ position }) => position));
    if (box.isEmpty()) return;
    const { view, target } = viewOver(box);
    this.forgetPhoto();
    this.viewedIndex = index;
    await this.viewer?.flyTo(view, { target });
  }

  get showCameras(): boolean { return this.symbols.visible; }
  set showCameras(visible: boolean) { this.symbols.visible = visible; this.viewer?.requestRender(); }
  get showTrails(): boolean { return this.trails.visible; }
  set showTrails(visible: boolean) { this.trails.visible = visible; this.viewer?.requestRender(); }
  get hasBuildings(): boolean { return this.manifest.buildings !== undefined; }
  get showBuildings(): boolean { return this.buildings.visible; }
  set showBuildings(visible: boolean) { this.buildings.visible = visible; this.viewer?.requestRender(); }
  get showNames(): boolean { return this.names.visible; }
  set showNames(visible: boolean) { this.names.visible = visible; this.viewer?.requestRender(); }
  /** How strongly the current photo covers the terrain, from 0 to 1. */
  get photoOpacity(): number { return this.strength; }
  set photoOpacity(value: number) { this.strength = MathUtils.clamp(value, 0, 1); this.viewer?.requestRender(); this.applyOpacity(); }

  get shown(): Pick<Link, 'hidden' | 'opacity'> {
    const hidden = [this.showCameras ? '' : 'c', this.showTrails ? '' : 't', this.showNames ? '' : 'n', this.showBuildings ? '' : 'b', ...[...this.hidden].sort((a, b) => a - b).map((index) => String(index + 1))].filter(Boolean);
    return { hidden, opacity: this.strength < 1 ? this.strength : undefined };
  }
  set shown({ hidden = [], opacity = 1 }: Pick<Link, 'hidden' | 'opacity'>) {
    this.showCameras = !hidden.includes('c');
    this.showTrails = !hidden.includes('t');
    this.showNames = !hidden.includes('n');
    this.showBuildings = !hidden.includes('b');
    this.hikes.forEach((_, index) => { if (this.isHikeVisible(index) === hidden.includes(String(index + 1))) this.setHikeVisible(index, !this.isHikeVisible(index)); });
    this.photoOpacity = opacity;
  }

  readonly places = {
    write: ({ x, y, z }: Vector3): [number, number, number] => { const { lat, lon, height } = this.frame.toGeo([x, y, z]); return [lat, lon, height]; },
    read: ([lat, lon, height]: [number, number, number]) => new Vector3(...this.frame.toLocal({ lat, lon }, height)),
    decimals: [5, 5, 0], // about a metre
  };

  /** Height of the ground, as far as it is loaded. */
  heightAt(x: number, z: number): number { return this.tiles.heightAt(x, z); }

  attach(viewer: Viewer): void {
    this.viewer = viewer;
    const { scene, canvas } = viewer, { fog, backgroundNode } = scene;
    scene.fog = new FogExp2(HAZE, 1 / HAZE_DISTANCE);
    scene.backgroundNode = mix(color(HAZE), color(ZENITH), smoothstep(-0.02, 0.45, normalWorldGeometry.y));
    this.cleanup.push(() => { scene.fog = fog; scene.backgroundNode = backgroundNode; });
    let downX = 0, downY = 0;
    const listen = <K extends keyof HTMLElementEventMap>(type: K, handler: (event: HTMLElementEventMap[K]) => void) => {
      canvas.addEventListener(type, handler, { capture: true });
      this.cleanup.push(() => canvas.removeEventListener(type, handler, { capture: true }));
    };
    listen('pointerdown', (event) => {
      downX = event.clientX;
      downY = event.clientY;
      if (!this.adjusting() || event.button !== 0) return;
      if (event.ctrlKey || event.metaKey) {
        if (!viewer.turnsOnTheSpot) event.stopImmediatePropagation(); // still on the way, where dragging would leave the photo
        return;
      }
      event.stopImmediatePropagation(); // otherwise the view would turn instead
      canvas.focus();
      canvas.setPointerCapture(event.pointerId);
      this.grabbed = { x: event.clientX, y: event.clientY, orientation: { ...this.stations[this.currentIndex].photo.orientation } };
    });
    listen('pointercancel', () => { this.grabbed = null; });
    listen('contextmenu', (event) => { if (this.adjusting() && event.ctrlKey) event.preventDefault(); }); // Ctrl + click opens it on a Mac
    listen('wheel', (event) => {
      if (!this.adjusting()) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      const { lens } = this.stations[this.currentIndex].photo, scale = Math.exp(-MathUtils.clamp(event.deltaY, -100, 100) * 0.0004);
      if (lens.projection === 'perspective') this.adjustPhoto(this.currentIndex, { lens: { ...lens, focal: MathUtils.clamp(lens.focal! * scale, 0.2, 20) } });
      else if (lens.width! / scale <= 360) this.adjustPhoto(this.currentIndex, { lens: { ...lens, width: lens.width! / scale, height: lens.height! / scale, top: lens.top! / scale } });
    });
    listen('pointerup', (event) => {
      if (this.grabbed) { this.grabbed = null; event.stopImmediatePropagation(); return; }
      if (this.placing) {
        if (event.button !== 0 || Math.hypot(event.clientX - downX, event.clientY - downY) > 5) return;
        const place = this.probe(event.clientX, event.clientY);
        if (place) this.finishPlacing(place);
        return;
      }
      if (this.adjusting()) return; // a click must not go to another photo
      if (event.button !== 0 || event.ctrlKey || Math.hypot(event.clientX - downX, event.clientY - downY) > 5) return; // Ctrl + click is a right click on a Mac
      const hit = this.pick(event);
      if (hit >= 0) void this.goTo(hit);
    });
    listen('pointermove', (event) => {
      if (this.grabbed) { event.stopImmediatePropagation(); this.dragPhoto(event); return; }
      if (event.buttons || this.placing) return;
      const hit = this.pick(event);
      if (hit === this.hovered) return;
      this.hovered = hit;
      canvas.style.cursor = hit >= 0 ? 'pointer' : '';
      viewer.requestRender();
    });
    listen('keydown', (event) => {
      if (event.key === 'Escape') { if (this.placing) this.finishPlacing(null); else this.leave(); }
      const walk = this.adjusting() && !event.metaKey && !event.ctrlKey ? { w: 0, d: 90, s: 180, a: 270 }[event.key.toLowerCase()] : undefined;
      if (walk !== undefined) {
        event.stopImmediatePropagation();
        const forward = viewer.camera.getWorldDirection(new Vector3()), heading = Math.atan2(forward.x, -forward.z) * MathUtils.RAD2DEG;
        this.movePhoto(this.currentIndex, destination(this.stations[this.currentIndex].photo, heading + walk, event.shiftKey ? 20 : 2)).catch(() => {}); // stop at the edge
      }
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
      event.preventDefault();
      event.stopImmediatePropagation(); // otherwise the view would turn as well
      void this.step(event.key === 'ArrowLeft' ? 'left' : 'right');
    });
    this.cleanup.push(viewer.on('interact', () => this.forgetPhoto()), viewer.on('reset', () => { this.viewedIndex = -1; }));
  }

  /** Fly to where a photo was taken and show it over the terrain. From there, dragging looks around. */
  async goTo(index: number, { seconds, turn }: PhotoVisit = {}): Promise<void> {
    const station = this.stations[index], { viewer } = this;
    if (!station || !viewer) return;
    this.currentIndex = index;
    this.viewedIndex = -1;
    station.visited = ++this.visits;
    this.hovered = -1;
    viewer.canvas.style.cursor = '';
    viewer.emit('photochange', { index, name: station.photo.name });
    const distance = viewer.camera.position.distanceTo(station.position);
    const flight = viewer.flyTo(this.viewOf(station), { look: true, turn, arc: Math.min(1500, distance * 0.12), seconds: seconds ?? MathUtils.clamp(0.9 + Math.log10(1 + distance / 100), 1, 3) });
    await Promise.all([this.loadPicture(station), flight]);
  }

  /** To the photo taken before (`left`) or after (`right`), or from the overview to the first or last. */
  async step(direction: 'left' | 'right'): Promise<void> {
    const order = [...this.stations.keys()].filter((index) => this.isHikeVisible(this.stations[index].photo.hike)), count = order.length, change = direction === 'left' ? -1 : 1, at = order.indexOf(this.currentIndex);
    if (count) await this.goTo(order[at < 0 ? (change > 0 ? 0 : count - 1) : (at + change + count) % count]);
  }

  /** Step back from a photo to see where it is. */
  leave(): void {
    const station = this.stations[this.currentIndex];
    if (!station) return;
    this.forgetPhoto();
    const back = new Vector3(0, 0, 1).applyQuaternion(station.quaternion).setY(0).normalize().multiplyScalar(700), position = station.position.clone().add(back).add(new Vector3(0, 450, 0));
    const target = station.position.clone();
    position.y = Math.max(position.y, (this.heightAt(position.x, position.z) || -Infinity) + 150);
    void this.viewer?.flyTo({ position, quaternion: new Quaternion().setFromRotationMatrix(new Matrix4().lookAt(position, target, new Vector3(0, 1, 0))), fov: 55 }, { target });
  }

  private adjusting(): boolean { return this.isEditing && !this.placing && this.currentIndex >= 0; }

  /** Turns the photo so that what was under the pointer stays there. */
  private dragPhoto({ clientX, clientY, shiftKey }: PointerEvent) {
    const { x, y, orientation } = this.grabbed!, turn = (degrees: number) => ((degrees % 360) + 540) % 360 - 180;
    const next = { ...orientation };
    if (shiftKey) {
      const rect = this.viewer!.canvas.getBoundingClientRect(), angle = (px: number, py: number) => Math.atan2(py - rect.top - rect.height / 2, px - rect.left - rect.width / 2) * MathUtils.RAD2DEG;
      next.roll = turn(orientation.roll + angle(clientX, clientY) - angle(x, y));
    } else {
      const from = this.rayThrough(x, y).ray.direction, to = this.rayThrough(clientX, clientY).ray.direction;
      next.heading = (orientation.heading + (Math.atan2(to.x, -to.z) - Math.atan2(from.x, -from.z)) * MathUtils.RAD2DEG + 720) % 360;
      next.pitch = MathUtils.clamp(orientation.pitch + (Math.asin(to.y) - Math.asin(from.y)) * MathUtils.RAD2DEG, -89, 89);
    }
    this.adjustPhoto(this.currentIndex, { orientation: next });
  }

  private forgetPhoto() {
    if (this.currentIndex < 0) return;
    this.currentIndex = -1;
    this.viewer?.emit('photochange', { index: -1, name: '' });
    this.viewer?.requestRender();
  }

  /** What is under a point of the page: its place, height above sea level and distance from the eye. */
  probe(clientX: number, clientY: number): (LonLat & { height: number; distance: number }) | null {
    const { viewer } = this;
    if (!viewer) return null;
    const origin = viewer.camera.position, ray = this.rayThrough(clientX, clientY).ray.direction;
    const below = (distance: number) => origin.y + ray.y * distance - this.heightAt(origin.x + ray.x * distance, origin.z + ray.z * distance);
    for (let near = this.photoCovers() ? PHOTO_CLEARANCE : 0, far = near + 3; far < 300000; near = far, far *= 1.01) {
      const gap = below(far);
      if (Number.isNaN(gap) && far > 1000) return null;
      if (!(gap < 0)) continue;
      for (let i = 0; i < 20; i++) { const middle = (near + far) / 2; if (below(middle) < 0) far = middle; else near = middle; }
      const point = ray.clone().multiplyScalar(far).add(origin);
      return { ...this.frame.toGeo([point.x, point.y, point.z]), distance: far };
    }
    return null;
  }

  update(seconds: number): boolean {
    let moving = this.tiles.update() || this.unchecked;
    if (this.nextTiles) { this.nextTiles.update(); moving = true; }
    this.unchecked = false;
    for (const [index, station] of this.stations.entries()) {
      const target = index === this.currentIndex ? 1 : 0;
      if (!station.picture || station.opacity === target) continue;
      station.opacity = MathUtils.clamp(station.opacity + Math.sign(target - station.opacity) * (seconds / FADE_SECONDS) * (target ? 1 : 3), 0, 1);
      moving = true;
    }
    if (moving) this.applyOpacity();
    return moving;
  }

  beforeRender(camera: PerspectiveCamera, { pixelHeight, pixelRatio }: FrameInfo): void {
    const eye = camera.position, clearance = eye.y - this.heightAt(eye.x, eye.z);
    camera.near = this.photoCovers() ? PHOTO_CLEARANCE : MathUtils.clamp(0.2 * (clearance || 10), 0.3, 300);
    camera.far = 600000;
    camera.updateProjectionMatrix();
    this.tiles.select(camera, pixelHeight);
    if (this.nextTiles) {
      this.nextTiles.select(camera, pixelHeight);
      if (this.nextTiles.idle) {
        this.object.remove(this.tiles.object);
        this.tiles.dispose();
        this.tiles = this.nextTiles;
        this.tiles.object.visible = true;
        this.nextTiles = null;
      }
    }
    for (const [index, { photo, symbol, head, position, face }] of this.stations.entries()) {
      const distance = position.distanceTo(eye), size = MathUtils.clamp(distance * SYMBOL_ANGLE * Math.tan((camera.fov * Math.PI) / 360) * 1.9, SMALLEST_SYMBOL, LARGEST_SYMBOL);
      symbol.visible = this.isHikeVisible(photo.hike) && index !== this.currentIndex && distance > (this.currentIndex < 0 ? 5 : 60);
      if (photo.closeUp) head.quaternion.copy(camera.quaternion); // a card can be read from all sides
      symbol.scale.setScalar(size * (index === this.hovered ? 1.3 : 1));
      face.material.opacity = index === this.hovered ? 1 : 0.92;
    }
    this.arrangeLabels(camera, pixelHeight, pixelRatio);
  }

  private photoCovers(): boolean { return this.currentIndex >= 0 && !this.stations[this.currentIndex].photo.closeUp && this.strength > 0 && this.stations[this.currentIndex].opacity > 0.5; }

  /** Shows the most important names that do not overlap. */
  private arrangeLabels(camera: PerspectiveCamera, pixelHeight: number, pixelRatio: number) {
    if (!this.names.visible) return;
    const tangent = Math.tan((camera.fov * Math.PI) / 360), pixel = (2 * tangent * pixelRatio) / pixelHeight, taken: [number, number, number, number][] = [], view = new Vector3();
    // Looking for mountains in the way takes a while, so wait until the camera rests and do a few at a time.
    const resting = this.lastEye.equals(camera.position);
    this.lastEye.copy(camera.position);
    let checks = resting ? 25 : 0;
    const current = this.stations[this.currentIndex], covered = this.photoCovers();
    if (current?.photo.closeUp && this.strength > 0) taken.push(this.pictureBox(current, camera, pixel)); // names of what a close-up hides would confuse
    for (const label of this.labels) {
      const { sprite, anchor, width, height } = label;
      if (!resting) label.checked = false;
      else if (!label.checked && checks-- > 0) { label.hidden = this.isHidden(anchor, camera.position); label.checked = true; }
      if (!label.checked) this.unchecked = true;
      view.copy(anchor).applyMatrix4(camera.matrixWorldInverse);
      const depth = -view.z, x = view.x / depth / pixel, y = view.y / depth / pixel;
      const box: [number, number, number, number] = [x - width / 2 - 6, y - 3, x + width / 2 + 6, y + height + 3];
      sprite.visible = !label.hidden && depth > 30 && Math.abs(x) * pixel < tangent * camera.aspect * 1.1 && Math.abs(y) * pixel < tangent * 1.1 && !taken.some((other) => box[0] < other[2] && box[2] > other[0] && box[1] < other[3] && box[3] > other[1]);
      if (!sprite.visible) continue;
      taken.push(box);
      // Cameras behind a photo cannot be seen, so they must not cut into names in front of it. Mountains were checked above.
      sprite.material.depthTest = !(covered && label.checked);
      // Nearer to the eye, so that the ground right around the place does not cover the name.
      sprite.position.copy(anchor).lerp(camera.position, 0.03);
      sprite.scale.set(width * pixel * depth * 0.97, height * pixel * depth * 0.97, 1);
    }
  }

  /** Where the current photo is in the view, in pixels from the middle. */
  private pictureBox({ photo: { lens }, quaternion }: Station, camera: PerspectiveCamera, pixel: number): [number, number, number, number] {
    const box: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity], turn = camera.quaternion.clone().invert().multiply(quaternion);
    for (const [u, v] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
      const [x, y, z] = directionAt(lens, u, v), corner = new Vector3(x, -y, -z).applyQuaternion(turn), depth = Math.max(0.05, -corner.z);
      box[0] = Math.min(box[0], corner.x / depth / pixel); box[2] = Math.max(box[2], corner.x / depth / pixel);
      box[1] = Math.min(box[1], corner.y / depth / pixel); box[3] = Math.max(box[3], corner.y / depth / pixel);
    }
    return box;
  }

  private isHidden(anchor: Vector3, eye: Vector3): boolean {
    const distance = anchor.distanceTo(eye), point = new Vector3();
    for (let along = Math.min(20, distance / 2); along < 0.96 * distance; along *= 1.03) {
      point.copy(eye).lerp(anchor, along / distance);
      if (this.heightAt(point.x, point.z) > point.y + 4 + 0.002 * along) return true;
    }
    return false;
  }

  private applyOpacity() {
    for (const { picture, opacity } of this.stations) {
      if (!picture) continue;
      picture.material.opacity = opacity * this.strength;
      picture.visible = picture.material.opacity > 0;
    }
  }

  private viewOf({ photo, position, quaternion }: Station): View {
    const forward = new Vector3(0, 0, -1).applyQuaternion(quaternion), aspect = this.viewer?.camera.aspect ?? 1, { lens } = photo, room = photo.closeUp ? CLOSE_UP_ROOM : 1.04;
    // The eye stays level: the photo is tilted instead, as it was in the hand.
    const level = new Quaternion().setFromRotationMatrix(new Matrix4().lookAt(new Vector3(), forward, new Vector3(0, 1, 0)));
    const tangent = lens.projection === 'perspective' ? Math.max(0.5 / (lens.focal! * lens.aspect), 0.5 / lens.focal! / aspect) * room : Math.tan((PANORAMA_FOV * Math.PI) / 360);
    return { position: position.clone(), quaternion: level, fov: Math.min(100, 2 * Math.atan(tangent) * MathUtils.RAD2DEG) };
  }

  private poseOf(photo: TerrainPhoto): { position: Vector3; quaternion: Quaternion } {
    const position = new Vector3(...this.frame.toLocal(photo, photo.height)), R = rotation(photo.orientation);
    // Photos use +Z forward, +Y down; three cameras look along −Z with +Y up.
    const quaternion = new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(new Vector3(R[0], R[1], R[2]), new Vector3(-R[3], -R[4], -R[5]), new Vector3(-R[6], -R[7], -R[8])));
    const [east, up, south] = this.frame.axesAt(photo).map((axis) => new Vector3(...axis));
    quaternion.premultiply(new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(east, up, south)));
    return { position, quaternion };
  }

  private wireColor({ directionFrom, hike, closeUp }: TerrainPhoto): number {
    return !closeUp && (directionFrom === 'compass' || directionFrom === 'none') ? 0xffc04d : this.manifest.hikes.length > 1 ? this.hikeColor(hike) : 0xffffff;
  }

  private station(photo: TerrainPhoto, index: number): Station {
    const { position, quaternion } = this.poseOf(photo);
    // A camera of unit size on a pole, so that it stays clear of slopes.
    const { lens } = photo, perspective = lens.projection === 'perspective', symbol = new Group(), reach = perspective ? 0.8 * lens.focal! * Math.min(1, lens.aspect * 1.2) : 0.55;
    const surface = photo.closeUp ? card(lens.aspect) : photoSurface(lens, reach, perspective ? 1 : 48), corners = surface.getAttribute('position');
    const face = new Mesh(surface, new MeshBasicMaterial({ color: 0x8a94a6, side: DoubleSide, transparent: true, opacity: 0.92, fog: false }));
    const head = new Group();
    head.quaternion.copy(quaternion);
    head.position.y = 0.75;
    head.add(face);
    const wireMaterial = new MeshBasicMaterial({ color: this.wireColor(photo), fog: false, side: DoubleSide });
    if (perspective || photo.closeUp) {
      const [a, b, c, d] = [0, 1, 3, 2].map((i) => new Vector3().fromBufferAttribute(corners, i));
      const rods = [[a, b], [b, c], [c, d], [d, a], ...(photo.closeUp ? [] : [a, b, c, d].map((corner) => [new Vector3(), corner]))].map(([from, to]) => rod(from, to, photo.closeUp ? 0.02 : undefined));
      head.add(new Mesh(mergeGeometries(rods), wireMaterial));
    }
    const target = new Mesh(photo.closeUp ? surface : solid(perspective ? surface : photoSurface(lens, reach, 16)), wireMaterial);
    target.visible = false;
    target.userData.photo = index;
    head.add(target);
    symbol.add(new Mesh(rod(new Vector3(), new Vector3(0, 0.75, 0)), wireMaterial), head);
    symbol.position.copy(position);
    this.symbols.add(symbol);
    return { photo, position, quaternion, symbol, head, wire: wireMaterial, face, target, opacity: 0, visited: 0 };
  }

  private label(place: TerrainPlace): Label {
    const text = place.kind === 'peak' ? `▲ ${place.name} ${Math.round(place.height)}` : place.kind === 'saddle' ? `⌣ ${place.name}` : place.name;
    const ratio = 2, canvas = document.createElement('canvas'), context = canvas.getContext('2d')!, font = `${place.kind === 'water' ? 'italic ' : ''}600 ${LABEL_PIXELS * ratio}px system-ui, sans-serif`;
    context.font = font;
    const width = Math.ceil(context.measureText(text).width / ratio) + 8, height = LABEL_PIXELS + 8;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    Object.assign(context, { font, textBaseline: 'middle', textAlign: 'center', lineJoin: 'round', lineWidth: 3.5 * ratio, strokeStyle: '#10182acc', fillStyle: place.kind === 'water' ? '#bfe6ff' : place.kind === 'settlement' ? '#ffe9b8' : '#ffffff' });
    context.strokeText(text, canvas.width / 2, canvas.height / 2);
    context.fillText(text, canvas.width / 2, canvas.height / 2);
    const texture = new CanvasTexture(canvas);
    texture.colorSpace = SRGBColorSpace;
    const sprite = new Sprite(new SpriteMaterial({ map: texture, transparent: true, depthWrite: false, fog: false }));
    sprite.center.set(0.5, 0);
    sprite.renderOrder = 20;
    this.names.add(sprite);
    return { place, anchor: new Vector3(...this.frame.toLocal(place, place.height + 8)), sprite, width, height, hidden: false, checked: false };
  }

  private routeRibbon(index: number): Object3D {
    const { hikes } = this.manifest, { route } = hikes[index];
    // Where hikes share a trail, the earlier ones show on both sides of the later ones.
    return route.length > 3 ? this.ribbon([route], this.hikeColor(index), 3.5 + 1.5 * Math.min(3, hikes.length - 1 - index), 0.95, 5 + index / 1000) : new Object3D();
  }

  /** Lines of constant width in pixels, lying on the terrain. With `metres`, they are up to that wide from nearby. */
  private ribbon(lines: Line[], shade: number, pixels: number, opacity: number, renderOrder = 5, metres = 0): Mesh {
    const starts: number[] = [], ends: number[] = [], sides: number[] = [], index: number[] = [];
    for (const line of lines) for (let i = 3; i + 2 < line.length; i += 3) {
      const from = this.frame.toLocal({ lon: line[i - 3], lat: line[i - 2] }, line[i - 1] + 1), to = this.frame.toLocal({ lon: line[i], lat: line[i + 1] }, line[i + 2] + 1), first = starts.length / 3;
      for (const [along, side] of [[0, -1], [0, 1], [1, -1], [1, 1]]) { starts.push(...from); ends.push(...to); sides.push(along, side); }
      index.push(first, first + 1, first + 2, first + 2, first + 1, first + 3);
    }
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(Float32Array.from(starts), 3));
    geometry.setAttribute('end', new BufferAttribute(Float32Array.from(ends), 3));
    geometry.setAttribute('side', new BufferAttribute(Float32Array.from(sides), 2));
    geometry.setIndex(index);
    // A little nearer to the eye than the ground, which looks the same but is not hidden by coarse tiles.
    const project = (name: string) => cameraProjectionMatrix.mul(cameraViewMatrix).mul(vec4(mix(attribute<'vec3'>(name, 'vec3'), cameraPosition, 0.012), 1));
    const from = project('position'), to = project('end'), side = attribute<'vec2'>('side', 'vec2');
    const onScreen = (point: typeof from) => point.xy.div(point.w).mul(screenSize);
    const direction = normalize(onScreen(to).sub(onScreen(from)).add(vec2(1e-5, 0))), end = select(side.x.greaterThan(0.5), to, from);
    const inFront = float(select(from.w.min(to.w).greaterThan(0.5), 1, 0));
    const pixelsPerMetre = cameraProjectionMatrix.mul(vec4(0, 1, 0, 0)).y.mul(screenSize.y).mul(0.5).div(end.w).div(this.pixelScale());
    const width = metres ? pixelsPerMetre.mul(metres).max(pixels).min(14) : float(pixels);
    const offset = vec2(direction.y.negate(), direction.x).mul(side.y).add(direction.mul(side.x.mul(2).sub(1)).mul(0.5)).mul(width).mul(inFront).mul(this.pixelScale()).div(screenSize).mul(end.w);
    const material = new MeshBasicNodeMaterial({ color: shade, transparent: true, opacity, depthWrite: false, side: DoubleSide, fog: false });
    material.vertexNode = vec4(end.xy.add(offset), end.z, end.w);
    const mesh = new Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.renderOrder = renderOrder;
    return mesh;
  }

  private pixelScale(): number { return Math.min(2, globalThis.devicePixelRatio || 1); }

  private rayThrough(clientX: number, clientY: number): Raycaster {
    const rect = this.viewer!.canvas.getBoundingClientRect(), raycaster = new Raycaster();
    raycaster.setFromCamera(new Vector2(((clientX - rect.left) / rect.width) * 2 - 1, 1 - ((clientY - rect.top) / rect.height) * 2), this.viewer!.camera);
    return raycaster;
  }

  private pick(event: PointerEvent): number {
    if (!this.viewer || !this.symbols.visible) return -1;
    const raycaster = this.rayThrough(event.clientX, event.clientY), picture = this.stations[this.currentIndex]?.picture;
    if (picture && picture.material.opacity > OPAQUE && raycaster.intersectObject(picture, false).length) return -1; // what cannot be seen cannot be chosen
    const [hit] = raycaster.intersectObjects(this.stations.filter(({ symbol }) => symbol.visible).map(({ target }) => target), false);
    return hit ? (hit.object.userData.photo as number) : -1;
  }

  private async loadThumbnails() {
    await Promise.all(this.stations.map(async ({ photo, face }) => {
      const texture = await this.texture(photo.thumbnail).catch(() => null);
      if (!texture) return;
      face.material.map = texture;
      face.material.color.set(0xffffff);
      face.material.needsUpdate = true;
      this.viewer?.requestRender();
    }));
  }

  private async loadBuildings(path: string) {
    const buildings = JSON.parse(await (await this.read(path)).text()) as TerrainBuilding[];
    if (this.disposed) return;
    this.buildings.add(buildingMeshes(buildings, this.frame));
    this.viewer?.requestRender();
  }

  private loadPicture(station: Station): Promise<void> {
    return (station.loading ??= (async () => {
      const { photo } = station, map = await this.texture(photo.image);
      if (!map) return;
      const mesh = new Mesh(pictureSurface(photo.lens), new MeshBasicMaterial({ map, transparent: true, opacity: 0, depthTest: false, depthWrite: false, side: DoubleSide, fog: false }));
      mesh.position.copy(station.position);
      mesh.quaternion.copy(station.quaternion);
      mesh.renderOrder = 10;
      mesh.frustumCulled = false;
      mesh.visible = false;
      station.picture = mesh;
      this.object.add(mesh);
      this.forgetPictures();
      this.viewer?.requestRender();
    })().catch((error) => { station.loading = undefined; console.warn(error); }));
  }

  private forgetPictures() {
    const kept = this.stations.filter(({ picture }) => picture).sort((a, b) => b.visited - a.visited);
    for (const station of kept.slice(MOST_PICTURES)) {
      const { picture } = station;
      if (!picture || station.opacity > 0 || station === this.stations[this.currentIndex]) continue;
      this.object.remove(picture);
      picture.geometry.dispose();
      (picture.material.map!.image as ImageBitmap).close();
      picture.material.map!.dispose();
      picture.material.dispose();
      Object.assign(station, { picture: undefined, loading: undefined });
    }
  }

  private async texture(path: string): Promise<Texture | null> {
    const bitmap = await createImageBitmap(await this.read(path), { imageOrientation: 'flipY' });
    if (this.disposed) { bitmap.close(); return null; }
    const texture = new Texture(bitmap as unknown as HTMLImageElement);
    texture.colorSpace = SRGBColorSpace;
    texture.flipY = false;
    texture.anisotropy = 4;
    texture.needsUpdate = true;
    return texture;
  }

  dispose(): void {
    this.disposed = true;
    for (const undo of this.cleanup) undo();
    this.dropNextTiles();
    this.tiles.dispose();
    this.object.traverse((node) => {
      if (!(node instanceof Mesh || node instanceof Sprite)) return;
      node.geometry.dispose();
      const material = node.material as MeshBasicMaterial;
      (material.map?.image as ImageBitmap | undefined)?.close?.();
      material.map?.dispose();
      material.dispose();
    });
  }
}

/** Looks down on a box from the south. */
function viewOver(box: Box3): { view: View; target: Vector3 } {
  const extent = Math.max(600, box.getSize(new Vector3()).length()), target = box.getCenter(new Vector3()), position = target.clone().add(new Vector3(0.25, 0.75, 1).setLength(1.35 * extent));
  return { view: { position, quaternion: new Quaternion().setFromRotationMatrix(new Matrix4().lookAt(position, target, new Vector3(0, 1, 0))), fov: 55 }, target };
}

/** A thin three-sided stick. */
function rod(from: Vector3, to: Vector3, radius = 0.008): BufferGeometry {
  const along = to.clone().sub(from).normalize(), across = new Vector3(1, 0, 0).cross(along).lengthSq() > 0.01 ? new Vector3(1, 0, 0).cross(along).normalize() : new Vector3(0, 1, 0).cross(along).normalize(), other = along.clone().cross(across);
  const ring = [0, 1, 2].map((i) => across.clone().multiplyScalar(Math.cos((i * 2 * Math.PI) / 3)).addScaledVector(other, Math.sin((i * 2 * Math.PI) / 3)).multiplyScalar(radius));
  const geometry = new BufferGeometry().setFromPoints([...ring.map((offset) => from.clone().add(offset)), ...ring.map((offset) => to.clone().add(offset))]);
  geometry.setIndex([0, 1, 3, 1, 4, 3, 1, 2, 4, 2, 5, 4, 2, 0, 5, 0, 3, 5]);
  return geometry;
}

/** Everything between a surface and the origin, as walls from the origin to each edge. */
function solid(surface: BufferGeometry): BufferGeometry {
  const corners = [...surface.getIndex()!.array], origin = surface.getAttribute('position').count, positions = [...surface.getAttribute('position').array, 0, 0, 0], walls: number[] = [];
  for (let i = 0; i < corners.length; i += 3) for (const [from, to] of [[0, 1], [1, 2], [2, 0]]) walls.push(origin, corners[i + from], corners[i + to]);
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(positions), 3));
  geometry.setIndex([...corners, ...walls]);
  return geometry;
}

/** A flat picture that stands on its lower edge, laid out like those of `photoSurface`. */
function card(aspect: number): BufferGeometry {
  const width = 0.85 * Math.min(1, aspect), height = width / aspect, geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.of(-width / 2, height, 0, width / 2, height, 0, -width / 2, 0, 0, width / 2, 0, 0), 3));
  geometry.setAttribute('uv', new BufferAttribute(Float32Array.of(0, 1, 1, 1, 0, 0, 1, 0), 2));
  geometry.setIndex([0, 2, 1, 1, 2, 3]);
  return geometry;
}

const pictureSurface = (lens: Lens) => photoSurface(lens, PICTURE_DISTANCE, lens.projection === 'perspective' ? 1 : 96);

/** A photo as a surface around its camera, which looks along −Z. */
function photoSurface(lens: Lens, distance: number, divisions: number): BufferGeometry {
  const positions: number[] = [], uvs: number[] = [], indices: number[] = [], rows = Math.max(1, Math.round(divisions / 3));
  for (let row = 0; row <= rows; row++) for (let column = 0; column <= divisions; column++) {
    const u = column / divisions, v = row / rows, [x, y, z] = directionAt(lens, u, v);
    positions.push(x * distance, -y * distance, -z * distance);
    uvs.push(u, 1 - v);
    if (row === rows || column === divisions) continue;
    const i = row * (divisions + 1) + column, below = i + divisions + 1;
    indices.push(i, below, i + 1, i + 1, below, below + 1);
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(positions), 3));
  geometry.setAttribute('uv', new BufferAttribute(Float32Array.from(uvs), 2));
  geometry.setIndex(indices);
  return geometry;
}
