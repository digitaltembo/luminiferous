/** Terrain drawn from a quadtree of tiles, loading finer ones where the camera is close. */
import { Box3, BufferAttribute, BufferGeometry, Frustum, Group, Matrix4, Mesh, MeshBasicMaterial, Sphere, SRGBColorSpace, type Material, Texture, Vector3, type PerspectiveCamera } from 'three/webgpu';
import { reliefMaterial } from './relief.ts';
import { WaterMask } from './water.ts';
import { decodeHeights, heightsPath, picturePath, TILE_QUADS, type TerrainManifest, type TileEntry } from '../terrain/format.ts';
import { apparentDrop, fromTile, tileMeters, toTile, type LocalFrame, type LonLat } from '../terrain/geo.ts';

/** Fetches a file of the terrain directory. */
export type ReadFile = (path: string) => Promise<Blob>;

const SIDE = TILE_QUADS + 1;
/** Pixels across a tile's picture. The shaded map goes by the same size; a quad then covers about 5 screen pixels at most. */
const PICTURE_SIZE = 512;
/** Screen pixels a picture pixel may cover before a finer tile is wanted. */
const COARSENESS = 1.3;
const MOST_LOADING = 10, MOST_KEPT = 260;
/** Meshes to make per frame. Each takes a millisecond or two, which shows if many come at once. */
const MESHES_PER_FRAME = 2;
/** How long to wait before trying again to load a tile, in milliseconds. */
const RETRY_AFTER = 5000;
/** Quads between the points whose place on the map is worked out exactly. In between, straight lines are right to a few centimetres. */
const EXACT_EVERY = 8;

interface Picture { texture: Texture; bitmap: ImageBitmap; users: number }

interface Tile {
  entry: TileEntry;
  children: Tile[];
  meters: number;
  box: Box3;
  center: Vector3;
  heights?: Float32Array;
  /** The heights on their way. */
  reading?: Promise<Float32Array>;
  mesh?: Mesh<BufferGeometry, Material>;
  pictureKey?: string;
  loading: boolean;
  /** When loading failed, or 0. */
  failed: number;
  /** Frame in which the tile was last wanted. */
  used: number;
  /** How much finer the screen is than the tile. */
  urgency: number;
}

export class TerrainTiles {
  readonly object = new Group();
  onLoad: () => void = () => {};
  private manifest: TerrainManifest;
  private frame: LocalFrame;
  private read: ReadFile;
  private tiles = new Map<string, Tile>();
  private roots: Tile[] = [];
  private pictures = new Map<string, Promise<Picture | null>>();
  private index = tileIndex();
  /** Shared by all tiles without a picture. */
  private relief: Material;
  private water: WaterMask;
  private frameNumber = 0;
  private loading = 0;
  /** Whether everything wanted for the last view is there. */
  idle = false;
  private disposed = false;
  /** Tiles that have their data and wait to become meshes. */
  private ready: { tile: Tile; proceed: () => void }[] = [];

  constructor(manifest: TerrainManifest, frame: LocalFrame, read: ReadFile) {
    this.manifest = manifest;
    this.frame = frame;
    this.read = read;
    this.water = new WaterMask(manifest.water);
    this.relief = reliefMaterial(manifest.tiles.reduce((lowest, [, , , low]) => Math.min(lowest, low), Infinity), manifest.tiles.reduce((highest, [, , , , high]) => Math.max(highest, high), -Infinity));
    for (const entry of manifest.tiles) {
      const [zoom, x, y, low, high] = entry, box = new Box3();
      for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]]) for (const height of [low, high]) box.expandByPoint(new Vector3(...frame.toLocal(fromTile(x + dx, y + dy, zoom), height)));
      const tile: Tile = { entry, children: [], meters: tileMeters(fromTile(x, y + 0.5, zoom).lat, zoom), box, center: box.getCenter(new Vector3()), loading: false, failed: 0, used: 0, urgency: 0 };
      this.tiles.set(`${zoom}/${x}/${y}`, tile);
      const parent = this.tiles.get(`${zoom - 1}/${x >> 1}/${y >> 1}`);
      if (parent) parent.children.push(tile); else this.roots.push(tile);
    }
  }

  /** Choose which tiles to draw from here, and start loading better ones. */
  select(camera: PerspectiveCamera, pixelHeight: number): void {
    this.frameNumber++;
    const frustum = new Frustum().setFromProjectionMatrix(new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse), camera.coordinateSystem, camera.reversedDepth);
    const pixelAngle = (2 * Math.tan((camera.fov * Math.PI) / 360)) / pixelHeight, wanted: Tile[] = [], eye = camera.position;
    for (const child of this.object.children) child.visible = false;
    const want = (tile: Tile, urgency: number) => {
      tile.used = this.frameNumber;
      tile.urgency = urgency;
      if (!tile.mesh && !tile.loading && !(tile.failed && performance.now() - tile.failed < RETRY_AFTER)) wanted.push(tile);
    };
    const visit = (tile: Tile, inView: boolean) => {
      const urgency = tile.meters / PICTURE_SIZE / (Math.max(1, tile.box.distanceToPoint(eye)) * pixelAngle);
      want(tile, urgency);
      if (inView && urgency > COARSENESS && tile.children.length === 4) {
        const seen = tile.children.map((child) => frustum.intersectsBox(child.box));
        // Children replace their parent only together, or there would be holes.
        const ready = tile.children.every((child, i) => !seen[i] || child.mesh);
        tile.children.forEach((child, i) => { if (seen[i]) { if (ready) visit(child, true); else want(child, urgency); } });
        if (ready) return;
      }
      if (tile.mesh && inView) tile.mesh.visible = true;
    };
    for (const root of this.roots) visit(root, frustum.intersectsBox(root.box));
    this.idle = !wanted.length && !this.loading;
    wanted.sort((a, b) => b.urgency - a.urgency);
    for (const tile of wanted.slice(0, Math.max(0, MOST_LOADING - this.loading))) void this.load(tile);
  }

  /** Call once per frame. Returns true while there is more to do. */
  update(): boolean {
    if (this.ready.length > MESHES_PER_FRAME) this.ready.sort((a, b) => b.tile.used - a.tile.used || b.tile.urgency - a.tile.urgency);
    for (const { proceed } of this.ready.splice(0, MESHES_PER_FRAME)) proceed();
    return this.ready.length > 0;
  }

  /** Height of the ground in the flat frame, from the finest tile loaded there; NaN if there is none. */
  heightAt(x: number, z: number): number {
    const place = this.frame.toGeo([x, 0, z]), rootZoom = this.roots[0]?.entry[0] ?? 0;
    const [tileX, tileY] = toTile(place, rootZoom);
    let tile = this.tiles.get(`${rootZoom}/${Math.floor(tileX)}/${Math.floor(tileY)}`), found = NaN;
    for (let scale = 1; tile; scale *= 2) {
      if (!tile.heights) break;
      found = interpolate(tile.heights, (tileX * scale - tile.entry[1]) * TILE_QUADS, (tileY * scale - tile.entry[2]) * TILE_QUADS);
      const childX = Math.floor(tileX * scale * 2), childY = Math.floor(tileY * scale * 2);
      tile = tile.children.find(({ entry }) => entry[1] === childX && entry[2] === childY);
    }
    return found - apparentDrop(Math.hypot(x, z));
  }

  /** Height above sea level from the finest tile there is, loading it if necessary; NaN outside the terrain. */
  async groundAt(place: LonLat): Promise<number> {
    const find = (tiles: Tile[]) => tiles.find(({ entry: [zoom, x, y] }) => { const [px, py] = toTile(place, zoom); return Math.floor(px) === x && Math.floor(py) === y; });
    let tile = find(this.roots);
    for (let finer = tile; finer; finer = find(finer.children)) tile = finer;
    if (!tile) return NaN;
    const [zoom, x, y] = tile.entry, [px, py] = toTile(place, zoom);
    tile.heights ??= await this.readHeights(tile);
    return interpolate(tile.heights, (px - x) * TILE_QUADS, (py - y) * TILE_QUADS);
  }

  private readHeights(tile: Tile): Promise<Float32Array> {
    const [zoom, x, y] = tile.entry;
    return (tile.reading ??= this.read(heightsPath(zoom, x, y)).then(async (file) => decodeHeights(new Uint8Array(await file.arrayBuffer()))).finally(() => { tile.reading = undefined; }));
  }

  private async load(tile: Tile) {
    const [zoom, x, y, , , pictureZoom] = tile.entry;
    tile.loading = true;
    this.loading++;
    try {
      const [heights, picture] = await Promise.all([
        tile.heights ?? this.readHeights(tile),
        pictureZoom < 0 ? null : this.usePicture(pictureZoom, x >> (zoom - pictureZoom), y >> (zoom - pictureZoom)),
      ]);
      tile.heights = heights;
      if (!this.disposed) await new Promise<void>((proceed) => { this.ready.push({ tile, proceed }); });
      if (this.disposed) return;
      tile.failed = 0;
      tile.pictureKey = pictureZoom < 0 ? undefined : `${pictureZoom}/${x >> (zoom - pictureZoom)}/${y >> (zoom - pictureZoom)}`;
      const mesh = new Mesh<BufferGeometry, Material>(this.geometry(tile, heights, picture !== null), picture ? new MeshBasicMaterial({ map: picture.texture }) : this.relief);
      if (!picture) addRelief(mesh.geometry, heights, tile.meters / TILE_QUADS, this.water.cover(zoom, x, y, fromTile(x, y + 0.5, zoom).lat));
      mesh.position.copy(tile.center);
      mesh.frustumCulled = false; // done per tile above
      mesh.visible = false;
      tile.mesh = mesh;
      this.object.add(mesh);
      this.forget();
    } catch (error) {
      tile.failed = performance.now();
      if (!this.disposed) console.warn(`Terrain tile ${zoom}/${x}/${y}:`, error);
    } finally {
      tile.loading = false;
      this.loading--;
      if (!this.disposed) this.onLoad();
    }
  }

  private async usePicture(zoom: number, x: number, y: number): Promise<Picture | null> {
    const key = `${zoom}/${x}/${y}`;
    let pending = this.pictures.get(key);
    if (!pending) {
      pending = this.read(picturePath(zoom, x, y, this.manifest.imageType)).then((file) => createImageBitmap(file, { imageOrientation: 'flipY' })).then((bitmap) => {
        const texture = new Texture(bitmap as unknown as HTMLImageElement);
        texture.colorSpace = SRGBColorSpace;
        texture.flipY = false;
        texture.anisotropy = 8;
        texture.needsUpdate = true;
        return { texture, bitmap, users: 0 };
      }).catch(() => null);
      this.pictures.set(key, pending);
    }
    const picture = await pending;
    if (picture) picture.users++;
    return picture;
  }

  private geometry(tile: Tile, heights: Float32Array, pictured: boolean): BufferGeometry {
    const [zoom, x, y, , , pictureZoom] = tile.entry, positions = new Float32Array((SIDE * SIDE + 4 * SIDE) * 3), uvs = new Float32Array(pictured ? (SIDE * SIDE + 4 * SIDE) * 2 : 0);
    const parts = 2 ** (zoom - Math.max(0, pictureZoom)), left = (x % parts) / parts, top = (y % parts) / parts, { center } = tile;
    const steps = TILE_QUADS / EXACT_EVERY, exact = Array.from({ length: (steps + 1) ** 2 }, (_, i) => this.frame.toLocal(fromTile(x + (i % (steps + 1)) / steps, y + Math.floor(i / (steps + 1)) / steps, zoom), 0));
    for (let row = 0, i = 0; row < SIDE; row++) for (let column = 0; column < SIDE; column++, i++) {
      const across = Math.min(steps - 1, Math.floor(column / EXACT_EVERY)), down = Math.min(steps - 1, Math.floor(row / EXACT_EVERY)), a = column / EXACT_EVERY - across, b = row / EXACT_EVERY - down;
      const at = down * (steps + 1) + across, northWest = exact[at], northEast = exact[at + 1], southWest = exact[at + steps + 1], southEast = exact[at + steps + 2];
      const mixed = (axis: 0 | 1 | 2) => (1 - b) * ((1 - a) * northWest[axis] + a * northEast[axis]) + b * ((1 - a) * southWest[axis] + a * southEast[axis]);
      positions[i * 3] = mixed(0) - center.x; positions[i * 3 + 1] = mixed(1) + heights[i] - center.y; positions[i * 3 + 2] = mixed(2) - center.z;
      if (!pictured) continue;
      uvs[i * 2] = left + column / TILE_QUADS / parts; uvs[i * 2 + 1] = 1 - top - row / TILE_QUADS / parts;
    }
    // Skirts hang down from the edges to hide cracks between tiles of different sizes.
    const drop = tile.meters * 0.03;
    edges().forEach((source, k) => {
      const i = SIDE * SIDE + k;
      positions[i * 3] = positions[source * 3]; positions[i * 3 + 1] = positions[source * 3 + 1] - drop; positions[i * 3 + 2] = positions[source * 3 + 2];
      if (pictured) { uvs[i * 2] = uvs[source * 2]; uvs[i * 2 + 1] = uvs[source * 2 + 1]; }
    });
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(positions, 3));
    if (pictured) geometry.setAttribute('uv', new BufferAttribute(uvs, 2));
    geometry.setIndex(this.index);
    geometry.boundingSphere = tile.box.getBoundingSphere(new Sphere()); // three.js would go through all points for it
    geometry.boundingSphere.center.sub(center);
    return geometry;
  }

  /** Free the tiles not needed for longest. */
  private forget() {
    if (this.object.children.length <= MOST_KEPT) return;
    const idle = [...this.tiles.values()].filter((tile) => tile.mesh && tile.used < this.frameNumber - 1 && !this.roots.includes(tile)).sort((a, b) => a.used - b.used);
    for (const tile of idle.slice(0, this.object.children.length - MOST_KEPT)) this.unload(tile);
  }

  private unload(tile: Tile) {
    if (!tile.mesh) return;
    this.object.remove(tile.mesh);
    // Without this, three.js holds on to the geometry for as long as the shared material lives.
    (tile.mesh as unknown as { dispatchEvent(event: { type: string }): void }).dispatchEvent({ type: 'dispose' });
    // The index is shared, and disposing a geometry would free it for all.
    tile.mesh.geometry.setIndex(null);
    tile.mesh.geometry.dispose();
    if (tile.mesh.material !== this.relief) tile.mesh.material.dispose();
    tile.mesh = undefined;
    const key = tile.pictureKey;
    if (!key) return;
    void this.pictures.get(key)?.then((picture) => {
      if (!picture || --picture.users > 0) return;
      this.pictures.delete(key);
      picture.texture.dispose();
      picture.bitmap.close();
    });
  }

  dispose(): void {
    this.disposed = true;
    for (const { proceed } of this.ready.splice(0)) proceed();
    for (const tile of this.tiles.values()) this.unload(tile);
    this.relief.dispose();
  }
}

/** Height at a point of a tile, in quads from its north-west corner. */
function interpolate(heights: Float32Array, u: number, v: number): number {
  const column = Math.min(TILE_QUADS - 1, Math.max(0, Math.floor(u))), row = Math.min(TILE_QUADS - 1, Math.max(0, Math.floor(v))), a = u - column, b = v - row, at = row * SIDE + column;
  return (1 - b) * ((1 - a) * heights[at] + a * heights[at + 1]) + b * ((1 - a) * heights[at + SIDE] + a * heights[at + SIDE + 1]);
}

/** What the shaded map is drawn from, for each vertex: height above sea level, slope to the east and south, and water. */
function addRelief(geometry: BufferGeometry, heights: Float32Array, spacing: number, cover: Float32Array | null) {
  const relief = new Float32Array((SIDE * SIDE + 4 * SIDE) * 4);
  // Second-order differences, also at the edges, so that neighbouring tiles agree about the light.
  const slope = (at: number, position: number, stride: number) => (position === 0 ? -3 * heights[at] + 4 * heights[at + stride] - heights[at + 2 * stride]
    : position === TILE_QUADS ? 3 * heights[at] - 4 * heights[at - stride] + heights[at - 2 * stride] : heights[at + stride] - heights[at - stride]) / (2 * spacing);
  for (let row = 0, i = 0; row < SIDE; row++) for (let column = 0; column < SIDE; column++, i++) {
    relief[i * 4] = heights[i];
    relief[i * 4 + 1] = slope(i, column, 1);
    relief[i * 4 + 2] = slope(i, row, SIDE);
    if (cover) relief[i * 4 + 3] = cover[i];
  }
  edges().forEach((source, k) => relief.copyWithin((SIDE * SIDE + k) * 4, source * 4, source * 4 + 4));
  geometry.setAttribute('relief', new BufferAttribute(relief, 4));
}

/** Vertices along the north, south, west and east edges. */
function edges(): number[] {
  const along = Array.from({ length: SIDE }, (_, i) => i);
  return [...along, ...along.map((i) => TILE_QUADS * SIDE + i), ...along.map((i) => i * SIDE), ...along.map((i) => i * SIDE + TILE_QUADS)];
}

function tileIndex(): BufferAttribute {
  const index: number[] = [], border = edges();
  for (let row = 0; row < TILE_QUADS; row++) for (let column = 0; column < TILE_QUADS; column++) {
    const i = row * SIDE + column;
    index.push(i, i + SIDE, i + 1, i + 1, i + SIDE, i + SIDE + 1);
  }
  for (let edge = 0; edge < 4; edge++) for (let i = 0; i < TILE_QUADS; i++) {
    const k = edge * SIDE + i, a = border[k], b = border[k + 1], c = SIDE * SIDE + k, d = c + 1;
    if (edge === 0 || edge === 3) index.push(a, b, c, b, d, c); else index.push(a, c, b, b, c, d);
  }
  return new BufferAttribute(Uint16Array.from(index), 1);
}
