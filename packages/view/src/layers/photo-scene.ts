import {
  Box3, BufferAttribute, BufferGeometry, DoubleSide, Group, LineBasicMaterial, LineSegments, MathUtils, Matrix4, Mesh, MeshBasicMaterial,
  PerspectiveCamera, Quaternion, Raycaster, SRGBColorSpace, Texture, Vector2, Vector3,
} from 'three/webgpu';
import type { CameraData, FrameInfo, Layer, PhotoData, PhotoSceneData, View, PhotoVisit } from '../types.ts';
import type { Link } from '../link.ts';
import type { Viewer } from '../viewer.ts';
import { PointCloudLayer } from './point-cloud.ts';

const GRID = 16; // subdivisions of a photo, enough to follow lens distortion
const THUMBNAIL = 256;
const FADE_SECONDS = 0.5;

export type Direction = 'left' | 'right' | 'up' | 'down' | 'forward' | 'back';

/** Structural match for a `Reconstruction` from `@luminiferous/build`. */
export interface ReconstructionLike {
  cameras: CameraData[];
  photos: { name: string; camera: number; pose: { R: ArrayLike<number>; t: ArrayLike<number> }; neighbors: number[]; image?: { mime: string; bytes: Uint8Array } }[];
  sparse: { count: number; positions: Float32Array; colors: Uint8Array };
  dense?: { count: number; positions: Float32Array; colors: Uint8Array };
}

interface Station {
  photo: PhotoData;
  camera: CameraData;
  position: Vector3;
  quaternion: Quaternion;
  /** Distance to the subject: where the photo is shown. */
  depth: number;
  frustum?: Mesh<BufferGeometry, MeshBasicMaterial>;
  picture?: Mesh<BufferGeometry, MeshBasicMaterial>;
  loading?: Promise<void>;
  opacity: number;
  targetOpacity: number;
}

/** Photosynth-style scene: point clouds plus the photos they came from, each at the place it was taken. */
export class PhotoSceneLayer implements Layer {
  readonly kind = 'photo-scene';
  readonly navigation = 'orbit' as const;
  readonly object = new Group();
  readonly bounds: Box3;
  readonly clouds: PointCloudLayer[];
  private stations: Station[] = [];
  private frusta = new Group();
  private viewer?: Viewer;
  private currentIndex = -1;
  private hovered = -1;
  private raycaster = new Raycaster();
  private disposed = false;
  private cleanup: (() => void)[] = [];

  constructor(data: PhotoSceneData) {
    this.clouds = data.clouds.map((cloud) => new PointCloudLayer(cloud));
    this.clouds.forEach((cloud, index) => { cloud.object.visible = index === 0; this.object.add(cloud.object); });
    this.bounds = this.clouds[0]?.bounds.clone() ?? new Box3(new Vector3(-1, -1, -1), new Vector3(1, 1, 1));
    const positions = data.clouds[data.clouds.length - 1]?.positions ?? new Float32Array(0);
    this.stations = data.photos.map((photo) => {
      const { R, t } = photo, camera = data.cameras[photo.camera];
      // Photos use +Z forward, +Y down; three cameras look along −Z with +Y up.
      const toWorld = new Matrix4().makeBasis(new Vector3(R[0], R[1], R[2]), new Vector3(-R[3], -R[4], -R[5]), new Vector3(-R[6], -R[7], -R[8]));
      const position = new Vector3(
        -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
        -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
        -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]),
      );
      return { photo, camera, position, quaternion: new Quaternion().setFromRotationMatrix(toWorld), depth: subjectDepth(photo, camera, positions) ?? 1, opacity: 0, targetOpacity: 0 };
    });
    this.addFrusta();
    this.object.add(this.frusta);
    // Frame the cameras too, since they are the way in, unless they are so far off that the points would vanish.
    const withCameras = this.stations.reduce((box, station) => box.expandByPoint(station.position), this.bounds.clone());
    if (withCameras.getSize(new Vector3()).length() < 3 * this.bounds.getSize(new Vector3()).length()) this.bounds.copy(withCameras);
  }

  static fromReconstruction(rec: ReconstructionLike): PhotoSceneLayer {
    return new PhotoSceneLayer({
      clouds: [...(rec.dense?.count ? [{ name: 'dense', ...rec.dense }] : []), { name: 'sparse', ...rec.sparse }],
      cameras: rec.cameras,
      photos: rec.photos.map(({ name, camera, pose, neighbors, image }) => ({
        name, camera, R: pose.R, t: pose.t, neighbors, image: image && new Blob([image.bytes as Uint8Array<ArrayBuffer>], { type: image.mime }),
      })),
    });
  }

  get photoCount(): number { return this.stations.length; }
  /** Index of the photo being viewed, or −1. */
  get currentPhoto(): number { return this.currentIndex; }
  photoName(index: number): string { return this.stations[index].photo.name; }

  get showCameras(): boolean { return this.frusta.visible; }
  set showCameras(visible: boolean) { this.frusta.visible = visible; this.viewer?.requestRender(); }

  get shown(): Pick<Link, 'hidden' | 'opacity'> { return { hidden: this.showCameras ? [] : ['c'] }; }
  set shown({ hidden = [] }: Pick<Link, 'hidden' | 'opacity'>) { this.showCameras = !hidden.includes('c'); }

  /** Show one of the clouds (0 is the densest). */
  showCloud(index: number): void {
    this.clouds.forEach((cloud, i) => { cloud.object.visible = i === index; });
    this.viewer?.requestRender();
  }

  attach(viewer: Viewer): void {
    this.viewer = viewer;
    const element = viewer.canvas;
    let downX = 0, downY = 0;
    const listen = <K extends keyof HTMLElementEventMap>(type: K, handler: (event: HTMLElementEventMap[K]) => void) => {
      element.addEventListener(type, handler);
      this.cleanup.push(() => element.removeEventListener(type, handler));
    };
    listen('pointerdown', (event) => { downX = event.clientX; downY = event.clientY; });
    listen('pointerup', (event) => {
      if (event.button !== 0 || Math.hypot(event.clientX - downX, event.clientY - downY) > 5) return;
      const hit = this.pick(event);
      if (hit >= 0) void this.goTo(hit);
    });
    listen('pointermove', (event) => {
      if (event.buttons) return;
      const hit = this.pick(event);
      if (hit === this.hovered) return;
      this.hovered = hit;
      element.style.cursor = hit >= 0 ? 'pointer' : '';
      this.styleFrusta();
    });
    listen('keydown', (event) => {
      const direction = ({ ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'forward', ArrowDown: 'back' } as const)[event.key as 'ArrowLeft'];
      if (direction) { event.preventDefault(); void this.step(direction); } else if (event.key === 'Escape') this.leave();
    });
    this.cleanup.push(viewer.on('interact', () => this.leave(false)));
  }

  /** Fly to a photo and show it. Resolves when the camera arrives. */
  async goTo(index: number, { seconds }: PhotoVisit = {}): Promise<void> {
    const station = this.stations[index], viewer = this.viewer;
    if (!station || !viewer) return;
    this.currentIndex = index;
    this.stations.forEach((other, i) => { if (i !== index) other.targetOpacity = 0; });
    this.styleFrusta();
    viewer.emit('photochange', { index, name: station.photo.name });
    const flight = viewer.flyTo(this.viewOf(index), { target: this.subject(index), seconds });
    await this.loadPicture(station);
    if (this.currentIndex === index) station.targetOpacity = 1;
    viewer.requestRender();
    await flight;
  }

  /** Move to the best neighbouring photo in a direction. Without a current photo, starts at the nearest one. */
  async step(direction: Direction): Promise<void> {
    if (!this.viewer || !this.stations.length) return;
    if (this.currentIndex < 0) return this.goTo(this.nearest(this.viewer.camera.position));
    const next = this.neighborIn(direction);
    if (next >= 0) await this.goTo(next);
  }

  /** Stop looking at a photo and return to free orbiting. */
  leave(resetFov = true): void {
    if (this.currentIndex < 0) return;
    this.currentIndex = -1;
    for (const station of this.stations) station.targetOpacity = 0;
    this.styleFrusta();
    this.viewer?.emit('photochange', { index: -1, name: '' });
    if (resetFov) this.viewer?.resetView();
    this.viewer?.requestRender();
  }

  beforeRender(camera: PerspectiveCamera, frame: FrameInfo): void {
    for (const cloud of this.clouds) if (cloud.object.visible) cloud.beforeRender(camera, frame);
  }

  update(seconds: number): boolean {
    let moving = false;
    for (const station of this.stations) {
      const { picture } = station;
      if (!picture || station.opacity === station.targetOpacity) continue;
      const change = seconds / FADE_SECONDS;
      station.opacity = MathUtils.clamp(station.opacity + Math.sign(station.targetOpacity - station.opacity) * change, 0, 1);
      picture.material.opacity = station.opacity;
      picture.visible = station.opacity > 0;
      moving = true;
    }
    return moving;
  }

  private viewOf(index: number): View {
    const { camera, position, quaternion } = this.stations[index];
    const aspect = this.viewer?.camera.aspect ?? 1;
    const tangent = Math.max(camera.height / 2 / (camera.fy ?? camera.f), camera.width / 2 / camera.f / aspect);
    return { position: position.clone(), quaternion: quaternion.clone(), fov: 2 * Math.atan(tangent) * MathUtils.RAD2DEG };
  }

  private subject(index: number): Vector3 {
    const { position, quaternion, depth } = this.stations[index];
    return new Vector3(0, 0, -depth).applyQuaternion(quaternion).add(position);
  }

  private nearest(point: Vector3): number {
    let best = 0;
    this.stations.forEach((station, i) => { if (station.position.distanceTo(point) < this.stations[best].position.distanceTo(point)) best = i; });
    return best;
  }

  private neighborIn(direction: Direction): number {
    const here = this.stations[this.currentIndex];
    const toLocal = here.quaternion.clone().invert();
    const candidates = here.photo.neighbors?.length ? here.photo.neighbors : this.stations.map((_, i) => i);
    let best = -1, bestScore = 0;
    for (const index of candidates) {
      if (index === this.currentIndex) continue;
      const other = this.stations[index];
      const move = other.position.clone().sub(here.position).applyQuaternion(toLocal);
      // Where the other photo's subject appears matters as much as where it was taken from.
      const aim = this.subject(index).sub(here.position).applyQuaternion(toLocal).divideScalar(here.depth);
      const offset = move.clone().divideScalar(here.depth);
      const along = { left: -offset.x - 0.5 * aim.x, right: offset.x + 0.5 * aim.x, up: offset.y + 0.5 * aim.y, down: -offset.y - 0.5 * aim.y, forward: -offset.z, back: offset.z }[direction];
      const distance = offset.length() + 0.5 * Math.hypot(aim.x, aim.y) + 1e-6;
      const turn = here.quaternion.angleTo(other.quaternion);
      if (along / distance < 0.4) continue;
      // Prefer small steps in clearly the right direction.
      const score = along / distance / (0.05 + distance + 0.3 * turn);
      if (score > bestScore) { bestScore = score; best = index; }
    }
    return best;
  }

  private pick(event: PointerEvent): number {
    if (!this.viewer || !this.frusta.visible || this.currentIndex >= 0) return -1;
    const rect = this.viewer.canvas.getBoundingClientRect();
    const pointer = new Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, 1 - ((event.clientY - rect.top) / rect.height) * 2);
    this.raycaster.setFromCamera(pointer, this.viewer.camera as PerspectiveCamera);
    const [hit] = this.raycaster.intersectObjects(this.frusta.children.filter((child) => child.userData.photo !== undefined), false);
    return hit ? (hit.object.userData.photo as number) : -1;
  }

  /** Small camera pyramids with thumbnails, sized to the spacing between cameras. */
  private addFrusta() {
    const spacing = this.stations.map((station) => Math.min(...this.stations.filter((other) => other !== station).map((other) => other.position.distanceTo(station.position)))).filter((d) => d > 0 && Number.isFinite(d)).sort((a, b) => a - b);
    const extent = this.bounds.getSize(new Vector3()).length();
    const size = Math.min(0.06 * extent, 0.45 * (spacing[spacing.length >> 1] ?? extent));
    const lines: number[] = [];
    this.stations.forEach((station, index) => {
      const { camera, position, quaternion } = station;
      const depth = (size * camera.f) / Math.max(camera.width, camera.height);
      const geometry = photoSurface(camera, depth, 1);
      const mesh = new Mesh(geometry, new MeshBasicMaterial({ color: 0x8a94a6, side: DoubleSide, transparent: true, opacity: 0.85 }));
      mesh.position.copy(position);
      mesh.quaternion.copy(quaternion);
      mesh.userData.photo = index;
      station.frustum = mesh;
      this.frusta.add(mesh);
      const corner = geometry.getAttribute('position');
      const corners = [0, 1, 3, 2].map((i) => new Vector3().fromBufferAttribute(corner, i).applyQuaternion(quaternion).add(position));
      corners.forEach((point, i) => lines.push(...position.toArray(), ...point.toArray(), ...point.toArray(), ...corners[(i + 1) % 4].toArray()));
    });
    const wire = new LineSegments(new BufferGeometry().setAttribute('position', new BufferAttribute(Float32Array.from(lines), 3)), new LineBasicMaterial({ color: 0x9fb4d8, transparent: true, opacity: 0.6 }));
    wire.frustumCulled = false;
    this.frusta.add(wire);
    void this.loadThumbnails();
  }

  private async loadThumbnails() {
    for (const { photo, frustum } of this.stations) {
      if (this.disposed) return;
      if (!photo.image || !frustum) continue;
      const bitmap = await createImageBitmap(photo.image, { resizeWidth: THUMBNAIL, resizeQuality: 'medium', imageOrientation: 'flipY' }).catch(() => null);
      if (!bitmap) continue;
      if (this.disposed) { bitmap.close(); return; }
      frustum.material.map = photoTexture(bitmap);
      frustum.material.color.set(0xffffff);
      frustum.material.needsUpdate = true;
      this.viewer?.requestRender();
    }
  }

  private styleFrusta() {
    // While inside a photo the other cameras would only be in the way.
    this.stations.forEach(({ frustum }, i) => {
      if (!frustum) return;
      frustum.material.opacity = i === this.hovered ? 1 : 0.85;
      frustum.scale.setScalar(i === this.hovered ? 1.25 : 1);
    });
    for (const child of this.frusta.children) child.visible = this.currentIndex < 0;
    this.viewer?.requestRender();
  }

  private loadPicture(station: Station): Promise<void> {
    return (station.loading ??= (async () => {
      if (!station.photo.image) return;
      const bitmap = await createImageBitmap(station.photo.image, { imageOrientation: 'flipY' });
      if (this.disposed) { bitmap.close(); return; }
      const material = new MeshBasicMaterial({ map: photoTexture(bitmap), transparent: true, opacity: 0, depthTest: false, depthWrite: false, side: DoubleSide });
      const mesh = new Mesh(photoSurface(station.camera, station.depth, GRID), material);
      mesh.position.copy(station.position);
      mesh.quaternion.copy(station.quaternion);
      mesh.renderOrder = 10;
      mesh.visible = false;
      station.picture = mesh;
      this.object.add(mesh);
    })());
  }

  dispose(): void {
    this.disposed = true;
    for (const undo of this.cleanup) undo();
    for (const cloud of this.clouds) cloud.dispose();
    this.object.traverse((node) => {
      if (!(node instanceof Mesh || node instanceof LineSegments)) return;
      node.geometry.dispose();
      const material = node.material as MeshBasicMaterial;
      (material.map?.image as ImageBitmap | undefined)?.close?.();
      material.map?.dispose();
      material.dispose();
    });
  }
}

function photoTexture(bitmap: ImageBitmap): Texture {
  const texture = new Texture(bitmap as unknown as HTMLImageElement);
  texture.colorSpace = SRGBColorSpace;
  texture.flipY = false;
  texture.anisotropy = 4;
  texture.needsUpdate = true;
  return texture;
}

/** The photo as a surface at `depth` in front of its camera, bent so that lens distortion cancels out. */
function photoSurface(camera: CameraData, depth: number, divisions: number): BufferGeometry {
  const { width, height, f, fy = f, cx, cy, k1 = 0, k2 = 0 } = camera;
  const positions: number[] = [], uvs: number[] = [], indices: number[] = [];
  for (let row = 0; row <= divisions; row++) for (let col = 0; col <= divisions; col++) {
    const u = col / divisions, v = row / divisions;
    const xd = (u * width - cx) / f, yd = (v * height - cy) / fy;
    let x = xd, y = yd;
    for (let i = 0; i < 15; i++) {
      const r2 = x * x + y * y, distortion = 1 + r2 * (k1 + r2 * k2);
      if (!(distortion > 0.2)) break; // outside the range where the lens model is meaningful
      x = xd / distortion;
      y = yd / distortion;
    }
    positions.push(x * depth, -y * depth, -depth);
    uvs.push(u, 1 - v);
    if (row < divisions && col < divisions) {
      const i = row * (divisions + 1) + col, below = i + divisions + 1;
      indices.push(i, below, i + 1, i + 1, below, below + 1);
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(positions), 3));
  geometry.setAttribute('uv', new BufferAttribute(Float32Array.from(uvs), 2));
  geometry.setIndex(indices);
  return geometry;
}

/** Median depth of the points a photo sees. */
function subjectDepth({ R, t }: PhotoData, camera: CameraData, positions: Float32Array): number | null {
  const depths: number[] = [], count = positions.length / 3, stride = Math.max(1, Math.floor(count / 4000));
  for (let i = 0; i < count; i += stride) {
    const X = positions[i * 3], Y = positions[i * 3 + 1], Z = positions[i * 3 + 2];
    const z = R[6] * X + R[7] * Y + R[8] * Z + t[2];
    if (z <= 0) continue;
    const u = ((R[0] * X + R[1] * Y + R[2] * Z + t[0]) / z) * camera.f + camera.cx, v = ((R[3] * X + R[4] * Y + R[5] * Z + t[1]) / z) * (camera.fy ?? camera.f) + camera.cy;
    if (u >= 0 && v >= 0 && u < camera.width && v < camera.height) depths.push(z);
  }
  depths.sort((a, b) => a - b);
  return depths.length ? depths[depths.length >> 1] : null;
}
