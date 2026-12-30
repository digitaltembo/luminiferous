import { Box3, Color, Euler, MathUtils, PerspectiveCamera, Quaternion, Scene, Vector3, WebGPURenderer } from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { LookControls } from './controls/look-controls.ts';
import { builtInFormats } from './formats/index.ts';
import { decimalsFor, formatLink, parseLink, type Link } from './link.ts';
import type { Format, Layer, LoadOptions, Source, SourceFile, Turn, View } from './types.ts';

export interface ViewerOptions {
  background?: number | string;
  /** Vertical field of view in degrees. Default 55. */
  fov?: number;
  /** Use WebGL 2 even where WebGPU is available. Without WebGPU this happens automatically. */
  forceWebGL?: boolean;
  /** Extra formats, tried before the built-in ones. */
  formats?: Format[];
}

export interface ViewerEvents {
  /** The photo being viewed changed; index −1 means none. */
  photochange: { index: number; name: string };
  layeradd: Layer;
  /** The user started moving the camera. */
  interact: undefined;
  /** `resetView` was called. */
  reset: undefined;
  /** The camera came to rest, or something was hidden or shown. `link` is what `viewer.link` gives. */
  viewchange: { link: string };
}

interface Flight {
  from: View;
  to: View;
  target: Vector3 | null;
  look: boolean;
  /** Where a turned view at a photo would look by itself. */
  straight: Turn;
  arc: number;
  elapsed: number;
  duration: number;
  done(): void;
}

/** A frame that takes longer than this, in milliseconds, has missed a 60 Hz refresh. */
const SLOW_FRAME = 20;
/** Camera movement per frame, in radians or relative to the distance of the subject, too small to notice. */
const IMPERCEPTIBLE = 0.0005;
/** Points to draw per frame while the camera moves, at most and at least. The most leaves a laptop GPU about half its time. */
const MOST_POINTS = 800_000, FEWEST_POINTS = 100_000;
/** Time between changes of the address, in milliseconds. Browsers refuse many in a row. */
const ADDRESS_INTERVAL = 500;
/** How long the camera must rest, in seconds, before everything is drawn again. */
const REST_SECONDS = 0.15;

/** Shows point clouds, photo reconstructions, panoramas, Gaussian splats, and any other registered format. */
export class Viewer {
  readonly renderer: WebGPURenderer;
  readonly scene = new Scene();
  readonly camera: PerspectiveCamera;
  readonly canvas: HTMLCanvasElement;
  readonly layers: Layer[] = [];
  private defaultFov: number;
  private orbit: OrbitControls;
  private look: LookControls;
  private formats: Format[];
  private listeners = new Map<string, Set<(payload: any) => void>>();
  private flight: Flight | null = null;
  private dirty = true;
  private lastTime = 0;
  /** Points to draw while moving, lowered when the GPU cannot keep up. */
  private pointBudget = MOST_POINTS;
  private drewEverything = true;
  private resting = Infinity;
  private slowFrames = 0;
  private lastView = { position: new Vector3(), quaternion: new Quaternion() };
  /** Set after a flight: the camera may be rolled, which orbit controls cannot represent. */
  private settled = false;
  /** How the camera pointed on arriving at a photo. Links leave it out. */
  private straight: Turn | null = null;
  private lastLink = '';
  private resizeObserver: ResizeObserver;

  /** Create a viewer that fills `container`. */
  static async create(container: HTMLElement, options: ViewerOptions = {}): Promise<Viewer> {
    const renderer = new WebGPURenderer({ antialias: true, reversedDepthBuffer: true, forceWebGL: options.forceWebGL });
    await renderer.init();
    return new Viewer(container, renderer, options);
  }

  private constructor(container: HTMLElement, renderer: WebGPURenderer, options: ViewerOptions) {
    this.renderer = renderer;
    this.canvas = renderer.domElement;
    this.defaultFov = options.fov ?? 55;
    this.formats = [...(options.formats ?? []), ...builtInFormats];
    this.camera = new PerspectiveCamera(this.defaultFov, 1, 0.01, 1000);
    this.camera.position.set(0, 0, 5);
    this.scene.background = new Color(options.background ?? 0x14161a);
    this.canvas.tabIndex = 0;
    Object.assign(this.canvas.style, { display: 'block', width: '100%', height: '100%', touchAction: 'none', outline: 'none' });
    container.append(this.canvas);
    this.orbit = new OrbitControls(this.camera, this.canvas);
    this.orbit.enableDamping = true;
    this.orbit.addEventListener('start', () => { this.settled = false; this.cancelFlight(); this.emit('interact', undefined); });
    this.look = new LookControls(this.camera, this.canvas);
    this.resizeObserver = new ResizeObserver(() => this.resize(container));
    this.resizeObserver.observe(container);
    this.resize(container);
    void renderer.setAnimationLoop((time) => this.frame(time));
  }

  /** `'webgpu'` or `'webgl2'`. */
  get backend(): 'webgpu' | 'webgl2' {
    return (this.renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend ? 'webgpu' : 'webgl2';
  }

  /** Teach this viewer another format. Later registrations win. */
  registerFormat(format: Format): void {
    this.formats.unshift(format);
  }

  /** Load content, replacing what is shown. The format is detected from the data unless given. */
  async load(source: Source | Source[], options: LoadOptions = {}): Promise<Layer> {
    const files = await Promise.all((Array.isArray(source) ? source : [source]).map((item) => readSource(item, options)));
    const format = options.format ? this.formats.find(({ id }) => id === options.format) : this.formats.find((candidate) => candidate.matches(files));
    if (!format) throw new Error(options.format ? `Unknown format "${options.format}".` : `Unrecognised format: ${files.map(({ name }) => name || 'unnamed data').join(', ')}`);
    const layer = await format.load(files, options);
    if (options.signal?.aborted) { layer.dispose(); options.signal.throwIfAborted(); }
    this.clear();
    this.add(layer);
    return layer;
  }

  /** Add a layer to what is shown. By default the camera moves to frame it. */
  add(layer: Layer, { keepView = false } = {}): void {
    this.layers.push(layer);
    this.scene.add(layer.object);
    this.orbit.enabled = layer.navigation === 'orbit';
    this.orbit.screenSpacePanning = !layer.heightAt;
    this.orbit.zoomToCursor = Boolean(layer.heightAt);
    this.orbit.maxPolarAngle = layer.heightAt ? 0.49 * Math.PI : Math.PI;
    this.look.enabled = layer.navigation === 'look';
    layer.attach?.(this);
    if (!keepView) this.placeCamera(layer);
    this.emit('layeradd', layer);
    this.requestRender();
  }

  remove(layer: Layer): void {
    const index = this.layers.indexOf(layer);
    if (index < 0) return;
    this.layers.splice(index, 1);
    this.scene.remove(layer.object);
    layer.dispose();
    this.requestRender();
  }

  clear(): void {
    this.cancelFlight();
    for (const layer of [...this.layers]) this.remove(layer);
  }

  /** Fly back to the starting view. */
  resetView(): Promise<void> {
    const layer = this.layers[this.layers.length - 1];
    if (!layer) return Promise.resolve();
    this.emit('reset', undefined);
    if (layer.navigation === 'look') { this.look.lookAt(0, 0); return Promise.resolve(); }
    const { view, target } = this.framing(layer);
    return this.flyTo(view, { target });
  }

  /**
   * Move the camera smoothly. `target` becomes the new orbit centre; with `look`, dragging turns the view on the spot instead.
   * `arc` is how far the path rises above the straight line. `turn` looks another way than `view`, which stays the usual one for links.
   */
  flyTo(view: View, { target = null, seconds = 1.1, look = false, arc = 0, turn }: { target?: Vector3 | null; seconds?: number; look?: boolean; arc?: number; turn?: Omit<Turn, 'fov'> & { fov?: number } } = {}): Promise<void> {
    this.cancelFlight();
    this.look.enabled = false;
    this.orbit.enabled = true;
    return new Promise((done) => {
      this.flight = { from: { position: this.camera.position.clone(), quaternion: this.camera.quaternion.clone(), fov: this.camera.fov }, to: turn ? { position: view.position, quaternion: facing(turn), fov: turn.fov ?? view.fov } : view, straight: turnOf(view), target, look, arc, elapsed: 0, duration: seconds, done };
      this.requestRender();
    });
  }

  /** What is on view, as a short text for links. Empty for the starting view. See `Link` for the format. */
  get link(): string {
    const layer = this.layers[this.layers.length - 1];
    if (!layer) return '';
    const { camera } = this, { target } = this.orbit, now = turnOf(camera), link: Link = { ...layer.shown };
    const turn = (usual: Turn | null) => {
      if (usual && Math.abs(Math.sin((now.yaw - usual.yaw) / 2)) < 5e-4 && Math.abs(now.pitch - usual.pitch) < 1e-3 && Math.abs(now.fov - usual.fov) < 0.05) return;
      Object.assign(link, { heading: -now.yaw * MathUtils.RAD2DEG, pitch: now.pitch * MathUtils.RAD2DEG }, Math.abs(now.fov - (usual?.fov ?? this.defaultFov)) < 0.05 ? {} : { fov: now.fov });
    };
    if (layer.navigation === 'look') { turn({ yaw: 0, pitch: 0, fov: this.startFov(layer) }); return formatLink(link); }
    if ((layer.currentPhoto ?? -1) >= 0) {
      link.photo = layer.currentPhoto! + 1;
      if (this.look.enabled) turn(this.straight);
      return formatLink(link);
    }
    const start = this.framing(layer), distance = camera.position.distanceTo(target), near = distance * 1e-3;
    if (camera.position.distanceTo(start.view.position) < near && target.distanceTo(start.target) < near) return formatLink(link);
    const decimals = decimalsFor(distance), { x, y, z } = camera.position;
    turn(null);
    return formatLink({ ...link, distance, place: layer.places?.write(camera.position) ?? [x, y, z] }, layer.places?.decimals ?? [decimals, decimals, decimals]);
  }

  /** Go to what a link shows. Returns false if it does not fit what is loaded. `seconds: 0` jumps there. */
  async openLink(text: string, { seconds }: { seconds?: number } = {}): Promise<boolean> {
    const layer = this.layers[this.layers.length - 1], link = parseLink(text);
    if (!layer || !link || (link.photo && !(link.photo <= (layer.photoCount ?? 0))) || (link.place && layer.navigation === 'look')) return false;
    const usual = layer.navigation === 'look' ? this.startFov(layer) : this.defaultFov;
    const turnTo = <Fov extends number | undefined>(fov: Fov): { yaw: number; pitch: number; fov: number | Fov } => ({ yaw: -(link.heading ?? 0) * MathUtils.DEG2RAD, pitch: (link.pitch ?? 0) * MathUtils.DEG2RAD, fov: link.fov ?? fov });
    if (layer.shown) layer.shown = link;
    if (layer.navigation === 'look') {
      const { yaw, pitch, fov } = turnTo(usual);
      this.camera.fov = fov;
      this.camera.updateProjectionMatrix();
      this.look.lookAt(yaw, pitch);
    } else if (link.photo) {
      // Without `fov`, that of the photo applies, which only the layer knows.
      await layer.goTo?.(link.photo - 1, { seconds, turn: link.heading === undefined && link.pitch === undefined && link.fov === undefined ? undefined : turnTo(undefined) });
    } else {
      this.emit('interact', undefined); // leaves the photo
      if (!link.place) { const { view, target } = this.framing(layer); await this.flyTo(view, { target, seconds }); return true; }
      const turn = turnTo(usual), quaternion = facing(turn), position = layer.places?.read(link.place) ?? new Vector3(...link.place);
      const target = new Vector3(0, 0, -(link.distance ?? this.camera.position.distanceTo(this.orbit.target))).applyQuaternion(quaternion).add(position);
      await this.flyTo({ position, quaternion, fov: turn.fov }, { target, seconds });
    }
    return true;
  }

  /**
   * Keep the part of the page's address after `#` in step with the view, so that the address can be shared,
   * and go to the view it names now and when it changes. Call this once the content is loaded. Returns the function that stops it.
   */
  followAddress(): () => void {
    const { location, history } = globalThis, open = (seconds?: number) => {
      const text = location.hash.slice(1);
      if (text !== this.link) void this.openLink(text, { seconds });
    };
    let timer: ReturnType<typeof setTimeout> | undefined;
    const write = () => {
      timer = undefined;
      const { lastLink: link } = this;
      if (link !== location.hash.slice(1)) history.replaceState(history.state, '', link ? `#${link}` : location.pathname + location.search);
    };
    const stop = this.on('viewchange', () => { timer ??= setTimeout(write, ADDRESS_INTERVAL); });
    const cancel = () => { clearTimeout(timer); timer = undefined; };
    const onChange = () => { cancel(); open(); };
    globalThis.addEventListener('hashchange', onChange);
    if (location.hash.length > 1) open(0);
    return () => { stop(); cancel(); globalThis.removeEventListener('hashchange', onChange); };
  }

  requestRender(): void { this.dirty = true; }

  /** Subscribe to an event; returns the function that unsubscribes. */
  on<K extends keyof ViewerEvents>(type: K, handler: (payload: ViewerEvents[K]) => void): () => void {
    const handlers = this.listeners.get(type) ?? new Set();
    this.listeners.set(type, handlers.add(handler));
    return () => { handlers.delete(handler); };
  }

  emit<K extends keyof ViewerEvents>(type: K, payload: ViewerEvents[K]): void {
    for (const handler of [...(this.listeners.get(type) ?? [])]) handler(payload);
  }

  dispose(): void {
    void this.renderer.setAnimationLoop(null);
    this.resizeObserver.disconnect();
    this.clear();
    this.orbit.dispose();
    this.look.dispose();
    this.renderer.dispose();
    this.canvas.remove();
  }

  private framing(layer: Layer): { view: View; target: Vector3 } {
    const bounds = layer.bounds ?? new Box3().setFromObject(layer.object);
    const target = bounds.getCenter(new Vector3()), radius = Math.max(1e-6, bounds.getSize(new Vector3()).length() / 2);
    if (layer.initialView) return { view: layer.initialView, target };
    const position = new Vector3(0.25, 0.3, 1).normalize().multiplyScalar(radius).add(target);
    const helper = new PerspectiveCamera();
    helper.position.copy(position);
    helper.lookAt(target);
    // Back off just far enough for every corner of the bounds to be in view.
    const toView = helper.quaternion.clone().invert();
    const tanY = Math.tan((this.defaultFov * MathUtils.DEG2RAD) / 2) * 0.92, tanX = tanY * this.camera.aspect;
    let distance = 0;
    for (const x of [bounds.min.x, bounds.max.x]) for (const y of [bounds.min.y, bounds.max.y]) for (const z of [bounds.min.z, bounds.max.z]) {
      const corner = new Vector3(x, y, z).sub(target).applyQuaternion(toView);
      distance = Math.max(distance, corner.z + Math.max(Math.abs(corner.x) / tanX, Math.abs(corner.y) / tanY));
    }
    position.sub(target).setLength(distance).add(target);
    return { view: { position, quaternion: helper.quaternion.clone(), fov: this.defaultFov }, target };
  }

  private startFov(layer: Layer): number { return Math.min(75, layer.lookLimits?.maxFov ?? 75); }

  private placeCamera(layer: Layer) {
    this.cancelFlight();
    if (layer.navigation === 'look') {
      this.camera.near = 0.1;
      this.camera.far = 1000;
      this.camera.fov = this.startFov(layer);
      this.look.origin.set(0, 0, 0);
      this.look.limits = layer.lookLimits ?? {};
      this.look.lookAt(0, 0);
    } else {
      const { view, target } = this.framing(layer);
      const distance = view.position.distanceTo(target);
      this.camera.near = distance / 500;
      this.camera.far = distance * 100;
      this.settled = false;
      this.apply(view);
      this.orbit.target.copy(target);
      this.orbit.update();
    }
    this.camera.updateProjectionMatrix();
  }

  private apply({ position, quaternion, fov }: View) {
    this.camera.position.copy(position);
    this.camera.quaternion.copy(quaternion);
    this.camera.fov = fov;
    this.camera.updateProjectionMatrix();
  }

  /** Whether dragging turns the view on the spot, as at a photo once the camera has arrived. */
  get turnsOnTheSpot(): boolean { return this.look.enabled; }

  /** From now on, turn on the spot. */
  private standHere() {
    const { pitch, yaw } = turnOf(this.camera);
    this.look.limits = { maxFov: 100 };
    this.look.origin.copy(this.camera.position);
    this.look.lookAt(yaw, pitch);
    this.look.enabled = true;
    this.orbit.enabled = false;
  }

  private cancelFlight() {
    const { flight } = this;
    this.flight = null;
    this.straight = null;
    flight?.done();
  }

  private advanceFlight(flight: Flight, seconds: number) {
    flight.elapsed += seconds;
    const progress = flight.duration > 0 ? Math.min(1, flight.elapsed / flight.duration) : 1;
    const eased = progress * progress * (3 - 2 * progress);
    this.apply({
      position: flight.from.position.clone().lerp(flight.to.position, eased),
      quaternion: new Quaternion().slerpQuaternions(flight.from.quaternion, flight.to.quaternion, eased),
      fov: MathUtils.lerp(flight.from.fov, flight.to.fov, eased),
    });
    this.camera.position.y += flight.arc * Math.sin(Math.PI * eased);
    if (progress < 1) return;
    if (flight.look) { this.standHere(); this.straight = flight.straight; }
    if (flight.target) this.orbit.target.copy(flight.target);
    this.flight = null;
    this.settled = true; // orbit controls would level the horizon, so leave the camera be until it is used
    flight.done();
  }
  private frame(time: number) {
    const seconds = Math.min(0.1, (time - this.lastTime) / 1000 || 0);
    this.lastTime = time;
    let moved = false;
    if (this.flight) { this.advanceFlight(this.flight, seconds); moved = true; }
    else if (this.look.enabled) moved = this.look.update(seconds);
    else if (!this.settled) { moved = this.orbit.update(seconds); this.stayAboveGround(); }
    const { position, quaternion } = this.camera, wasResting = this.resting >= REST_SECONDS;
    // The end of a glide is as good as standing still.
    const change = position.distanceTo(this.lastView.position) / Math.max(1e-9, position.distanceTo(this.orbit.target)) + quaternion.angleTo(this.lastView.quaternion);
    this.lastView.position.copy(position);
    this.lastView.quaternion.copy(quaternion);
    this.resting = moved && change > IMPERCEPTIBLE ? 0 : this.resting + seconds;
    if (this.resting === 0 && wasResting) this.pointBudget = Math.min(MOST_POINTS, this.pointBudget * 1.3); // each new movement may try for more
    if (moved || (!this.drewEverything && this.resting >= REST_SECONDS)) this.dirty = true;
    for (const layer of this.layers) if (layer.update?.(seconds)) this.dirty = true;
    if (!this.dirty) return;
    this.dirty = false;
    this.draw(wasResting ? 0 : seconds * 1000);
    if (this.flight || this.resting < REST_SECONDS) return;
    const { link } = this;
    if (link === this.lastLink) return;
    this.lastLink = link;
    this.emit('viewchange', { link });
  }

  private stayAboveGround() {
    const { position } = this.camera;
    for (const layer of this.layers) {
      const ground = layer.heightAt?.(position.x, position.z);
      if (ground !== undefined && position.y < ground + 5) position.y = ground + 5;
    }
  }

  /** `interval` is the time since the previous frame of the same movement, or 0. */
  private draw(interval: number) {
    this.drewEverything = this.resting >= REST_SECONDS;
    this.camera.updateMatrixWorld();
    const frame = { pixelHeight: this.canvas.height, pixelRatio: this.renderer.getPixelRatio(), maxPoints: this.drewEverything ? Infinity : this.pointBudget };
    for (const layer of this.layers) layer.beforeRender?.(this.camera, frame);
    this.renderer.render(this.scene, this.camera);
    if (this.drewEverything) return; // says nothing about frames with a budget
    const queue = (this.renderer.backend as { device?: GPUDevice }).device?.queue, start = performance.now();
    if (queue) void queue.onSubmittedWorkDone().then(() => this.adapt(performance.now() - start));
    this.adapt(interval);
  }

  /**
   * Draw less after two slow frames close together. Nothing here raises the budget: browsers report the end of GPU work late,
   * and idle GPUs slow down to save power, so a quick frame does not show how much more would fit.
   */
  private adapt(milliseconds: number) {
    if (milliseconds <= SLOW_FRAME) { if (milliseconds > 0) this.slowFrames = Math.max(0, this.slowFrames - 0.25); return; }
    if (++this.slowFrames < 2) return;
    this.pointBudget = Math.max(FEWEST_POINTS, this.pointBudget * 0.75);
    this.slowFrames = 0;
  }

  private resize(container: HTMLElement) {
    const width = Math.max(1, container.clientWidth), height = Math.max(1, container.clientHeight);
    this.renderer.setPixelRatio(Math.min(2, globalThis.devicePixelRatio || 1));
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.requestRender();
  }
}

const facing = ({ yaw, pitch }: Omit<Turn, 'fov'>): Quaternion => new Quaternion().setFromEuler(new Euler(pitch, yaw, 0, 'YXZ'));

function turnOf({ quaternion, fov }: Pick<View, 'quaternion' | 'fov'>): Turn {
  const { x, y } = new Euler().setFromQuaternion(quaternion, 'YXZ');
  return { yaw: y, pitch: x, fov };
}

async function readSource(source: Source, options: LoadOptions): Promise<SourceFile> {
  if (typeof source === 'string' || source instanceof URL) {
    const response = await fetch(source, { signal: options.signal });
    if (!response.ok) throw new Error(`Could not load ${source}: ${response.status} ${response.statusText}`);
    const path = new URL(String(source), globalThis.location?.href).pathname;
    return { name: options.name ?? decodeURIComponent(path.split('/').pop() ?? ''), type: response.headers.get('content-type') ?? '', url: response.url, bytes: new Uint8Array(await response.arrayBuffer()) };
  }
  if (source instanceof Blob) return { name: options.name ?? ((source as File).webkitRelativePath || (source as File).name) ?? '', type: source.type, bytes: new Uint8Array(await source.arrayBuffer()) };
  if (source instanceof ArrayBuffer) return { name: options.name ?? '', type: '', bytes: new Uint8Array(source) };
  // Copy views so that parsers may rely on the bytes spanning their whole buffer.
  if (source instanceof Uint8Array) return { name: options.name ?? '', type: '', bytes: new Uint8Array(source) };
  return source;
}
